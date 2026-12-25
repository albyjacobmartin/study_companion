"""Keyword search over the notes (BM25). It fixes typos and knows the abbreviations that the notes define."""
import difflib
import math
import re
from collections import Counter
from dataclasses import dataclass

from .pdf import STOPWORDS, WORD, words

HEADING_WEIGHT = 1  # how many extra times a word in the heading counts


@dataclass
class Passage:
    file: str
    page: int
    topic: int  # topic id
    section: str
    text: str
    chunk_ids: tuple = ()


class Keywords:
    """BM25 over the chunks, plus what the notes teach us about their own vocabulary."""

    def __init__(self, texts, headings, k1=1.4, b=0.6):
        docs = [words(text) + words(heading) * HEADING_WEIGHT for text, heading in zip(texts, headings)]
        self.counts = [Counter(doc) for doc in docs]
        self.sizes = [len(doc) for doc in docs]
        self.average = sum(self.sizes) / max(1, len(docs))
        self.k1, self.b = k1, b
        found_in = Counter(word for doc in docs for word in set(doc))
        self.weight = {w: math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for w, n in found_in.items()}
        everything = "\n".join(texts)
        self.vocabulary = {w for w in WORD.findall(everything.lower()) if len(w) >= 4}
        self.abbreviations = find_abbreviations(everything)

    def scores(self, query):
        wanted = set(words(query))
        out = [0.0] * len(self.counts)
        for i, (counts, size) in enumerate(zip(self.counts, self.sizes)):
            norm = self.k1 * (1 - self.b + self.b * size / self.average)
            for word in wanted:
                n = counts.get(word)
                if n:
                    out[i] += self.weight[word] * n * (self.k1 + 1) / (n + norm)
        return out

    def expand(self, query):
        """Fix typos using the notes' own words, and spell out abbreviations the notes define."""
        fixed = []
        for token in re.findall(r"[A-Za-z]+|[^A-Za-z]+", query):
            low = token.lower()
            if len(low) >= 5 and low not in self.vocabulary and low not in STOPWORDS and stem_unknown(low, self.weight):
                near = [w for w in self.vocabulary if w[0] == low[0] and abs(len(w) - len(low)) <= 1]
                match = difflib.get_close_matches(low, near, n=1, cutoff=0.84)
                token = match[0] if match else token
            fixed.append(token)
        query = "".join(fixed)
        extra = []
        for short, long in self.abbreviations.items():
            has_short = re.search(rf"\b{re.escape(short)}s?\b", query, re.I)
            has_long = long.lower() in query.lower()
            if has_short and not has_long:
                extra.append(long)
            elif has_long and not has_short:
                extra.append(short)
        return f"{query} ({'; '.join(extra)})" if extra else query


def stem_unknown(word, known):
    return not any(w in known for w in words(word, keep_stopwords=True))


def find_abbreviations(text):
    """{'RAG': 'Retrieval-Augmented Generation'} from 'Long Form (LF)', 'LF (Long Form)' and 'LF means Long Form'."""
    text = re.sub(r"\s+", " ", text)
    found = {}
    word = r"[A-Za-z][A-Za-z-]*"
    for match in re.finditer(rf"((?:{word} ){{1,7}}{word}) \(([A-Z][A-Za-z]{{1,6}})\)", text):
        long, short = match.group(1).split(" "), match.group(2)
        for n in range(1, len(long) + 1):  # the shortest run of words whose initials spell it
            if _spells(long[-n:], short):
                found.setdefault(short, " ".join(long[-n:]))
                break
    for match in re.finditer(rf"\b([A-Z][A-Za-z]{{1,6}})(?: \(| means )((?:{word} ?){{2,7}})", text):
        short, long = match.group(1), match.group(2).strip().split(" ")
        for n in range(1, len(long) + 1):
            if _spells(long[:n], short):
                found.setdefault(short, " ".join(long[:n]))
                break
    return found


def _spells(long, short):
    parts = [p for w in long for p in w.split("-") if p]
    if not parts or parts[0][0].lower() != short[0].lower():
        return False
    initials = "".join(p if p.isupper() and len(p) > 1 else p[0] for p in parts).lower()
    skipping = "".join(p if p.isupper() and len(p) > 1 else p[0] for p in parts if p.lower() not in ("of", "and", "the", "for", "in"))
    return short.lower() in (initials, skipping.lower())

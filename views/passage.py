"""A passage from the notes, with the sentences that back the answer highlighted."""
import html
import re

import streamlit as st

from companion import citations
from companion.pdf import words
from views import common

NUMBER = re.compile(r"\d+(?:\.\d+)*[.)]")
NEGATED = re.compile(r"\b(?:not|no|never|cannot|without|neither|nor)\b|n't\b", re.I)


def lines(text):
    """The passage as lines of sentences. A line that only ended at the edge of the page is joined up again."""
    joined = []
    for line in filter(None, map(str.strip, text.split("\n"))):
        if joined and line[0].islower() and len(joined[-1]) >= 45 and joined[-1][-1] not in ".;:?!":
            joined[-1] += " " + line
        else:
            joined.append(line)
    out = []
    for line in joined:
        parts = []
        for part in re.split(r"(?<=[.;?!])\s+(?=[^\sa-z])", line):
            if parts and NUMBER.fullmatch(parts[-1]):  # "4. Conflicts" is one heading, not two sentences
                parts[-1] += " " + part
            else:
                parts.append(part)
        out.append(parts)
    return out


def statements(content, number):
    """The sentences of an answer that cite passage `number`."""
    text = re.sub(r"([.!?])[ \t]*((?:\[S\d+\][ \t]*)+)", r" \2\1 ", content)  # "word. [S1]" -> "word [S1]."
    return [citations.strip_marks(s) for s in re.split(r"(?<=[.!?])\s+|\n", text) if f"[S{number}]" in s]


def backing(rows, said, headings=()):
    """{(line, sentence)} that back the statements: the closest one for each, and any other nearly as close."""
    skip = {_bare(h) for h in headings}
    places = {(i, j): (set(words(s)), bool(NEGATED.search(s))) for i, row in enumerate(rows) for j, s in enumerate(row) if _bare(s) not in skip}
    found = set()
    for statement in said:
        wanted, negated = set(words(statement)), bool(NEGATED.search(statement))
        scores = {}
        for place, (own, is_negated) in places.items():
            shared = len(wanted & own)
            if shared >= 2:  # "does not produce" is poor evidence for "may produce", however alike the rest is
                scores[place] = 2 * shared / (len(wanted) + len(own)) * (1 if negated == is_negated else 0.6)
        best = max(scores.values(), default=0)
        if best >= 0.25:
            found |= {place for place, score in scores.items() if score >= 0.85 * best}
    return found


def _bare(text):
    return re.sub(r"\W+", "", re.sub(r"^\s*\d+(?:\.\d+)*[.)]?\s", "", text)).lower()


def as_html(text, said, headings=()):
    """The highlighted sentences with a line around each. Longer gaps become "…"."""
    rows = lines(text)
    hits = backing(rows, said, headings)
    near = {i + step for i, _ in hits for step in (-1, 0, 1)} or set(range(6))
    keep = [i for i in range(len(rows)) if i in near or (i - 1 in near and i + 1 in near)]
    out, last = [], -1
    for i in keep:
        if i > last + 1:
            out.append("…")
        out.append(" ".join(f'<mark class="notes">{html.escape(s)}</mark>' if (i, j) in hits else html.escape(s) for j, s in enumerate(rows[i])))
        last = i
    if last < len(rows) - 1:
        out.append("…")
    return "<br>".join(out)


def show(source, links, said=()):
    headings = source["section"].split("; ")
    open_page = common.page_link(source["file"], source["page"], links, f"Open page {source['page']}")
    st.markdown(f"**{common.plain(headings[0])}** {open_page}")
    st.html(f'<p class="passage">{as_html(source["text"], said, headings)}</p>')

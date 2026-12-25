"""Add and remove notes, and find the passages that answer a question."""
import hashlib
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

from . import config, search
from .pdf import read_pdf, words
from .search import Passage
from .store import Store

_store = None
_keywords = OrderedDict()  # {(subject, notes version): (chunks, Keywords)}
_lock = threading.RLock()


def store():
    global _store
    with _lock:
        if _store is None or _store.path != config.DATA_DIR / "companion.db":
            _store = Store(config.DATA_DIR / "companion.db")
        return _store


def _load(subject_id):
    """The subject's chunks and keyword index, cached until its notes change."""
    key = (subject_id, *store().notes_version(subject_id))
    with _lock:
        if key not in _keywords:
            chunks = store().chunks(subject_id)
            index = search.Keywords([c["text"] for c in chunks], [f"{c['topic']} {c['section']}" for c in chunks])
            _keywords[key] = chunks, index
            while len(_keywords) > 8:
                _keywords.popitem(last=False)
        return _keywords[key]


# ---------------------------------------------------------------- adding and removing notes
@dataclass
class Added:
    status: str  # "added", "updated", "unchanged" or "empty"
    topics: int = 0
    pages: int = 0
    unreadable: list = field(default_factory=list)


def add_pdf(subject_id, name, data):
    """Read a PDF and save it. It can be searched straight away.

    The old version is only replaced once the new one has been read, so a bad upload never loses notes.
    """
    sha = hashlib.sha256(data).hexdigest()
    current = next((f for f in store().files(subject_id) if f["name"] == name), None)
    if current and current["sha"] == sha:
        return Added("unchanged", current["topics"], current["pages"], current["unreadable"])
    doc = read_pdf(data, name)
    if not doc.chunks:
        return Added("empty", unreadable=doc.unreadable)
    config.PDF_DIR.mkdir(parents=True, exist_ok=True)
    (config.PDF_DIR / f"{sha}.pdf").write_bytes(data)
    try:
        store().save_document(subject_id, name, sha, doc)
    except Exception:
        _drop_pdf(sha)  # no copy of notes that the student cannot see
        raise
    if current:
        _drop_pdf(current["sha"])
    return Added("updated" if current else "added", len(doc.topics), len(doc.pages), doc.unreadable)


def _drop_pdf(sha):
    if not store().sha_in_use(sha):
        (config.PDF_DIR / f"{sha}.pdf").unlink(missing_ok=True)


def remove_file(file):
    store().delete_file(file["id"])
    _drop_pdf(file["sha"])


def delete_subject(subject_id):
    files = store().files(subject_id)
    store().delete_subject(subject_id)
    for file in files:
        _drop_pdf(file["sha"])


# ---------------------------------------------------------------- follow-up questions
POINTS_BACK = re.compile(
    r"\b(?:it|its|they|them|their|this|that|these|those|one|ones|same|above|former|latter)\b"
    r"|^\s*(?:and|but|so|also|then|why|how come|what about|how about|another|more|again|simpler|go on|continue)\b",
    re.I,
)


def search_query(question, earlier=()):
    """A follow-up ("what are its effects?") is searched together with the question it refers to.

    A question that stands on its own is searched alone, so changing topic does not mix in old results.
    """

    def leans_back(text):
        return bool(POINTS_BACK.search(text)) or not words(text)

    if not leans_back(question):
        return question
    for previous in reversed(list(earlier)):
        if not leans_back(previous):
            return f"{previous} {question}"
    return question


# ---------------------------------------------------------------- retrieving
@dataclass
class Found:
    passages: list  # best first
    covered: bool  # False when the notes clearly do not deal with the question


# The share of a question's words that must occur in the notes. Low on purpose: borderline
# questions go to the model together with the passages, and it has to judge.
RELEVANT = 0.5


def retrieve(subject_id, question, earlier=(), k=None):
    """The best passages for a question, with neighbouring chunks joined."""
    k = k or config.TOP_K
    chunks, keywords = _load(subject_id)
    if not chunks:
        return Found([], False)
    query = keywords.expand(search_query(question, earlier))
    scores = keywords.scores(query)
    order = [i for i in sorted(range(len(chunks)), key=lambda i: -scores[i])[:k] if scores[i] > 0]
    wanted = set(words(query))
    known = sum(w in keywords.weight for w in wanted) / len(wanted) if wanted else 0.0
    return Found(_join(chunks, order), bool(order) and known >= RELEVANT)


def _join(chunks, order):
    """Merge chosen chunks that touch each other on the page into one passage, keeping the best rank."""
    groups = []
    for i in sorted(order):
        last = chunks[groups[-1][-1]] if groups else None
        here = chunks[i]
        touching = last and (last["file_id"], last["page"], last["topic_id"]) == (here["file_id"], here["page"], here["topic_id"])
        if touching and here["start"] <= last["end"] + 2:
            groups[-1].append(i)
        else:
            groups.append([i])
    groups.sort(key=lambda g: min(order.index(i) for i in g))
    passages = []
    for group in groups:
        first, last = chunks[group[0]], chunks[group[-1]]
        text = first["text"]
        if len(group) > 1:
            text = store().page_text(first["file_id"], first["page"])[first["start"] : last["end"]].strip()
        sections = list(dict.fromkeys(s for i in group for s in chunks[i]["section"].split("; ") if s))
        passages.append(
            Passage(first["file"], first["page"], first["topic_id"], "; ".join(sections) or first["topic"], text,
                    tuple(chunks[i]["id"] for i in group))
        )
    return passages


def topic_passages(subject_id, topic_id, limit=6000):
    """All of one topic's text as passages, one per page. Used to write questions and flashcards."""
    chunks = store().chunks(subject_id, topic_id)
    passages = _join(chunks, list(range(len(chunks))))
    out, used = [], 0
    for passage in passages:
        if used and used + len(passage.text) > limit:
            break
        out.append(passage)
        used += len(passage.text)
    return out

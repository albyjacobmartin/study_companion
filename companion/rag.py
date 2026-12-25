"""Index notes and retrieve passages: SQLite holds the text, ChromaDB holds the vectors."""
import hashlib
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from . import config, nim, search
from .pdf import read_pdf, words
from .search import Passage
from .store import Store

_store = None
_chroma = None
_keywords = OrderedDict()  # {(subject, notes version): (chunks, Keywords)}
_lock = threading.RLock()


def store():
    global _store
    with _lock:
        if _store is None or _store.path != config.DATA_DIR / "companion.db":
            _store = Store(config.DATA_DIR / "companion.db")
        return _store


# ---------------------------------------------------------------- vectors
def _collection(subject_id, embedder):
    """One collection per subject and model, because vectors from different models cannot be compared."""
    global _chroma
    with _lock:
        if _chroma is None:
            import chromadb
            from chromadb.config import Settings

            _chroma = chromadb.PersistentClient(path=str(config.DATA_DIR / "vectors"), settings=Settings(anonymized_telemetry=False))
        tag = hashlib.sha1(embedder.model.encode()).hexdigest()[:10]
        return _chroma.get_or_create_collection(f"subject-{subject_id}-{tag}", metadata={"hnsw:space": "cosine"}, embedding_function=None)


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


def _read(subject_id, embedder, include):
    """ChromaDB 1.5 sometimes cannot read what it has just stored ("Nothing found on disk"). Opening it again helps."""
    global _chroma
    try:
        return _collection(subject_id, embedder).get(include=include)
    except Exception:
        with _lock:
            if _chroma:
                _chroma.close()
            _chroma = None
        return _collection(subject_id, embedder).get(include=include)


def missing_vectors(subject_id, embedder):
    chunks, _ = _load(subject_id)
    have = set(_read(subject_id, embedder, [])["ids"])
    return [c for c in chunks if str(c["id"]) not in have]


def build_vectors(subject_id, embedder, progress=None):
    """Embed whatever has no vector yet. Safe to call again after an outage: it carries on where it stopped."""
    todo = missing_vectors(subject_id, embedder)
    collection = _collection(subject_id, embedder)
    for i in range(0, len(todo), 32):
        part = todo[i : i + 32]
        vectors = embedder.embed([search.embedding_text(c["topic"], c["section"], c["text"]) for c in part], "passage")
        collection.upsert(ids=[str(c["id"]) for c in part], embeddings=vectors.tolist())
        if progress:
            progress(min(1.0, (i + len(part)) / len(todo)))
    return len(todo)


def _forget_vectors(subject_id, chunk_ids):
    """A damaged vector store must not stop notes from being changed or removed. What stays behind is never
    used, because chunk ids are not given out twice."""
    ids = [str(i) for i in chunk_ids]
    try:
        for i in range(0, len(ids), 500):
            _collection(subject_id, search.hosted).delete(ids=ids[i : i + 500])
    except Exception:
        pass


def engine(subject_id):
    """Which search is in use for this subject: (label, embedder or None)."""
    try:
        if search.hosted.available() and not missing_vectors(subject_id, search.hosted):
            return f"{search.hosted.label} + keywords", search.hosted
    except Exception:
        pass  # a damaged vector store must not stop keyword search
    return "Keywords only", None


# ---------------------------------------------------------------- adding and removing notes
@dataclass
class Added:
    status: str  # "added", "updated", "unchanged" or "empty"
    topics: int = 0
    pages: int = 0
    unreadable: list = field(default_factory=list)


def add_pdf(subject_id, name, data):
    """Read a PDF and save it. It can be searched by keyword straight away; call build_vectors next.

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
        _, removed = store().save_document(subject_id, name, sha, doc)
    except Exception:
        _drop_pdf(sha)  # no copy of notes that the student cannot see
        raise
    if current:
        _forget_vectors(subject_id, removed)
        _drop_pdf(current["sha"])
    return Added("updated" if current else "added", len(doc.topics), len(doc.pages), doc.unreadable)


def _drop_pdf(sha):
    if not store().sha_in_use(sha):
        (config.PDF_DIR / f"{sha}.pdf").unlink(missing_ok=True)


def remove_file(subject_id, file):
    _forget_vectors(subject_id, store().delete_file(file["id"]))
    _drop_pdf(file["sha"])


def delete_subject(subject_id):
    files = store().files(subject_id)
    store().delete_subject(subject_id)
    for file in files:
        _drop_pdf(file["sha"])
    try:
        name = _collection(subject_id, search.hosted).name
        _chroma.delete_collection(name)
    except Exception:
        pass  # see _forget_vectors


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
    relevance: float
    engine: str


# A question is treated as unrelated to the notes below this level (tuned in evals/evaluate.py). It is set
# low on purpose: borderline questions go to the model together with the passages, and it has to judge.
RELEVANT = 0.30
WORDS_COUNT = 0.3


def retrieve(subject_id, question, earlier=(), k=None):
    """The best passages for a question, with neighbouring chunks joined."""
    k = k or config.TOP_K
    chunks, keywords = _load(subject_id)
    if not chunks:
        return Found([], False, 0.0, "No notes yet")
    query = keywords.expand(search_query(question, earlier))
    by_words = keywords.scores(query)
    wanted = set(words(query))
    known = sum(w in keywords.weight for w in wanted) / len(wanted) if wanted else 0.0

    label, similarity, closeness = "Keywords only", None, None
    if search.hosted.available():
        try:
            similarity = _similarities(subject_id, search.hosted, query, chunks)
        except Exception:
            pass  # keywords are enough
        if similarity is not None:
            label, closeness = f"{search.hosted.label} + keywords", float(similarity.max())

    scores = search.combine(by_words, similarity)
    order = [int(i) for i in np.argsort(-scores, kind="stable")[:k] if scores[i] > 0]
    relevance = known if closeness is None else closeness + WORDS_COUNT * known
    covered = bool(order) and relevance >= (0.5 if closeness is None else RELEVANT)
    return Found(_join(chunks, order, scores), covered, round(relevance, 3), label)


def _similarities(subject_id, embedder, query, chunks):
    """Cosine similarity of the query to every chunk, or None if some chunks have no vector yet."""
    stored = _read(subject_id, embedder, ["embeddings"])
    row = {id_: i for i, id_ in enumerate(stored["ids"])}
    rows = [row.get(str(c["id"])) for c in chunks]
    if None in rows:
        return None
    vector = embedder.embed([query], "query")[0]
    return np.asarray(stored["embeddings"], dtype=np.float32)[rows] @ vector


def _join(chunks, order, scores):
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
                    round(float(max(scores[i] for i in group)), 3), tuple(chunks[i]["id"] for i in group))
        )
    return passages


def topic_passages(subject_id, topic_id, limit=6000):
    """All of one topic's text as passages, one per page. Used to write questions and flashcards."""
    chunks = store().chunks(subject_id, topic_id)
    passages = _join(chunks, list(range(len(chunks))), np.ones(len(chunks))) if chunks else []
    out, used = [], 0
    for passage in passages:
        if used and used + len(passage.text) > limit:
            break
        out.append(passage)
        used += len(passage.text)
    return out


def hosted_status():
    """What to tell the student about NVIDIA's embedding service, or None when all is well."""
    if not config.USE_HOSTED_EMBEDDINGS or search.hosted.problem is None:
        return None
    return search.hosted.problem

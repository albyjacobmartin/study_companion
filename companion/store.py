"""Everything the companion remembers, in one SQLite file: notes, chats, practice results, flashcards.

Vectors live in ChromaDB (see rag.py) and can always be rebuilt from here.
"""
import json
import sqlite3
import time
from contextlib import contextmanager
from datetime import date
from pathlib import Path

from . import learner

SCHEMA = """
CREATE TABLE IF NOT EXISTS subjects(
    id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE COLLATE NOCASE, created REAL NOT NULL,
    exam_date TEXT, minutes INTEGER NOT NULL DEFAULT 45);
CREATE TABLE IF NOT EXISTS files(
    id INTEGER PRIMARY KEY, subject_id INTEGER NOT NULL REFERENCES subjects ON DELETE CASCADE,
    name TEXT NOT NULL, sha TEXT NOT NULL, title TEXT NOT NULL, unreadable TEXT NOT NULL DEFAULT '[]',
    added REAL NOT NULL, UNIQUE(subject_id, name));
CREATE TABLE IF NOT EXISTS pages(
    file_id INTEGER NOT NULL REFERENCES files ON DELETE CASCADE, number INTEGER NOT NULL, text TEXT NOT NULL,
    PRIMARY KEY(file_id, number));
CREATE TABLE IF NOT EXISTS topics(
    id INTEGER PRIMARY KEY, subject_id INTEGER NOT NULL REFERENCES subjects ON DELETE CASCADE,
    file_id INTEGER NOT NULL REFERENCES files ON DELETE CASCADE,
    position INTEGER NOT NULL, title TEXT NOT NULL, page INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS chunks(
    id INTEGER PRIMARY KEY AUTOINCREMENT, subject_id INTEGER NOT NULL REFERENCES subjects ON DELETE CASCADE,
    file_id INTEGER NOT NULL REFERENCES files ON DELETE CASCADE,
    topic_id INTEGER NOT NULL REFERENCES topics ON DELETE CASCADE,
    page INTEGER NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL, section TEXT NOT NULL, text TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS messages(
    id INTEGER PRIMARY KEY, subject_id INTEGER NOT NULL REFERENCES subjects ON DELETE CASCADE,
    role TEXT NOT NULL, content TEXT NOT NULL, extra TEXT NOT NULL DEFAULT '{}', created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS questions(
    id INTEGER PRIMARY KEY, subject_id INTEGER NOT NULL REFERENCES subjects ON DELETE CASCADE,
    topic_id INTEGER REFERENCES topics ON DELETE SET NULL, body TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS attempts(
    id INTEGER PRIMARY KEY, subject_id INTEGER NOT NULL REFERENCES subjects ON DELETE CASCADE,
    topic_id INTEGER REFERENCES topics ON DELETE SET NULL,
    question_id INTEGER REFERENCES questions ON DELETE SET NULL,
    score REAL NOT NULL, hint INTEGER NOT NULL DEFAULT 0, answer TEXT NOT NULL DEFAULT '',
    feedback TEXT NOT NULL DEFAULT '{}', created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS cards(
    id INTEGER PRIMARY KEY, subject_id INTEGER NOT NULL REFERENCES subjects ON DELETE CASCADE,
    topic_id INTEGER REFERENCES topics ON DELETE SET NULL, front TEXT NOT NULL, back TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT '', ease REAL NOT NULL DEFAULT 2.5, interval REAL NOT NULL DEFAULT 0,
    repetitions INTEGER NOT NULL DEFAULT 0, lapses INTEGER NOT NULL DEFAULT 0, due REAL NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS reviews(
    id INTEGER PRIMARY KEY, subject_id INTEGER NOT NULL REFERENCES subjects ON DELETE CASCADE,
    card_id INTEGER REFERENCES cards ON DELETE SET NULL, topic_id INTEGER REFERENCES topics ON DELETE SET NULL,
    rating TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS chunks_by_subject ON chunks(subject_id);
CREATE INDEX IF NOT EXISTS attempts_by_subject ON attempts(subject_id, created);
CREATE INDEX IF NOT EXISTS cards_by_due ON cards(subject_id, due);
CREATE INDEX IF NOT EXISTS messages_by_subject ON messages(subject_id);
"""


def _plain(title):
    return "".join(ch for ch in title.lower() if ch.isalnum())


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    @contextmanager
    def _db(self, write=False):
        """One short-lived connection per call: safe with Streamlit's threads. Commits, or rolls back on error.

        With write=True nobody else can change anything between the first read and the last write.
        """
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                if write:
                    db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def _all(self, sql, *args):
        with self._db() as db:
            return [dict(row) for row in db.execute(sql, args)]

    def _one(self, sql, *args):
        rows = self._all(sql, *args)
        return rows[0] if rows else None

    def _run(self, sql, *args):
        with self._db() as db:
            return db.execute(sql, args).lastrowid

    # ------------------------------------------------------------ subjects
    def subjects(self):
        return self._all(
            """SELECT s.*, (SELECT count(*) FROM files f WHERE f.subject_id = s.id) AS files
               FROM subjects s ORDER BY s.created"""
        )

    def subject(self, subject_id):
        return self._one("SELECT * FROM subjects WHERE id = ?", subject_id)

    def add_subject(self, name):
        """Create a subject, or return the existing one with that name."""
        name = " ".join(name.split())[:80]
        if not name:
            raise ValueError("A subject needs a name.")
        # SQLite would give the id of a deleted subject out again, and a job still at work for that one would write into this one.
        new_id = time.time_ns() // 1000
        self._run("INSERT INTO subjects(id, name, created) VALUES(?, ?, ?) ON CONFLICT(name) DO NOTHING", new_id, name, time.time())
        return self._one("SELECT id FROM subjects WHERE name = ?", name)["id"]

    def rename_subject(self, subject_id, name):
        name = " ".join(name.split())[:80]
        taken = self._one("SELECT id FROM subjects WHERE name = ? AND id != ?", name, subject_id)
        if not name or taken:
            raise ValueError("Another subject already has this name." if taken else "A subject needs a name.")
        self._run("UPDATE subjects SET name = ? WHERE id = ?", name, subject_id)

    def plan_exam(self, subject_id, exam_date, minutes):
        """Cards that were put off until after the exam, before its date was known, come back in time for it."""
        last = learner.last_review(time.time(), date.fromisoformat(exam_date)) if exam_date else None
        with self._db(write=True) as db:
            db.execute("UPDATE subjects SET exam_date = ?, minutes = ? WHERE id = ?", (exam_date, int(minutes), subject_id))
            if last:
                db.execute("UPDATE cards SET due = ? WHERE subject_id = ? AND due > ?", (last, subject_id, last))

    def delete_subject(self, subject_id):
        self._run("DELETE FROM subjects WHERE id = ?", subject_id)

    # ------------------------------------------------------------ notes
    def files(self, subject_id):
        rows = self._all(
            """SELECT f.*, (SELECT count(*) FROM pages p WHERE p.file_id = f.id) AS pages,
                      (SELECT count(*) FROM topics t WHERE t.file_id = f.id) AS topics
               FROM files f WHERE f.subject_id = ? ORDER BY f.added, f.id""",
            subject_id,
        )
        for row in rows:
            row["unreadable"] = json.loads(row["unreadable"])
        return rows

    def save_document(self, subject_id, name, sha, doc):
        """Add or replace a file in one transaction. Topics that still exist keep their id, and so their progress.

        A replaced file keeps its place in the subject. Returns (file id, chunk ids that no longer exist).
        """
        with self._db(write=True) as db:
            old = db.execute("SELECT id FROM files WHERE subject_id = ? AND name = ?", (subject_id, name)).fetchone()
            values = (sha, doc.title, json.dumps(doc.unreadable))
            if old:
                file_id = old["id"]
                db.execute("UPDATE files SET sha = ?, title = ?, unreadable = ? WHERE id = ?", (*values, file_id))
            else:
                file_id = db.execute(
                    "INSERT INTO files(sha, title, unreadable, added, subject_id, name) VALUES(?, ?, ?, ?, ?, ?)",
                    (*values, time.time(), subject_id, name),
                ).lastrowid
            removed = [row["id"] for row in db.execute("SELECT id FROM chunks WHERE file_id = ?", (file_id,))]
            db.execute("DELETE FROM chunks WHERE file_id = ?", (file_id,))
            db.execute("DELETE FROM pages WHERE file_id = ?", (file_id,))
            known = {}  # {title: ids in reading order}, because two topics can have the same title
            for row in db.execute("SELECT id, title FROM topics WHERE file_id = ? ORDER BY position", (file_id,)):
                known.setdefault(_plain(row["title"]), []).append(row["id"])
            topic_ids = []
            for position, topic in enumerate(doc.topics):
                same = known.get(_plain(topic.title))
                if same:
                    kept = same.pop(0)
                    db.execute("UPDATE topics SET position = ?, title = ?, page = ? WHERE id = ?", (position, topic.title, topic.page, kept))
                else:
                    kept = db.execute(
                        "INSERT INTO topics(subject_id, file_id, position, title, page) VALUES(?, ?, ?, ?, ?)",
                        (subject_id, file_id, position, topic.title, topic.page),
                    ).lastrowid
                topic_ids.append(kept)
            db.executemany("DELETE FROM topics WHERE id = ?", [(gone,) for ids in known.values() for gone in ids])
            db.executemany("INSERT INTO pages(file_id, number, text) VALUES(?, ?, ?)", [(file_id, p.number, p.text) for p in doc.pages])
            db.executemany(
                "INSERT INTO chunks(subject_id, file_id, topic_id, page, start, end, section, text) VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
                [(subject_id, file_id, topic_ids[c.topic], c.page, c.start, c.end, c.section, c.text) for c in doc.chunks],
            )
        return file_id, removed

    def delete_file(self, file_id):
        """Returns the chunk ids that were removed."""
        removed = [row["id"] for row in self._all("SELECT id FROM chunks WHERE file_id = ?", file_id)]
        self._run("DELETE FROM files WHERE id = ?", file_id)
        return removed

    def sha_in_use(self, sha):
        return bool(self._one("SELECT 1 AS yes FROM files WHERE sha = ? LIMIT 1", sha))

    def topics(self, subject_id):
        return self._all(
            """SELECT t.*, f.name AS file FROM topics t JOIN files f ON f.id = t.file_id
               WHERE t.subject_id = ? ORDER BY f.added, f.id, t.position""",
            subject_id,
        )

    def chunks(self, subject_id, topic_id=None):
        rows = self._all(
            """SELECT c.*, f.name AS file, t.title AS topic FROM chunks c
               JOIN files f ON f.id = c.file_id JOIN topics t ON t.id = c.topic_id
               WHERE c.subject_id = ? ORDER BY c.id""",
            subject_id,
        )
        return [row for row in rows if topic_id is None or row["topic_id"] == topic_id]

    def page_text(self, file_id, number):
        row = self._one("SELECT text FROM pages WHERE file_id = ? AND number = ?", file_id, number)
        return row["text"] if row else ""

    def notes_version(self, subject_id):
        """Changes whenever the subject's notes change, so cached indexes know when to refresh."""
        row = self._one("SELECT count(*) AS n, coalesce(max(id), 0) AS last FROM chunks WHERE subject_id = ?", subject_id)
        return row["n"], row["last"]

    # ------------------------------------------------------------ chat
    def add_message(self, subject_id, role, content, **extra):
        return self._run(
            "INSERT INTO messages(subject_id, role, content, extra, created) VALUES(?, ?, ?, ?, ?)",
            subject_id, role, content, json.dumps(extra), time.time(),
        )

    def messages(self, subject_id, limit=60):
        rows = self._all("SELECT * FROM (SELECT * FROM messages WHERE subject_id = ? ORDER BY id DESC LIMIT ?) ORDER BY id", subject_id, limit)
        return [{**json.loads(row.pop("extra")), **row} for row in rows]

    def clear_messages(self, subject_id):
        self._run("DELETE FROM messages WHERE subject_id = ?", subject_id)

    # ------------------------------------------------------------ practice
    # A topic can disappear while a question is written or an answer is marked. Then the work is kept without a topic:
    # hence (SELECT id FROM topics ...) where a topic id is saved.
    def add_question(self, subject_id, topic_id, body):
        return self._run(
            "INSERT INTO questions(subject_id, topic_id, body, created) VALUES(?, (SELECT id FROM topics WHERE id = ?), ?, ?)",
            subject_id, topic_id, json.dumps(body), time.time(),
        )

    def question(self, question_id):
        row = self._one("SELECT * FROM questions WHERE id = ?", question_id)
        return {**json.loads(row["body"]), "id": row["id"], "topic_id": row["topic_id"]} if row else None

    def recent_questions(self, subject_id, limit=40):
        """Question texts, so that new ones do not repeat them."""
        rows = self._all("SELECT body FROM questions WHERE subject_id = ? ORDER BY id DESC LIMIT ?", subject_id, limit)
        return [json.loads(row["body"])["question"] for row in rows]

    def add_attempt(self, subject_id, topic_id, question_id, score, hint=False, answer="", feedback=None):
        return self._run(
            """INSERT INTO attempts(subject_id, topic_id, question_id, score, hint, answer, feedback, created)
               VALUES(?, (SELECT id FROM topics WHERE id = ?), ?, ?, ?, ?, ?, ?)""",
            subject_id, topic_id, question_id, float(score), int(hint), answer[:4000], json.dumps(feedback or {}), time.time(),
        )

    def attempts(self, subject_id):
        rows = self._all(
            """SELECT a.*, q.body, t.title AS topic FROM attempts a LEFT JOIN questions q ON q.id = a.question_id
               LEFT JOIN topics t ON t.id = a.topic_id WHERE a.subject_id = ? ORDER BY a.created, a.id""",
            subject_id,
        )
        for row in rows:
            row["feedback"] = json.loads(row["feedback"])
            row["question"] = json.loads(row.pop("body") or "{}")
        return rows

    # ------------------------------------------------------------ flashcards
    def add_cards(self, subject_id, topic_id, cards):
        """cards: [{front, back, source}]. Skips fronts that already exist. Returns how many were added."""
        now, added = time.time(), 0
        with self._db(write=True) as db:
            have = {_plain(row["front"]) for row in db.execute("SELECT front FROM cards WHERE subject_id = ?", (subject_id,))}
            for card in cards:
                if _plain(card["front"]) in have:
                    continue
                have.add(_plain(card["front"]))
                db.execute(
                    """INSERT INTO cards(subject_id, topic_id, front, back, source, due, created)
                       VALUES(?, (SELECT id FROM topics WHERE id = ?), ?, ?, ?, ?, ?)""",
                    (subject_id, topic_id, card["front"], card["back"], card.get("source", ""), now, now),
                )
                added += 1
        return added

    def cards(self, subject_id):
        return self._all(
            """SELECT c.*, t.title AS topic FROM cards c LEFT JOIN topics t ON t.id = c.topic_id
               WHERE c.subject_id = ? ORDER BY c.due, c.id""",
            subject_id,
        )

    def review_card(self, card, rating, schedule):
        """Save a new schedule (from learner.next_review) and log the review.

        Does nothing if the card was deleted or reviewed since it was read: a second click, or another tab.
        """
        with self._db(write=True) as db:
            changed = db.execute(
                "UPDATE cards SET ease = ?, interval = ?, repetitions = ?, lapses = ?, due = ? WHERE id = ? AND due = ?",
                (schedule["ease"], schedule["interval"], schedule["repetitions"], schedule["lapses"], schedule["due"], card["id"], card["due"]),
            ).rowcount
            if changed:
                db.execute(
                    """INSERT INTO reviews(subject_id, card_id, topic_id, rating, created)
                       SELECT subject_id, id, topic_id, ?, ? FROM cards WHERE id = ?""",
                    (rating, time.time(), card["id"]),
                )

    def delete_card(self, card_id):
        self._run("DELETE FROM cards WHERE id = ?", card_id)

    def reviews(self, subject_id):
        return self._all("SELECT * FROM reviews WHERE subject_id = ? ORDER BY created", subject_id)

    # ------------------------------------------------------------ settings
    def get(self, key, default=None):
        row = self._one("SELECT value FROM settings WHERE key = ?", key)
        return json.loads(row["value"]) if row else default

    def put(self, key, value):
        self._run("INSERT INTO settings(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value", key, json.dumps(value))

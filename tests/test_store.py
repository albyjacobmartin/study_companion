"""What the companion remembers: nothing may be lost, whatever happens half way."""
import sqlite3
import threading
import time
import unittest
from datetime import date, datetime, timedelta

from tests.helpers import CompanionTest

from companion import learner
from companion.pdf import Chunk, Document, Page, Topic
from companion.store import Store


def document(*titles, text="Some text about this topic."):
    """A parsed PDF with one page, one topic per title and one chunk per topic."""
    body = "\n".join(f"{title} {text}" for title in titles)
    chunks, at = [], 0
    for i, title in enumerate(titles):
        part = f"{title} {text}"
        chunks.append(Chunk(1, at, at + len(part), i, title, part))
        at += len(part) + 1
    return Document("Notes", [Page(1, body)], [], [], [Topic(title, 1) for title in titles], chunks)


class StoreTest(CompanionTest):
    def setUp(self):
        super().setUp()
        self.store = Store(self.folder / "data" / "companion.db")
        self.physics = self.store.add_subject("Physics")

    def topic_ids(self, subject_id=None):
        return {topic["title"]: topic["id"] for topic in self.store.topics(subject_id or self.physics)}

    def counts(self):
        tables = ("subjects", "files", "pages", "topics", "chunks", "messages", "questions", "attempts", "cards", "reviews")
        return {table: self.store._one(f"SELECT count(*) AS n FROM {table}")["n"] for table in tables}


class SubjectTest(StoreTest):
    def test_the_same_name_is_the_same_subject(self):
        self.assertEqual(self.store.add_subject("  physics "), self.physics)
        self.assertEqual(len(self.store.subjects()), 1)

    def test_a_name_is_required(self):
        with self.assertRaises(ValueError):
            self.store.add_subject("   ")
        with self.assertRaises(ValueError):
            self.store.rename_subject(self.physics, "")

    def test_renaming(self):
        chemistry = self.store.add_subject("Chemistry")
        with self.assertRaises(ValueError):
            self.store.rename_subject(chemistry, "PHYSICS")
        self.store.rename_subject(self.physics, "physics")  # changing only the capitals is fine
        self.store.rename_subject(chemistry, "Organic Chemistry")
        self.assertEqual([s["name"] for s in self.store.subjects()], ["physics", "Organic Chemistry"])

    def test_exam_plan_is_kept(self):
        self.store.plan_exam(self.physics, "2027-01-20", 60)
        subject = self.store.subject(self.physics)
        self.assertEqual((subject["exam_date"], subject["minutes"]), ("2027-01-20", 60))
        self.store.plan_exam(self.physics, None, 30)
        self.assertIsNone(self.store.subject(self.physics)["exam_date"])

    def test_an_exam_date_brings_back_cards_that_were_put_off_too_long(self):
        self.store.add_cards(self.physics, None, [{"front": "V", "back": "I R"}])
        far = {"ease": 2.5, "interval": 90, "repetitions": 6, "lapses": 0, "due": time.time() + 90 * learner.DAY}
        self.store.review_card(self.store.cards(self.physics)[0], "good", far)
        self.store.plan_exam(self.physics, (date.today() + timedelta(days=200)).isoformat(), 45)
        self.assertEqual(self.store.cards(self.physics)[0]["due"], far["due"])
        self.store.plan_exam(self.physics, (date.today() + timedelta(days=10)).isoformat(), 45)
        self.assertEqual(datetime.fromtimestamp(self.store.cards(self.physics)[0]["due"]).date(), date.today() + timedelta(days=9))

    def test_deleting_a_subject_takes_everything_with_it(self):
        chemistry = self.store.add_subject("Chemistry")
        for subject in (self.physics, chemistry):
            self.store.save_document(subject, "notes.pdf", "sha", document("1. Ohm's Law", "2. Power"))
            topic = self.store.topics(subject)[0]["id"]
            self.store.add_message(subject, "user", "Hello")
            question = self.store.add_question(subject, topic, {"question": "What is V?"})
            self.store.add_attempt(subject, topic, question, 1.0)
            self.store.add_cards(subject, topic, [{"front": "V", "back": "I R"}])
            card = self.store.cards(subject)[0]
            self.store.review_card(card, "good", learner.next_review(card, "good", time.time()))
        self.store.delete_subject(self.physics)
        self.assertEqual(self.counts(), {"subjects": 1, "files": 1, "pages": 1, "topics": 2, "chunks": 2, "messages": 1,
                                         "questions": 1, "attempts": 1, "cards": 1, "reviews": 1})
        self.assertEqual(self.store.subjects()[0]["name"], "Chemistry")

    def test_a_new_subject_never_gets_the_id_of_a_deleted_one(self):
        """A job may still be writing for the deleted subject."""
        self.store.delete_subject(self.physics)
        self.store.add_subject("Music")
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.add_message(self.physics, "assistant", "A late answer about physics")


class NotesTest(StoreTest):
    def test_a_changed_file_keeps_its_progress(self):
        self.store.save_document(self.physics, "notes.pdf", "old", document("1. Ohm's Law", "2. Power", "3. Fields"))
        before = self.topic_ids()
        self.store.add_attempt(self.physics, before["1. Ohm's Law"], None, 1.0)
        self.store.save_document(self.physics, "notes.pdf", "new", document("1. Ohm's  LAW", "1b. Resistance", "2. Power"))
        after = self.topic_ids()
        self.assertEqual(after["1. Ohm's  LAW"], before["1. Ohm's Law"])
        self.assertEqual(after["2. Power"], before["2. Power"])
        self.assertNotIn(after["1b. Resistance"], before.values())
        self.assertEqual([t["title"] for t in self.store.topics(self.physics)], ["1. Ohm's  LAW", "1b. Resistance", "2. Power"])
        self.assertEqual(self.store.attempts(self.physics)[0]["topic_id"], before["1. Ohm's Law"])

    def test_a_removed_topic_keeps_its_history(self):
        self.store.save_document(self.physics, "notes.pdf", "old", document("1. Ohm's Law", "2. Power"))
        gone = self.topic_ids()["2. Power"]
        question = self.store.add_question(self.physics, gone, {"question": "What is P?"})
        self.store.add_attempt(self.physics, gone, question, 0.5)
        self.store.add_cards(self.physics, gone, [{"front": "P", "back": "V I"}])
        self.store.save_document(self.physics, "notes.pdf", "new", document("1. Ohm's Law"))
        attempt, card = self.store.attempts(self.physics)[0], self.store.cards(self.physics)[0]
        self.assertEqual((attempt["score"], attempt["topic_id"], attempt["question"]["question"]), (0.5, None, "What is P?"))
        self.assertEqual((card["front"], card["topic_id"], card["topic"]), ("P", None, None))

    def test_two_topics_with_the_same_title_both_keep_their_progress(self):
        self.store.save_document(self.physics, "notes.pdf", "old", document("Summary", "2. Power", "Summary"))
        before = [topic["id"] for topic in self.store.topics(self.physics)]
        self.store.save_document(self.physics, "notes.pdf", "new", document("Summary", "2. Power", "Summary"))
        self.assertEqual([topic["id"] for topic in self.store.topics(self.physics)], before)

    def test_a_replaced_file_stays_in_its_place(self):
        """The order of the files is the order of study, so correcting unit 1 must not move it behind unit 2."""
        self.store.save_document(self.physics, "unit 1.pdf", "a", document("1. Ohm's Law"))
        time.sleep(0.02)
        self.store.save_document(self.physics, "unit 2.pdf", "b", document("2. Power"))
        time.sleep(0.02)
        self.store.save_document(self.physics, "unit 1.pdf", "c", document("1. Ohm's Law", "1b. Resistance"))
        self.assertEqual([f["name"] for f in self.store.files(self.physics)], ["unit 1.pdf", "unit 2.pdf"])
        self.assertEqual([t["title"] for t in self.store.topics(self.physics)], ["1. Ohm's Law", "1b. Resistance", "2. Power"])

    def test_a_failed_save_changes_nothing(self):
        self.store.save_document(self.physics, "notes.pdf", "old", document("1. Ohm's Law", "2. Power"))
        before = self.counts(), self.store.files(self.physics), self.store.chunks(self.physics), self.store.topics(self.physics)
        broken = document("1. Ohm's Law", "9. New")
        broken.chunks[1].topic = 7  # points nowhere, so the save fails after the old chunks were deleted
        with self.assertRaises(IndexError):
            self.store.save_document(self.physics, "notes.pdf", "new", broken)
        after = self.counts(), self.store.files(self.physics), self.store.chunks(self.physics), self.store.topics(self.physics)
        self.assertEqual(after, before)

    def test_version_changes_with_the_notes(self):
        versions = [self.store.notes_version(self.physics)]
        self.store.save_document(self.physics, "notes.pdf", "a", document("1. Ohm's Law"))
        versions.append(self.store.notes_version(self.physics))
        self.store.save_document(self.physics, "notes.pdf", "b", document("1. Ohm's Law"))
        versions.append(self.store.notes_version(self.physics))
        self.store.delete_file(self.store.files(self.physics)[0]["id"])
        versions.append(self.store.notes_version(self.physics))
        self.assertEqual(len(set(versions[:3])), 3, "the same number of chunks must still count as a change")
        self.assertNotEqual(versions[3], versions[2])

    def test_a_new_version_gets_new_chunks_and_deleting_removes_them(self):
        self.store.save_document(self.physics, "notes.pdf", "a", document("1. Ohm's Law", "2. Power"))
        old = [c["id"] for c in self.store.chunks(self.physics)]
        file_id = self.store.save_document(self.physics, "notes.pdf", "b", document("1. Ohm's Law"))
        new = [c["id"] for c in self.store.chunks(self.physics)]
        self.assertFalse(set(new) & set(old), "ids are never used again, or a cached index would answer for new text")
        self.assertEqual(self.store.topic_sizes(self.physics), {c["topic_id"]: len(c["text"]) for c in self.store.chunks(self.physics)})
        self.store.delete_file(file_id)
        self.assertEqual(self.store.chunks(self.physics), [])


class PracticeTest(StoreTest):
    def test_messages_come_back_in_order_with_their_extras(self):
        for i in range(5):
            self.store.add_message(self.physics, "user", f"question {i}", mode="Examples")
        messages = self.store.messages(self.physics, limit=3)
        self.assertEqual([m["content"] for m in messages], ["question 2", "question 3", "question 4"])
        self.assertEqual(messages[0]["mode"], "Examples")
        self.store.clear_messages(self.physics)
        self.assertEqual(self.store.messages(self.physics), [])

    def test_questions_and_attempts(self):
        first = self.store.add_question(self.physics, None, {"question": "What is V?", "options": ["a", "b"]})
        self.store.add_question(self.physics, None, {"question": "What is P?"})
        self.assertEqual(self.store.question(first)["options"], ["a", "b"])
        self.assertIsNone(self.store.question(999))
        self.assertEqual(self.store.recent_questions(self.physics), ["What is P?", "What is V?"])
        self.store.add_attempt(self.physics, None, first, 0.5, hint=True, answer="I R", feedback={"mistake": "units"})
        attempt = self.store.attempts(self.physics)[0]
        self.assertEqual((attempt["score"], attempt["hint"], attempt["answer"], attempt["feedback"]["mistake"]), (0.5, 1, "I R", "units"))

    def test_work_is_kept_when_its_topic_disappears_meanwhile(self):
        """Marking an answer takes seconds. In that time another tab can replace the notes."""
        self.store.save_document(self.physics, "notes.pdf", "old", document("1. Ohm's Law", "2. Power"))
        gone = self.topic_ids()["2. Power"]
        self.store.add_cards(self.physics, gone, [{"front": "P", "back": "V I"}])
        card = self.store.cards(self.physics)[0]
        self.store.save_document(self.physics, "notes.pdf", "new", document("1. Ohm's Law"))
        question = self.store.add_question(self.physics, gone, {"question": "What is P?"})
        self.store.add_attempt(self.physics, gone, question, 1.0, answer="V I")
        self.store.add_cards(self.physics, gone, [{"front": "W", "back": "P t"}])
        self.store.review_card(card, "good", learner.next_review(card, "good", time.time()))
        rows = [*self.store.attempts(self.physics), *self.store.cards(self.physics), *self.store.reviews(self.physics)]
        self.assertEqual([row["topic_id"] for row in rows], [None] * 4)

    def test_cards_are_not_added_twice(self):
        cards = [{"front": "What is V?", "back": "I R", "source": "notes.pdf, p.1"}, {"front": "what is V", "back": "again"}]
        self.assertEqual(self.store.add_cards(self.physics, None, cards), 1)
        self.assertEqual(self.store.add_cards(self.physics, None, cards), 0)
        self.assertEqual(self.store.cards(self.physics)[0]["source"], "notes.pdf, p.1")

    def test_reviewing_a_card(self):
        self.store.add_cards(self.physics, None, [{"front": "V", "back": "I R"}, {"front": "P", "back": "V I"}])
        card = self.store.cards(self.physics)[0]
        for _ in range(2):  # a double click counts once
            self.store.review_card(card, "good", learner.next_review(card, "good", time.time()))
        cards = self.store.cards(self.physics)
        self.assertEqual([c["front"] for c in cards], ["P", "V"], "cards that are due come first")
        self.assertEqual(cards[1]["repetitions"], 1)
        self.assertEqual([r["rating"] for r in self.store.reviews(self.physics)], ["good"])

    def test_reviewing_a_card_that_was_just_deleted(self):
        self.store.add_cards(self.physics, None, [{"front": "V", "back": "I R"}])
        card = self.store.cards(self.physics)[0]
        self.store.delete_card(card["id"])
        self.store.review_card(card, "good", learner.next_review(card, "good", time.time()))
        self.assertEqual(self.store.reviews(self.physics), [])

    def test_settings(self):
        self.assertEqual(self.store.get("profile", {}), {})
        self.store.put("profile", {"level": "Beginner"})
        self.store.put("profile", {"level": "Advanced", "interests": "क्रिकेट"})
        self.assertEqual(self.store.get("profile"), {"level": "Advanced", "interests": "क्रिकेट"})


class SafetyTest(StoreTest):
    def test_every_read_works_on_an_empty_database(self):
        empty = Store(self.folder / "empty" / "companion.db")
        for name in ("files", "topics", "chunks", "messages", "recent_questions", "attempts", "cards", "reviews"):
            with self.subTest(name):
                self.assertEqual(getattr(empty, name)(1), [])
        self.assertEqual(empty.subjects(), [])
        self.assertIsNone(empty.subject(1))
        self.assertIsNone(empty.question(1))
        self.assertEqual(empty.page_text(1, 1), "")
        self.assertEqual(empty.notes_version(1), (0, 0))
        self.assertFalse(empty.sha_in_use("x"))
        self.assertIsNone(empty.get("anything"))

    def test_everything_survives_a_restart(self):
        self.store.save_document(self.physics, "notes.pdf", "a", document("1. Ohm's Law"))
        again = Store(self.store.path)
        self.assertEqual([t["title"] for t in again.topics(self.physics)], ["1. Ohm's Law"])

    def test_many_threads_writing_at_once(self):
        errors = []

        def work(number):
            try:
                own = self.store.add_subject("Shared subject")
                self.store.add_cards(own, None, [{"front": f"card {i}", "back": "x"} for i in range(5)])
                for i in range(6):
                    self.store.add_attempt(own, None, None, 1.0)
                    self.store.save_document(own, f"file {number % 2}.pdf", f"{number}-{i}", document("1. A", "2. B"))
            except Exception as exc:
                errors.append(repr(exc))

        threads = [threading.Thread(target=work, args=(n,)) for n in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        shared = self.store.add_subject("Shared subject")
        self.assertEqual(len(self.store.subjects()), 2)
        self.assertEqual(len(self.store.attempts(shared)), 36)
        self.assertEqual(len(self.store.cards(shared)), 5, "the same cards added by several threads are stored once")
        self.assertEqual((len(self.store.files(shared)), len(self.store.topics(shared)), len(self.store.chunks(shared))), (2, 4, 4))

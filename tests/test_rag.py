"""Adding, finding, replacing and removing notes."""
import unittest

from tests.helpers import BODY, HEADING, PHYSICS, CompanionTest, make_pdf

from companion import config, rag
from companion.pdf import UnreadablePDF

WAVES = [[
    ("5. Sound Waves", HEADING),
    ("Sound is a wave of pressure that needs a medium such as air or water to travel.", BODY),
    ("Its pitch depends on the frequency, which is measured in hertz.", BODY),
]]


def long_topic(sentences=40):
    """One topic that needs several chunks. Every sentence has a number of its own."""
    return [[("6. Thermodynamics", HEADING)] + [(f"Fact {n} about heat engines says that entropy rises in step {n} of the cycle.", BODY) for n in range(sentences)]]


def element(n):
    """A name without digits, because lines that differ only in their numbers look like a page footer."""
    return "el" + "".join("abcdefghij"[int(digit)] for digit in f"{n:02d}")


def many_topics(count):
    """A large file: one short topic on each page, so one chunk each."""
    return [[(f"{n}. Element {element(n)}", HEADING), (f"The element {element(n)} melts at {n * 7} degrees.", BODY)] for n in range(1, count + 1)]


class RagTest(CompanionTest):
    def ids(self, subject_id):
        return {str(chunk["id"]) for chunk in rag.store().chunks(subject_id)}

    def pdfs(self):
        return sorted(path.name for path in config.PDF_DIR.glob("*"))

    def ask(self, subject_id, question, **options):
        found = rag.retrieve(subject_id, question, **options)
        return found, found.passages[0] if found.passages else None


class IndexTest(RagTest):
    def test_adding_a_file(self):
        subject = self.subject()
        added = rag.add_pdf(subject, "notes.pdf", make_pdf(PHYSICS))
        self.assertEqual((added.status, added.topics, added.pages, added.unreadable), ("added", 4, 2, []))
        self.assertEqual([t["title"] for t in rag.store().topics(subject)], ["1. Ohm's Law", "2. Electric Power", "3. Capacitors", "4. Magnetic Induction"])
        self.assertEqual(self.pdfs(), [rag.store().files(subject)[0]["sha"] + ".pdf"])

    def test_the_same_file_again_changes_nothing(self):
        subject = self.subject()
        self.add_notes(subject)
        before = self.ids(subject)
        again = self.add_notes(subject)
        self.assertEqual((again.status, again.topics, again.pages), ("unchanged", 4, 2))
        self.assertEqual(self.ids(subject), before)


class RetrieveTest(RagTest):
    QUESTIONS = {
        "What is the formula of Ohm's law?": ("Ohm's Law", 1, "V = I R"),
        "How is power measured?": ("Electric Power", 1, "watts"),
        "What does a capacitor store?": ("Capacitors", 2, "stores charge"),
        "Who discovered that a changing flux induces a voltage?": ("Magnetic Induction", 2, "Faraday"),
    }

    def test_the_right_passage_comes_first(self):
        subject = self.subject()
        self.add_notes(subject)
        topics = {t["title"].split(". ")[1]: t["id"] for t in rag.store().topics(subject)}
        for question, (section, page, text) in self.QUESTIONS.items():
            with self.subTest(question=question):
                found, best = self.ask(subject, question)
                self.assertTrue(found.covered)
                self.assertEqual((best.file, best.page, best.section, best.topic), ("notes.pdf", page, section, topics[section]))
                self.assertIn(text, best.text)

    def test_neighbouring_chunks_are_joined_without_repeating_text(self):
        subject = self.subject()
        self.add_notes(subject, long_topic())
        chunks = rag.store().chunks(subject)
        self.assertGreater(len(chunks), 4)
        self.assertGreater(sum(c["text"].count("about heat engines") for c in chunks), 40)  # they do overlap
        found, best = self.ask(subject, "How does entropy rise in heat engines?")
        self.assertEqual(len(found.passages), 1)
        self.assertEqual(best.chunk_ids, tuple(c["id"] for c in chunks))
        for n in range(40):
            self.assertEqual(best.text.count(f"Fact {n} about"), 1, n)

    def test_different_topics_and_pages_are_never_joined(self):
        subject = self.subject()
        self.add_notes(subject)
        found, _ = self.ask(subject, "voltage current charge law")
        for passage in found.passages:
            chunks = [c for c in rag.store().chunks(subject) if c["id"] in passage.chunk_ids]
            self.assertEqual({(c["topic_id"], c["page"]) for c in chunks}, {(passage.topic, passage.page)})

    def test_no_more_than_asked_for(self):
        subject = self.subject()
        self.add_notes(subject, many_topics(30))
        found, _ = self.ask(subject, "At how many degrees does the element melt?", k=3)
        self.assertEqual(sum(len(p.chunk_ids) for p in found.passages), 3)

    def test_a_question_the_notes_do_not_cover(self):
        subject = self.subject()
        self.add_notes(subject)
        self.assertFalse(rag.retrieve(subject, "Which mammals hibernate during winter?").covered)

    def test_a_subject_without_notes(self):
        found = rag.retrieve(self.subject(), "What is Ohm's law?")
        self.assertEqual((found.passages, found.covered), ([], False))

    def test_subjects_do_not_mix(self):
        physics, music = self.subject("Physics"), self.subject("Music")
        self.add_notes(physics)
        self.add_notes(music, WAVES, name="waves.pdf")
        self.assertEqual({p.file for p in rag.retrieve(music, "voltage and frequency").passages}, {"waves.pdf"})
        self.assertEqual({p.file for p in rag.retrieve(physics, "voltage and frequency").passages}, {"notes.pdf"})

    def test_a_typing_mistake_is_forgiven(self):
        subject = self.subject()
        self.add_notes(subject)
        self.assertEqual(self.ask(subject, "What is a capasitor?")[1].section, "Capacitors")

    def test_a_follow_up_is_searched_with_the_question_before_it(self):
        subject = self.subject()
        self.add_notes(subject)
        earlier = ["What is a capacitor?", "Give me an example of it"]
        self.assertEqual(self.ask(subject, "And why does it do that?", earlier=earlier)[1].section, "Capacitors")
        self.assertEqual(self.ask(subject, "What is Ohm's law?", earlier=earlier)[1].section, "Ohm's Law")
        self.assertEqual(rag.search_query("What is Ohm's law?", earlier), "What is Ohm's law?")
        self.assertEqual(rag.search_query("Why is that?"), "Why is that?")

    def test_the_whole_text_of_a_topic(self):
        subject = self.subject()
        self.add_notes(subject, long_topic(), name="heat.pdf")
        self.add_notes(subject)
        topics = {t["title"]: t["id"] for t in rag.store().topics(subject)}
        passages = rag.topic_passages(subject, topics["6. Thermodynamics"])
        text = " ".join(p.text for p in passages)
        self.assertEqual([text.count(f"Fact {n} about") for n in range(40)], [1] * 40)
        self.assertEqual({p.topic for p in rag.topic_passages(subject, topics["3. Capacitors"])}, {topics["3. Capacitors"]})
        self.assertEqual(rag.topic_passages(subject, 9999), [])


class ReplaceTest(RagTest):
    def test_an_unreadable_new_version_keeps_the_old_notes(self):
        subject = self.subject()
        self.add_notes(subject)
        before, pdfs = self.ids(subject), self.pdfs()
        for data in (b"", b"not a pdf at all", make_pdf(PHYSICS)[:300], make_pdf(PHYSICS, password="secret")):
            with self.assertRaises(UnreadablePDF):
                rag.add_pdf(subject, "notes.pdf", data)
        self.assertEqual(rag.add_pdf(subject, "notes.pdf", make_pdf([[], []])).status, "empty")
        self.assertEqual((self.ids(subject), self.pdfs()), (before, pdfs))
        self.assertEqual(self.ask(subject, "What is Ohm's law?")[1].section, "Ohm's Law")

    def test_a_save_that_fails_leaves_nothing_behind(self):
        subject = self.subject()
        self.add_notes(subject)
        before, pdfs = self.ids(subject), self.pdfs()

        def fails(*args):
            raise OSError("disk full")

        self.set(rag.store(), "save_document", fails)
        for name in ("notes.pdf", "waves.pdf"):
            with self.assertRaises(OSError):
                rag.add_pdf(subject, name, make_pdf(WAVES))
        self.assertEqual((self.ids(subject), self.pdfs()), (before, pdfs))

    def test_a_new_version_replaces_the_old_one(self):
        subject = self.subject()
        self.add_notes(subject)
        old_ids, old_pdfs, topic = self.ids(subject), self.pdfs(), rag.store().topics(subject)[0]["id"]
        self.ask(subject, "What is Ohm's law?")  # fills the cache
        changed = [PHYSICS[0] + [("Superconductors have no resistance at all when they are very cold.", BODY)], PHYSICS[1][3:]]
        self.assertEqual(rag.add_pdf(subject, "notes.pdf", make_pdf(changed)).status, "updated")
        self.assertIn("Superconductors", self.ask(subject, "What about superconductors?")[1].text)
        self.assertNotIn("capacitor", " ".join(p.text for p in rag.retrieve(subject, "What does a capacitor store?").passages))
        self.assertEqual(rag.store().topics(subject)[0]["id"], topic)  # and with it the progress
        self.assertEqual(len(self.pdfs()), 1)
        self.assertNotEqual(self.pdfs(), old_pdfs)
        self.assertFalse(self.ids(subject) & old_ids)


class RemoveTest(RagTest):
    def test_removing_a_file(self):
        subject = self.subject()
        self.add_notes(subject)
        self.add_notes(subject, WAVES, name="waves.pdf")
        notes, waves = rag.store().files(subject)
        rag.remove_file(notes)
        self.assertEqual(self.pdfs(), [waves["sha"] + ".pdf"])
        self.assertEqual({p.file for p in rag.retrieve(subject, "voltage and frequency").passages}, {"waves.pdf"})
        rag.remove_file(waves)
        self.assertEqual((self.pdfs(), self.ids(subject)), ([], set()))
        self.assertEqual(rag.retrieve(subject, "voltage").passages, [])

    def test_a_pdf_that_another_subject_uses_is_kept(self):
        first, second = self.subject("Physics"), self.subject("Exam revision")
        for subject in (first, second):
            self.add_notes(subject)
        self.assertEqual(len(self.pdfs()), 1)
        rag.remove_file(rag.store().files(first)[0])
        self.assertEqual(len(self.pdfs()), 1)
        self.assertEqual(self.ask(second, "What is Ohm's law?")[1].section, "Ohm's Law")
        rag.delete_subject(second)
        self.assertEqual(self.pdfs(), [])

    def test_deleting_a_subject(self):
        kept, gone = self.subject("Music"), self.subject("Physics")
        self.add_notes(kept, WAVES, name="waves.pdf")
        self.add_notes(gone)
        rag.delete_subject(gone)
        self.assertEqual([s["name"] for s in rag.store().subjects()], ["Music"])
        self.assertEqual(self.pdfs(), [rag.store().files(kept)[0]["sha"] + ".pdf"])
        self.assertIn("Sound", self.ask(kept, "What is sound?")[1].text)

        again = self.subject("Biology")  # SQLite may give it the id of the deleted subject
        self.assertEqual(rag.retrieve(again, "What is Ohm's law?").passages, [])
        self.add_notes(again, WAVES, name="waves.pdf")
        self.assertEqual({p.file for p in rag.retrieve(again, "voltage and sound").passages}, {"waves.pdf"})


if __name__ == "__main__":
    unittest.main()

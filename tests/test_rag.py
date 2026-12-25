"""Indexing and finding passages, with fake embedders and a real ChromaDB in a temporary folder."""
import threading
import unittest
from unittest import mock

from tests.helpers import BODY, HEADING, PHYSICS, CompanionTest, make_pdf

from companion import config, rag, search
from companion.nim import ModelError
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

    def stored(self, subject_id, embedder):
        """The chunk ids that have a vector."""
        return set(rag._collection(subject_id, embedder).get(include=[])["ids"])

    def pdfs(self):
        return sorted(path.name for path in config.PDF_DIR.glob("*"))

    def ask(self, subject_id, question, **options):
        found = rag.retrieve(subject_id, question, **options)
        return found, found.passages[0] if found.passages else None

    def damage_vectors(self):
        self._close_vectors()
        folder = config.DATA_DIR / "vectors"
        for extra in folder.glob("chroma.sqlite3-*"):
            extra.unlink()
        (folder / "chroma.sqlite3").write_bytes(b"this is not a database" * 500)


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
        before, embedded = self.ids(subject), self.hosted.passages
        again = self.add_notes(subject)
        self.assertEqual((again.status, again.topics, again.pages), ("unchanged", 4, 2))
        self.assertEqual((self.ids(subject), self.hosted.passages), (before, embedded))

    def test_searchable_before_there_are_any_vectors(self):
        subject = self.subject()
        self.add_notes(subject, vectors=False)
        found, best = self.ask(subject, "What does Lenz's law say?")
        self.assertEqual((found.engine, found.covered, best.section, best.page), ("Keywords only", True, "Magnetic Induction", 2))
        self.assertEqual(self.hosted.queries, [])  # no request that could not help

    def test_vectors_are_built_once(self):
        subject, progress = self.subject(), []
        rag.add_pdf(subject, "notes.pdf", make_pdf(many_topics(70)))
        count = len(self.ids(subject))
        self.assertEqual(rag.build_vectors(subject, self.hosted, progress.append), count)
        self.assertEqual((progress[-1], progress), (1.0, sorted(progress)))
        self.assertEqual(rag.build_vectors(subject, self.hosted), 0)
        self.assertEqual(self.hosted.passages, count)

    def test_the_best_search_that_is_ready_is_used(self):
        subject = self.subject()
        self.add_notes(subject)
        self.assertEqual(rag.engine(subject), ("Hosted (fake) + keywords", self.hosted))
        self.hosted.up = False
        self.assertEqual(rag.engine(subject), ("Keywords only", None))
        self.assertEqual(self.ask(subject, "What is Ohm's law?")[0].engine, "Keywords only")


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
        for vectors in (True, False):
            self.hosted.up = vectors
            for question, (section, page, text) in self.QUESTIONS.items():
                with self.subTest(question=question, vectors=vectors):
                    found, best = self.ask(subject, question)
                    self.assertTrue(found.covered)
                    self.assertEqual((best.file, best.page, best.section, best.topic), ("notes.pdf", page, section, topics[section]))
                    self.assertIn(text, best.text)
                    self.assertEqual([p.score for p in found.passages], sorted([p.score for p in found.passages], reverse=True))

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
        for vectors in (True, False):
            self.hosted.up = vectors
            self.assertFalse(rag.retrieve(subject, "Which mammals hibernate during winter?").covered)

    def test_a_subject_without_notes(self):
        found = rag.retrieve(self.subject(), "What is Ohm's law?")
        self.assertEqual((found.passages, found.covered, found.engine), ([], False, "No notes yet"))
        self.assertEqual(self.hosted.queries, [])

    def test_subjects_do_not_mix(self):
        physics, music = self.subject("Physics"), self.subject("Music")
        self.add_notes(physics)
        self.add_notes(music, WAVES, name="waves.pdf")
        self.assertEqual({p.file for p in rag.retrieve(music, "voltage and frequency").passages}, {"waves.pdf"})
        self.assertEqual({p.file for p in rag.retrieve(physics, "voltage and frequency").passages}, {"notes.pdf"})

    def test_a_typing_mistake_is_forgiven(self):
        subject = self.subject()
        self.add_notes(subject, vectors=False)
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
        self.add_notes(subject, long_topic(), name="heat.pdf", vectors=False)
        self.add_notes(subject, vectors=False)
        topics = {t["title"]: t["id"] for t in rag.store().topics(subject)}
        passages = rag.topic_passages(subject, topics["6. Thermodynamics"])
        text = " ".join(p.text for p in passages)
        self.assertEqual([text.count(f"Fact {n} about") for n in range(40)], [1] * 40)
        self.assertEqual({p.topic for p in rag.topic_passages(subject, topics["3. Capacitors"])}, {topics["3. Capacitors"]})
        self.assertEqual(rag.topic_passages(subject, 9999), [])

    def test_searching_while_vectors_are_being_built(self):
        subject, problems = self.subject(), []
        rag.add_pdf(subject, "notes.pdf", make_pdf(many_topics(70)))

        def search_often():
            try:
                for n in range(1, 25):
                    self.assertIn(element(n), rag.retrieve(subject, f"When does element {element(n)} melt?").passages[0].text)
            except Exception as exc:
                problems.append(exc)

        threads = [threading.Thread(target=search_often), threading.Thread(target=rag.build_vectors, args=(subject, self.hosted))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(problems, [])
        self.assertIs(rag.engine(subject)[1], self.hosted)


class OutageTest(RagTest):
    def test_it_carries_on_where_it_stopped(self):
        subject = self.subject()
        rag.add_pdf(subject, "elements.pdf", make_pdf(many_topics(80)))
        count = len(self.ids(subject))
        self.hosted.fail_after = 40
        with self.assertRaises(ModelError):
            rag.build_vectors(subject, self.hosted)
        done = len(self.stored(subject, self.hosted))
        self.assertTrue(0 < done < count)
        self.assertEqual(rag.hosted_status().kind, "down")

        found, best = self.ask(subject, f"When does element {element(77)} melt?")  # half the vectors are no use yet
        self.assertEqual((found.engine, element(77) in best.text), ("Keywords only", True))

        self.hosted.fail_after = None
        self.assertEqual(rag.build_vectors(subject, self.hosted), count - done)
        self.assertEqual(self.hosted.passages, count)  # nothing was embedded twice
        self.assertEqual(self.stored(subject, self.hosted), self.ids(subject))
        self.assertEqual(self.ask(subject, f"When does element {element(77)} melt?")[0].engine, "Hosted (fake) + keywords")
        self.assertIsNone(rag.hosted_status())

    def test_the_service_fails_while_a_question_is_asked(self):
        subject = self.subject()
        self.add_notes(subject)
        self.hosted.fail_after = 0
        found, best = self.ask(subject, "What does a capacitor store?")
        self.assertEqual((found.engine, best.section, found.covered), ("Keywords only", "Capacitors", True))

    def test_one_missing_vector(self):
        subject = self.subject()
        self.add_notes(subject)
        gone = sorted(self.ids(subject))[-1]
        rag._collection(subject, self.hosted).delete(ids=[gone])
        self.assertEqual([str(c["id"]) for c in rag.missing_vectors(subject, self.hosted)], [gone])
        self.assertEqual(self.ask(subject, "What is Ohm's law?")[0].engine, "Keywords only")
        self.assertEqual(rag.build_vectors(subject, self.hosted), 1)
        self.assertEqual(self.ask(subject, "What is Ohm's law?")[0].engine, "Hosted (fake) + keywords")

    def test_a_store_that_cannot_be_read_is_opened_again(self):
        subject = self.subject()
        self.add_notes(subject)
        broken = mock.Mock()
        broken.get_or_create_collection.return_value.get.side_effect = RuntimeError("Nothing found on disk")
        self._close_vectors()
        rag._chroma = broken
        self.assertEqual(self.ask(subject, "What is Ohm's law?")[0].engine, "Hosted (fake) + keywords")
        broken.close.assert_called_once()

    def test_a_damaged_vector_store(self):
        subject = self.subject()
        self.add_notes(subject)
        self.add_notes(subject, WAVES, name="waves.pdf")
        self.damage_vectors()
        found, best = self.ask(subject, "What does a capacitor store?")
        self.assertEqual((found.engine, best.section, found.covered), ("Keywords only", "Capacitors", True))
        self.assertEqual(rag.engine(subject), ("Keywords only", None))

        self.assertEqual(rag.add_pdf(subject, "notes.pdf", make_pdf(PHYSICS[:1])).status, "updated")
        self.assertEqual(len(self.pdfs()), 2)
        rag.remove_file(subject, rag.store().files(subject)[1])
        self.assertEqual(self.pdfs(), [f["sha"] + ".pdf" for f in rag.store().files(subject)])
        rag.delete_subject(subject)
        self.assertEqual((rag.store().subjects(), self.pdfs()), ([], []))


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
        self.assertEqual(self.ask(subject, "What is Ohm's law?")[0].engine, "Hosted (fake) + keywords")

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
        for embedder in [self.hosted]:
            self.assertFalse(self.stored(subject, embedder) & old_ids)
            rag.build_vectors(subject, embedder)
            self.assertEqual(self.stored(subject, embedder), self.ids(subject))


class RemoveTest(RagTest):
    def test_removing_a_file(self):
        subject = self.subject()
        self.add_notes(subject)
        self.add_notes(subject, WAVES, name="waves.pdf")
        notes, waves = rag.store().files(subject)
        rag.remove_file(subject, notes)
        self.assertEqual(self.pdfs(), [waves["sha"] + ".pdf"])
        for embedder in [self.hosted]:
            self.assertEqual(self.stored(subject, embedder), self.ids(subject))
        self.assertEqual({p.file for p in rag.retrieve(subject, "voltage and frequency").passages}, {"waves.pdf"})
        rag.remove_file(subject, waves)
        self.assertEqual((self.pdfs(), self.stored(subject, self.hosted)), ([], set()))
        self.assertEqual(rag.retrieve(subject, "voltage").engine, "No notes yet")

    def test_a_pdf_that_another_subject_uses_is_kept(self):
        first, second = self.subject("Physics"), self.subject("Exam revision")
        for subject in (first, second):
            self.add_notes(subject)
        self.assertEqual(len(self.pdfs()), 1)
        rag.remove_file(first, rag.store().files(first)[0])
        self.assertEqual(len(self.pdfs()), 1)
        self.assertEqual(self.ask(second, "What is Ohm's law?")[0].engine, "Hosted (fake) + keywords")
        rag.delete_subject(second)
        self.assertEqual(self.pdfs(), [])

    def test_deleting_a_subject(self):
        kept, gone = self.subject("Music"), self.subject("Physics")
        self.add_notes(kept, WAVES, name="waves.pdf")
        self.add_notes(gone)
        rag.delete_subject(gone)
        self.assertEqual([s["name"] for s in rag.store().subjects()], ["Music"])
        self.assertEqual(self.pdfs(), [rag.store().files(kept)[0]["sha"] + ".pdf"])
        names = {collection.name for collection in rag._chroma.list_collections()}
        self.assertEqual(names, {rag._collection(kept, embedder).name for embedder in [self.hosted]})
        self.assertEqual(self.ask(kept, "What is sound?")[0].engine, "Hosted (fake) + keywords")

        again = self.subject("Biology")  # SQLite may give it the id of the deleted subject
        self.assertEqual(rag.retrieve(again, "What is Ohm's law?").engine, "No notes yet")
        self.add_notes(again, WAVES, name="waves.pdf")
        self.assertEqual({p.file for p in rag.retrieve(again, "voltage and sound").passages}, {"waves.pdf"})


class EmbeddingTextTest(unittest.TestCase):
    def test_a_passage_is_embedded_with_its_headings(self):
        self.assertEqual(search.embedding_text("Malaria", "Effects", "Fever."), "Malaria. Effects\nFever.")
        self.assertEqual(search.embedding_text("1. Ohm's Law", "Ohm's Law", "V = I R"), "1. Ohm's Law\nV = I R")


if __name__ == "__main__":
    unittest.main()

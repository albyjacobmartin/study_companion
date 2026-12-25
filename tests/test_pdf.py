"""Reading PDFs: topics, clean text, and an honest message when a file cannot be read."""
import io
import unittest

from pypdf import PdfWriter

from tests.helpers import BODY, HEADING, PHYSICS, TITLE, make_pdf
from companion.pdf import CHUNK_SIZE, UnreadablePDF, read_pdf, words


def drawn(commands):
    """A one-page PDF made by these raw drawing commands."""
    writer = PdfWriter(clone_from=io.BytesIO(make_pdf([[("x", BODY)]])))
    content = writer.pages[0].get_contents()
    content.set_data(commands)
    writer.pages[0].replace_contents(content)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


class Topics(unittest.TestCase):
    def test_numbered_headings_become_topics(self):
        notes = read_pdf(make_pdf(PHYSICS))
        self.assertEqual([t.title for t in notes.topics], ["1. Ohm's Law", "2. Electric Power", "3. Capacitors", "4. Magnetic Induction"])

    def test_a_chunk_is_part_of_one_page_and_never_ends_with_a_heading(self):
        notes = read_pdf(make_pdf(PHYSICS))
        text = {page.number: page.text for page in notes.pages}
        for chunk in notes.chunks:
            self.assertIn(chunk.text, text[chunk.page])
            self.assertNotIn(chunk.text.split("\n")[-1], [h.title for h in notes.headings])

    def test_long_sections_are_cut_between_sentences(self):
        sentences = [f"Sentence {chr(97 + i % 26) * (i % 9 + 3)} explains one more thing about long sections." for i in range(60)]
        notes = read_pdf(make_pdf([[("Long Section", TITLE), *[(s, BODY) for s in sentences]]]))
        self.assertGreater(len(notes.chunks), 1)
        for chunk in notes.chunks:
            self.assertTrue(chunk.text.startswith(("Long Section", "Sentence ")), chunk.text[:40])
            self.assertLess(len(chunk.text), CHUNK_SIZE * 1.4)
        everything = "\n".join(chunk.text for chunk in notes.chunks)
        self.assertEqual([s for s in sentences if s not in everything], [])

    def test_a_numbered_list_is_not_a_row_of_topics(self):
        steps = [("1. Collect the sample", HEADING), ("2. Filter the sample", HEADING), ("3. Weigh the residue", HEADING)]
        text = ("The residue left on the filter paper is the amount of suspended solids in the water.", BODY)
        notes = read_pdf(make_pdf([[("Suspended Solids", TITLE), text, *steps, text, text]]))
        self.assertEqual([t.title for t in notes.topics], ["Suspended Solids"])


class CleanText(unittest.TestCase):
    def test_joined_letters_are_spelled_out(self):
        """Browsers draw "fi" as one shape without letters, and say in /ActualText what it stands for."""
        pdf = drawn(b"BT /F1 12 Tf 40 700 Td (The ) Tj /Span << /ActualText (fi) >> BDC (@) Tj EMC (rst law of thermodynamics) Tj ET")
        self.assertEqual(read_pdf(pdf).pages[0].text, "The first law of thermodynamics")

    def test_running_headers_and_page_numbers_are_dropped(self):
        body = ["Bonds share electrons.", "Metals conduct heat well.", "Acids give away protons.", "Salts dissolve in water."]
        notes = read_pdf(make_pdf([[("Dept. of Chemistry, Sem 2", BODY), (f"{text} This is page text.", BODY), (f"Page {n} of 4", BODY)] for n, text in enumerate(body, 1)]))
        self.assertEqual([page.text for page in notes.pages], [f"{text} This is page text." for text in body])

    def test_words_split_at_the_end_of_a_line(self):
        lines = ["Radio communi-", "cation needs high-", "energy signals. Energy that is high travels far."]
        self.assertIn("communication needs high-energy signals", read_pdf(make_pdf([[(line, BODY) for line in lines]])).pages[0].text.replace("\n", " "))

    def test_words_match_across_spellings(self):
        for one, other in (("tokenise", "Tokenization"), ("CO₂", "co2"), ("parser", "parsing"), ("sulphur", "sulfur"), ("multimodal", "multi-modal")):
            self.assertTrue(set(words(one)) & set(words(other)), (one, other))


class Unreadable(unittest.TestCase):
    def test_a_scanned_page_is_reported(self):
        picture = b"q 595 0 0 842 0 0 cm BI /W 1 /H 1 /BPC 8 /CS /G ID x EI Q"
        self.assertEqual(read_pdf(drawn(picture)).unreadable, [1])

    def test_the_student_is_told_what_to_do(self):
        for data, message in (
            (b"PK\x03\x04 a Word file", "Word"),
            (b"just text", "not a PDF"),
            (make_pdf(PHYSICS, password="secret"), "password"),
            (b"%PDF-1.4\nbroken", "damaged"),
        ):
            with self.subTest(message), self.assertRaisesRegex(UnreadablePDF, message):
                read_pdf(data)

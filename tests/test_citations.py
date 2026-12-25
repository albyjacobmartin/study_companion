"""Citations are checked by code, and nothing unsafe reaches the page."""
import unittest

from companion import citations
from companion.search import Passage

NOTES = [
    Passage("lr.pdf", 3, 1, "GOTO table", "After a reduction the parser uses the GOTO table to find the next state. The item E → . E + T is in the closure.", 1.0),
    Passage("evs.pdf", 7, 2, "BOD", "BOD measures the oxygen that microbes need to break down organic matter in water.", 0.8),
]


def chip(number):
    return f"[p. {number}](app/static/notes/x.pdf#page={number})"


class CheckTest(unittest.TestCase):
    def test_a_backed_citation_stays_and_an_invented_or_wrong_one_goes(self):
        result = citations.check("### A\nBOD measures the oxygen that microbes need [S2][S9][S1].", NOTES, "full")
        self.assertEqual((result.text, result.cited, result.removed), ("### A\nBOD measures the oxygen that microbes need [S2].", [2], 2))
        self.assertEqual(result.grounding, "notes")

    def test_a_section_without_a_valid_citation_is_labelled(self):
        result = citations.check("### A\nBOD measures oxygen for microbes [S2].\n### B\nPlants turn light into sugar [S1].", NOTES, "partial")
        self.assertTrue(result.text.endswith("Plants turn light into sugar.\n\n[general]"))
        self.assertEqual(result.grounding, "mixed")

    def test_no_coverage_means_no_citations(self):
        result = citations.check("### A\nBOD measures the oxygen that microbes need [S2].", NOTES, "none")
        self.assertEqual((result.cited, result.grounding), ([], "general"))

    def test_an_unmarked_statement_from_the_notes_gets_its_source(self):
        result = citations.check("### A\nThe parser uses the GOTO table to find the next state after a reduction.", NOTES)
        self.assertEqual((result.cited, result.added), ([1], 1))

    def test_a_source_typed_in_words_is_dropped(self):
        result = citations.check("### A\nPlants turn light into sugar (biology (2).pdf, page 99).", NOTES)
        self.assertNotIn("99", result.text)
        self.assertEqual(result.grounding, "general")

    def test_citations_next_to_code_formulas_and_grammar_items(self):
        for text in ("After a reduction the parser uses the table `GOTO` [S1].", "The item E → . E + T is in the closure [S1]."):
            self.assertEqual(citations.check(text, NOTES).text, text)
        moved = citations.check("BOD in water: \\[\nD_1 - D_2 [S2]\n\\]", NOTES).text
        self.assertEqual(moved, "BOD in water: \\[D_1 - D_2\\] [S2]")

    def test_a_mark_glued_to_a_word_counts_but_a_table_entry_does_not(self):
        result = citations.check("After a reduction the parser uses the GOTO table to find the next state[S1].", NOTES)
        self.assertEqual(result.cited, [1])
        self.assertNotIn("[S1]", citations.to_markdown(result.text, chip))
        self.assertIn("GOTO[S1]", citations.to_markdown("The entry GOTO[S1] is 4.", chip))

    def test_the_models_own_judgement_is_split_off(self):
        self.assertEqual(citations.split_coverage("**COVERAGE: Partial** - some\n\nHello"), ("partial", "Hello"))
        self.assertEqual(citations.split_coverage("Hello"), (None, "Hello"))


class QuoteTest(unittest.TestCase):
    def test_a_quote_must_be_in_the_notes(self):
        self.assertEqual(citations.find_quote("the oxygen that microbes need", NOTES, preferred=1), 2)
        self.assertEqual(citations.find_quote("the parser uses the GOTO tables to find the next state", NOTES), 1)  # one small slip
        self.assertIsNone(citations.find_quote("BOD is always higher than COD in water", NOTES))

    def test_evidence_in_the_students_words(self):
        self.assertTrue(citations.quoted_from("गरम पानी में ऑक्सीजन", "क्योंकि गरम पानी में ऑक्सीजन कम घुलती है"))
        self.assertFalse(citations.quoted_from("warm water holds less oxygen", "I know this very well"))


class DisplayTest(unittest.TestCase):
    def test_marks_follow_the_punctuation_or_vanish_with_their_space(self):
        self.assertEqual(citations.to_markdown("It shifts [S1].", chip), f"It shifts. {chip(1)}")
        self.assertEqual(citations.to_markdown("It shifts [S1]. Then [general] more.", general=""), "It shifts. Then more.")

    def test_formulas_dollar_signs_and_typed_bullets(self):
        self.assertEqual(citations.to_markdown("• \\(x < y\\) costs $5\n• E \\rightarrow T"), "- $x < y$ costs \\$5\n- E → T")
        self.assertEqual(citations.readable(r"\(a \to b\), C:\to\x and `\to`"), r"\(a \to b\), C:\to\x and `\to`")

    def test_a_star_between_symbols_is_not_formatting(self):
        self.assertEqual(citations.to_markdown("**Parse** id*id by T → T*F, *not* \\(a*b\\)"), "**Parse** id\\*id by T → T\\*F, *not* $a*b$")

    def test_no_outside_image_or_link_survives(self):
        for attack in ("![x](https://evil.example/?q=1)", "![a[b]](https://evil.example/x)", "![x][S1](https://evil.example/x)",
                       "![x][r]\n\n[r]: https://evil.example/x", "[r][S1]: https://evil.example/x", "[click](//evil.example)"):
            shown = citations.to_markdown(attack)
            self.assertNotRegex(shown, r"\]\(|(?m:^\[[^\]\\]*\]:)|!\[", attack)
        self.assertIn("&lt;img", citations.to_markdown("<img src=x>"))

    def test_nothing_half_written_is_shown_while_streaming(self):
        self.assertEqual(citations.while_streaming("COVERAGE: fu"), "")
        for text in ("It shifts [S", "It shifts \\(x + 1"):
            self.assertEqual(citations.while_streaming("COVERAGE: full\n" + text).strip(), "It shifts")


if __name__ == "__main__":
    unittest.main()

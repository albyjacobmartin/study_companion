"""Which sentences of a passage are highlighted as the ones that back an answer."""
import unittest

from tests import helpers  # noqa: F401  (puts the project on the path)
from companion.pdf import words
from views import passage

NOTES = ("3.2 Conflicts\n"
         "A shift/reduce conflict means the parser cannot decide between shifting and reducing.\n"
         "LALR merging may produce new reduce/reduce conflicts. It does not produce new shift/reduce conflicts.")


class PassageTest(unittest.TestCase):
    def marked(self, *said, headings=("3.2 Conflicts",)):
        rows = passage.lines(NOTES)
        return [rows[i][j] for i, j in sorted(passage.backing(rows, said, headings))]

    def test_only_the_sentence_that_backs_the_statement_is_marked(self):
        self.assertEqual(self.marked("The parser cannot decide whether to shift or to reduce."),
                         ["A shift/reduce conflict means the parser cannot decide between shifting and reducing."])
        self.assertEqual(self.marked("Photosynthesis happens in the leaves."), [])

    def test_a_negated_sentence_does_not_back_a_positive_statement(self):
        self.assertEqual(self.marked("LALR merging may produce new reduce/reduce conflicts."),
                         ["LALR merging may produce new reduce/reduce conflicts."])

    def test_statements_are_the_sentences_that_cite_this_passage(self):
        answer = "Merging saves space. [S1] It can add conflicts [S2]. Nothing is cited here."
        for number, sentence in [(1, "Merging saves space."), (2, "It can add conflicts.")]:
            self.assertEqual([words(s) for s in passage.statements(answer, number)], [words(sentence)])

    def test_page_breaks_are_joined_and_numbered_headings_stay_whole(self):
        self.assertEqual(passage.lines("4. Conflicts\nThe parser reads the input from left to right and\nstops at the end."),
                         [["4. Conflicts"], ["The parser reads the input from left to right and stops at the end."]])

    def test_text_from_the_notes_is_escaped(self):
        shown = passage.as_html("The grammar <b>S</b> derives the empty string.", ["The grammar derives the empty string."])
        self.assertIn("&lt;b&gt;S&lt;/b&gt;", shown)
        self.assertTrue(shown.startswith('<mark class="notes">'))


if __name__ == "__main__":
    unittest.main()

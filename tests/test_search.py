"""Keyword search and the notes' own vocabulary."""
import unittest

from companion import search

TEXTS = ["Biochemical Oxygen Demand (BOD) measures oxygen used by microbes.", "A shift/reduce conflict stops the parser.", "Noise is measured in decibels."]


class SearchTest(unittest.TestCase):
    def setUp(self):
        self.index = search.Keywords(TEXTS, ["Water", "Conflicts", "Noise"])

    def test_the_passage_with_the_words_wins(self):
        scores = self.index.scores("parser conflicts")
        self.assertEqual(scores.index(max(scores)), 1)
        self.assertEqual(max(self.index.scores("medieval poetry")), 0)

    def test_typos_and_abbreviations_are_resolved_with_the_notes(self):
        self.assertIn("conflict", self.index.expand("shift reduce conflcit"))
        self.assertIn("Biochemical Oxygen Demand", self.index.expand("What is BOD?"))
        self.assertIn("BOD", self.index.expand("Explain biochemical oxygen demand"))


if __name__ == "__main__":
    unittest.main()

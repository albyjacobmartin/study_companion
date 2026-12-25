"""Keyword search, the notes' own vocabulary, and mixing the two signals."""
import unittest

import numpy as np

from companion import search

TEXTS = ["Biochemical Oxygen Demand (BOD) measures oxygen used by microbes.", "A shift/reduce conflict stops the parser.", "Noise is measured in decibels."]


class SearchTest(unittest.TestCase):
    def setUp(self):
        self.index = search.Keywords(TEXTS, ["Water", "Conflicts", "Noise"])

    def test_the_passage_with_the_words_wins(self):
        self.assertEqual(int(np.argmax(self.index.scores("parser conflicts"))), 1)
        self.assertEqual(self.index.scores("medieval poetry").max(), 0)

    def test_typos_and_abbreviations_are_resolved_with_the_notes(self):
        self.assertIn("conflict", self.index.expand("shift reduce conflcit"))
        self.assertIn("Biochemical Oxygen Demand", self.index.expand("What is BOD?"))
        self.assertIn("BOD", self.index.expand("Explain biochemical oxygen demand"))

    def test_both_signals_count_and_one_alone_is_enough(self):
        words, meaning = np.array([0.0, 2.0, 1.0]), np.array([0.9, 0.1, 0.8])
        self.assertEqual(int(np.argmax(search.combine(words, meaning))), 2)
        self.assertEqual(int(np.argmax(search.combine(words, None))), 1)
        self.assertEqual(int(np.argmax(search.combine(np.zeros(3), meaning))), 0)


if __name__ == "__main__":
    unittest.main()

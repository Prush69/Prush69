"""The dependency-free test suite skips this module without the reader extra."""
import importlib.util
from types import SimpleNamespace
import unittest

HAS_READER = all(importlib.util.find_spec(m) for m in ("numpy", "scipy", "tokenizers", "safetensors"))


@unittest.skipUnless(HAS_READER, "Install the reader extra")
class TestReader(unittest.TestCase):
    def setUp(self):
        from position_lab import reader
        self.reader = reader
        self.docs = [
            ("Red sky", SimpleNamespace(ids=[301, 302], offsets=[(0, 3), (4, 7)])),
            ("Blue bird", SimpleNamespace(ids=[501, 502], offsets=[(0, 4), (5, 9)])),
        ]

    def test_pack(self):
        ids, segs, bounds = self.reader.pack([123], self.docs, [1, 0])
        self.assertEqual(ids, [101, 123, 102, 501, 502, 102, 301, 302, 102])
        self.assertEqual(segs, [0, 0, 0, 1, 1, 1, 1, 1, 1])
        self.assertEqual(bounds, [(3, 5, 1), (6, 8, 0)])

    def test_excludes_question_separators_and_cross_document_spans(self):
        import numpy as np
        ids, _, bounds = self.reader.pack([123], self.docs, [1, 0])
        logits = np.zeros((len(ids), 2))
        logits[[0, 1, 2, 5, 8]] = 1000
        logits[4, 0] = 10
        logits[6, 1] = 8
        self.assertEqual(self.reader.decode(logits, bounds, self.docs), "bird")

    def test_rejects_substrings_inside_words(self):
        self.assertFalse(self.reader.contains("Vienna", {"vien"}))
        self.assertTrue(self.reader.contains("The cat, here!", {"cat"}))
        self.assertFalse(self.reader.contains("That is enough", set()))

    def test_bootstrap_whole_questions(self):
        from position_lab.reader_stats import summarize
        same = summarize([[1, 0, 0, 1, 1], [0, 0, 1, 0, 0]], draws=100)
        self.assertEqual(same["edge_minus_middle"]["ci95"], [0.5, 0.5])
        self.assertEqual(same["alternating_minus_sorted"]["ci95"], [0.0, 0.0])

    def test_context_bound(self):
        with self.assertRaises(ValueError):
            self.reader.forward({}, [0] * 513, [0] * 513)


if __name__ == "__main__":
    unittest.main()

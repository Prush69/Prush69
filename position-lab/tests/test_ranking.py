import itertools
import unittest

from position_lab.ranking import _orders, alternating, evaluate, rank, summarize, tokens


class TestRanking(unittest.TestCase):
    def test_differentiate_overlap_and_rarity(self):
        docs = ["x y", "x y.", "z", "x y!", "x y?"]
        bm, overlap = _orders("x y z", docs)
        self.assertEqual(bm[0], 2)
        self.assertEqual(overlap[-1], 2)

    def test_ties_do_not_follow_input_positions(self):
        original = ("x dog", "x cat", "x bird", "x fish")
        for question in ("x", "no matches", "fish"):
            expected = [[original[i] for i in order] for order in _orders(question, original)]
            for docs in itertools.permutations(original):
                actual = [[docs[i] for i in order] for order in _orders(question, docs)]
                self.assertEqual(actual, expected)

    def test_case_unicode_repetition_and_lengths(self):
        self.assertEqual(tokens("Été… 42?"), ["été", "42"])
        docs = ["CAT", "cat and dog", "bird"]
        self.assertEqual(rank("Cat cat", docs), [0, 1, 2])
        self.assertEqual(rank("x", []), [])
        self.assertEqual(len(rank("x", ["", "!"])), 2)
        with self.assertRaises(ValueError):
            rank("x", ["same", "same"])

    def test_layout(self):
        self.assertEqual(alternating(range(5)), [0, 2, 4, 3, 1])
        self.assertEqual(alternating(range(6)), [0, 2, 4, 5, 3, 1])
        for n in range(2, 31):
            placed = alternating(range(n))
            self.assertEqual(sorted(placed), list(range(n)))
            self.assertEqual((placed[0], placed[-1]), (0, 1))

    def test_discard_non_text_information(self):
        docs = [{"title": "a", "text": "mouse", "isgold": True},
                {"title": "b", "text": "rabbit", "score": 9},
                {"title": "c", "text": "cat", "score": 0}]
        row = {"question": "cat", "ctxs": docs}
        before = evaluate(row, 3)
        self.assertEqual(before[2], 0)
        self.assertEqual(before[3], before[5])
        row.update(answers=["mouse"], ctxs=docs[::-1])
        docs[0].update(score=100, hasanswer=True)
        self.assertEqual(before, evaluate(row, 3))
        docs[1]["isgold"] = True
        with self.assertRaises(ValueError):
            evaluate(row, 3)

    def test_paired_bootstrap_keeps_identical_methods_together(self):
        rows = [(0, 1, 0, 1, 0, 1), (1, 1, 1, 1, 1, 1)]
        stats = summarize(rows, draws=100, seed=0)
        self.assertEqual(stats["bm25_minus_overlap_top1"]["ci95"], [0.0, 0.0])
        self.assertEqual(stats["alternating_minus_sorted_edge"]["gained"], 1)
        self.assertEqual(stats["alternating_minus_sorted_edge"]["lost"], 0)
        self.assertEqual(stats["alternating_minus_sorted_edge"]["estimate"], 0.5)
        self.assertEqual(stats, summarize(rows, draws=100, seed=0))


if __name__ == "__main__":
    unittest.main()

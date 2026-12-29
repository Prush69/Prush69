import unittest
from dataclasses import replace

from position_lab.audit import audit
from position_lab.data import Example


def case(alias, body):
    return Example("demo", "q", (alias,), ("gold\ntext", f"title\n{body}"), 1, "nq")


class TestAudit(unittest.TestCase):
    def test_progressively_stricter_metrics(self):
        rows = [case("*", "irrelevant"), case("20", "2001"), case("New York", "New Yorkers"),
                case("the UK", "In U.K."), case("title", "absent"), case("later", "no\nlater")]
        result = audit(rows)
        self.assertEqual(result["cases"], 6)
        self.assertEqual(result["hits"], dict(upstream=4, nonempty=3, whole_tokens=1))
        self.assertEqual(result["examples"]["partial_only"][1]["witness"], "new yorkers")

    def test_one_hit_per_case_prefer_whole_alias(self):
        row = replace(case("1", "12"), answers=("*", "1", "12"))
        self.assertEqual(audit([row])["hits"], dict(upstream=1, nonempty=1, whole_tokens=1))

    def test_require_gold_first(self):
        with self.assertRaises(ValueError):
            audit([replace(case("x", "y"), position=2)])
        with self.assertRaises(ValueError):
            audit([])

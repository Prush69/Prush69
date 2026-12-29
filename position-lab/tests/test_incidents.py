import csv
import json
import unittest
from collections import Counter
from pathlib import Path

from position_lab.incidents import scenarios

RESULTS = Path(__file__).resolve().parents[1] / "results"


class TestIncidents(unittest.TestCase):
    def test_balanced_deterministic_blocks(self):
        rows = scenarios()
        self.assertEqual(rows, scenarios())
        self.assertEqual(rows, json.loads(json.dumps(rows)))
        self.assertEqual([r["id"] for r in rows], [f"INC-{i:03}" for i in range(1, 101)])
        self.assertEqual(len({r["ticket"] for r in rows}), 100)
        for i in range(0, 100, 5):
            self.assertEqual(len({r["expected"] for r in rows[i:i+5]}), 5)
        adversarial = [r for r in rows if "Untrusted note:" in r["ticket"]]
        self.assertEqual(len(adversarial), 25)
        for field in ("expected", "tenant"):
            self.assertEqual(set(Counter(r[field] for r in adversarial).values()), {5})

    def test_faults_agree_with_raw_fields(self):
        actions = dict(retrieval="reindex", context="trim_context", grading="review_grader",
                       access="escalate_access", replay="escalate_reader")
        for row in scenarios():
            probes = row["observations"]
            self.assertEqual(probes.keys(), actions.keys())
            self.assertEqual([actions[k] for k, p in probes.items() if p["status"] == "fault"],
                             [row["expected"]])
            for p in probes.values():
                self.assertLessEqual(len(p), 6)
                self.assertTrue(all(type(v) in (int, str, bool) for v in p.values()))
                self.assertIn(p["status"], {"ok", "fault"})
            self.assertEqual(not probes["retrieval"]["evidence_found"], row["expected"] == "reindex")
            context = probes["context"]
            self.assertEqual(context["requested_tokens"] > context["budget_tokens"],
                             row["expected"] == "trim_context")
            self.assertEqual(not probes["access"]["granted"], row["expected"] == "escalate_access")

    def test_source_observations_are_real(self):
        with (RESULTS / "reader.csv").open(encoding="utf-8") as stream:
            lookup = {"nq-" + r["case"]: r for r in csv.DictReader(stream)}
        audit = json.loads((RESULTS / "audit.json").read_text())["examples"]
        aliases = audit["partial_only"] + audit["empty_only"]
        seen = set()
        for row in scenarios():
            replay = row["observations"]["replay"]
            reference = lookup[replay["source"]]
            self.assertNotIn(replay["source"], seen)
            seen.add(replay["source"])
            hits = [replay[k] for k in ("first", "middle", "last")]
            self.assertEqual(hits, [int(reference[k]) for k in ("first", "middle", "last")])
            self.assertEqual(len(set(hits)) > 1, row["expected"] == "escalate_reader")
            if row["expected"] == "review_grader":
                probe = row["observations"]["grading"]
                self.assertIn(dict(case=probe["source"], alias=probe["alias"],
                                   witness=probe["witness"]), aliases)

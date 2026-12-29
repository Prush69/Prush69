"""Offline protocol tests. The full corpus audit is documented in docs/data.md."""
import gzip
import hashlib
import io
import json
import unittest
import uuid
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from position_lab import data


class PairedDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "demo.jsonl.gz"
        self.row = {
            "question": "Where is the station?",
            "answers": ["The Hague", "Den Haag"],
            "ctxs": [
                {"title": "A", "text": "one", "isgold": False},
                {"title": "B", "text": "The Hague", "isgold": True, "hasanswer": True},
                {"title": "C", "text": "three", "isgold": False},
            ],
        }
        self.write_rows()

    def write_rows(self):
        with gzip.open(self.path, "wt", encoding="utf-8") as stream:
            for _ in range(2):
                print(json.dumps(self.row), file=stream)

    def test_gold_moves_without_changing_distractor_order(self):
        cases = list(data.natural_questions(self.path, [3, 1, 2], limit=1))
        self.assertEqual([c.position for c in cases], [3, 1, 2])
        self.assertEqual(len({c.case_id for c in cases}), 1)
        for c in cases:
            docs = list(c.documents)
            self.assertEqual(docs.pop(c.position - 1), "B\nThe Hague")
            self.assertEqual(docs, ["A\none", "C\nthree"])

    def test_reject_ambiguous_labels(self):
        for change in [{"isgold": True}, {"hasanswer": True}]:
            with self.subTest(change=change):
                self.row["ctxs"][0] = {"title": "A", "text": "one", **change}
                self.write_rows()
                with self.assertRaises(ValueError):
                    list(data.natural_questions(self.path, [1]))

    def test_no_labels_in_prompt(self):
        case = next(data.natural_questions(self.path, [2]))
        masked = replace(case, answers=("secret",), position=3, case_id="secret")
        prompt = data.format_prompt(case)
        self.assertEqual(prompt, data.format_prompt(masked))
        self.assertIn("Document [2](Title: B) The Hague", prompt)
        self.assertEqual(prompt.count(case.question), 1)
        self.assertEqual(data.format_prompt(case, query_aware=True).count(case.question), 2)

    def test_metric_first_line_alias_and_substring(self):
        case = next(data.natural_questions(self.path, [1]))
        self.assertTrue(data.score(case, "It's in DEN HAAG."))
        self.assertTrue(data.score(case, "Hague"))
        self.assertFalse(data.score(case, "unknown\nDen Haag"))
        self.assertTrue(data.score(replace(case, answers=("12",)), "123"))
        # Parity with upstream, including a documented pathology for NQ row 1452.
        self.assertTrue(data.score(replace(case, answers=("*",)), ""))

    def test_paired_uuid_seed_and_prompt(self):
        cases = list(data.synthetic(2, 4, [1, 3, 4], 831))
        self.assertEqual(cases, list(data.synthetic(2, 4, [1, 3, 4], 831)))
        self.assertNotEqual(cases[0].question, next(data.synthetic(1, 4, [1], 832)).question)
        self.assertEqual(cases[2], next(data.synthetic(1, 4, [4], 831)))
        self.assertEqual(len(cases), 6)
        for case in cases:
            prompt = data.format_prompt(case, query_aware=True)
            records = json.loads(prompt.split("JSON data:\n")[1].split("\n\nKey:")[0])
            self.assertEqual(len(records), 4)
            self.assertEqual(list(records)[case.position - 1], case.question)
            self.assertEqual(records[case.question], case.answers[0])
            self.assertEqual(uuid.UUID(case.question).version, 4)
            self.assertTrue(data.score(case, "value:\n" + case.answers[0].upper()))
            self.assertFalse(data.score(case, case.question))

    def test_reject_invalid_slots(self):
        for slots in [[], [0], [4], [1, 1], [True]]:
            with self.subTest(slots=slots), self.assertRaises(ValueError):
                list(data.synthetic(1, 3, slots))

    def test_download_integrity_and_cache(self):
        path = self.path.parent / "fetch.jsonl.gz"
        content = b"expected bytes"
        digest = hashlib.sha256(content).hexdigest()
        with patch.dict(data.DIGESTS, {10: digest}), patch.object(
            data.urllib.request, "urlopen", side_effect=[io.BytesIO(b"bad"), io.BytesIO(content)]
        ) as fetch:
            with self.assertRaises(ValueError):
                data.download(10, path)
            self.assertFalse(path.exists())
            data.download(10, path)
            data.download(10, path)
            self.assertEqual(fetch.call_count, 2)
            self.assertEqual(path.read_bytes(), content)
            with self.assertRaises(FileExistsError):
                data.download(20, path)

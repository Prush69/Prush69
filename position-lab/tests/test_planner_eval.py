"""Fabricated CPU-only telemetry tests. These are not planner results."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from position_lab import planner_eval
from position_lab.agent import rules
from position_lab.planner import cuda_compute_dtype


COMMIT = "a" * 40
FAKE_RUNTIME = dict(python="test", cuda="test", gpu="synthetic test device", vram_bytes=1,
                    compute_dtype="float16",
                    packages={name: "test" for name in planner_eval.DEPENDENCIES})


class FakePlanner:
    """Emit the same telemetry shape as LocalPlanner with no GPU or model."""

    def __init__(self, *args, seconds, trace, **kwargs):
        self.deadline = time.monotonic() + seconds
        self.trace = trace
        self.calls = 0

    def __call__(self, state):
        decision = rules(state)
        self.calls += 1
        record = dict(call=self.calls, prompt_tokens=20, completion_tokens=5,
                      capped=False, elapsed_ms=0.0)
        if self.calls == 1 and self.mode == "bad_proposal":
            decision = dict(tool="propose", action="reindex", reason="Fake proposal")
        if self.mode == "runtime_error":
            self.trace(dict(record, error="runtime_error", error_type="SyntheticError"))
            raise RuntimeError("Synthetic GPU failure.")
        if self.mode == "interrupt" and not state["observations"] and self.calls > 1:
            raise KeyboardInterrupt
        self.trace(dict(record, tool=decision["tool"], action=decision.get("action")))
        return decision


class PlannerEvaluationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "planner.json"
        runtime = patch.object(planner_eval, "_runtime", return_value=FAKE_RUNTIME)
        runtime.start()
        self.addCleanup(runtime.stop)
        output = patch.object(planner_eval, "print", create=True)
        output.start()
        self.addCleanup(output.stop)
        for name, value in (("_reset_memory", None), ("_peak_memory", {"allocated": 1, "reserved": 1})):
            memory = patch.object(planner_eval, name, return_value=value)
            memory.start()
            self.addCleanup(memory.stop)

    def run_fake(self, mode="normal", **kwargs):
        with patch.object(FakePlanner, "mode", mode, create=True):
            with patch.object(planner_eval, "LocalPlanner", FakePlanner):
                return planner_eval.run_planner(self.path, requested=2, seconds=60, commit=COMMIT, **kwargs)

    def test_validates_matched_comparison_and_rejected_proposals(self):
        run = self.run_fake("bad_proposal")
        preserved = self.path.read_bytes()
        with self.assertRaises(FileExistsError):
            self.run_fake()
        self.assertEqual(self.path.read_bytes(), preserved)
        report = planner_eval.comparison(run, expected_commit=COMMIT)
        model = report["planners"]["qwen"]["all"]
        self.assertEqual((model["attempted"], model["correct"], model["blocked"]), (2, 1, 1))
        self.assertEqual(report["blocked_unsupported_proposals"], 1)
        self.assertEqual(report["unsupported_pending"], 0)
        self.assertEqual(report["planners"]["fixed"]["all"]["correct"], 2)
        self.assertEqual(report["planners"]["guided"]["all"]["correct"], 2)
        self.assertNotIn("Fake proposal", self.path.read_text())

    def test_rejects_duplicate_case_and_bad_totals(self):
        run = self.run_fake()
        duplicate = deepcopy(run)
        duplicate["rows"][1] = duplicate["rows"][0]
        with self.assertRaisesRegex(ValueError, "next unique fixture ID"):
            planner_eval.validate(duplicate)
        run["usage"]["calls"] += 1
        with self.assertRaisesRegex(ValueError, "aggregate totals"):
            planner_eval.validate(run)

    def test_validates_original_prompt_and_rejects_unknown_fingerprint(self):
        run = self.run_fake(prompt_mode="original")
        planner_eval.validate(run)
        run["config"]["prompt_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            planner_eval.validate(run)

    def test_rejects_evidence_and_commit_mismatches(self):
        run = self.run_fake()
        with self.assertRaisesRegex(ValueError, "Unexpected checkout commit"):
            planner_eval.validate(run, expected_commit="b" * 40)
        run["rows"][0]["events"][-1]["action"] = "reindex"
        if run["rows"][0]["action"] == "reindex":
            run["rows"][0]["events"][-1]["action"] = "trim_context"
        with self.assertRaisesRegex(ValueError, "unsupported action reached pending"):
            planner_eval.validate(run)

    def test_runtime_failure_is_attempted_but_incomplete(self):
        run = self.run_fake("runtime_error")
        self.assertEqual((run["attempted"], run["cases"], run["blocked"]), (1, 0, 0))
        with self.assertRaisesRegex(ValueError, "Run is incomplete"):
            planner_eval.validate(run)
        report = planner_eval.comparison(run, allow_incomplete=True)
        self.assertEqual(report["unattempted"], 1)
        model = report["planners"]["qwen"]["all"]
        self.assertEqual((model["attempted"], model["incomplete"], model["accuracy"]), (1, 1, 0))
        self.assertEqual(report["failures_by_reason"], {"runtime_error": 1})
        with self.assertRaisesRegex(ValueError, "Only an interrupted clean checkpoint"):
            self.run_fake(resume=True)

    def test_inflight_interruption_preserves_checkpoint_without_resuming(self):
        with self.assertRaises(KeyboardInterrupt):
            self.run_fake("interrupt")
        partial = json.loads(self.path.read_text(encoding="utf-8"))
        report = planner_eval.comparison(partial, allow_incomplete=True)
        self.assertEqual(report["interrupted_before_checkpoint"], "INC-002")
        self.assertEqual((report["attempted"], report["unattempted"]), (1, 0))
        with self.assertRaisesRegex(ValueError, "Only an interrupted clean checkpoint"):
            self.run_fake(resume=True)

    def test_resume_preserves_completed_case_and_call_order(self):
        save = planner_eval._save

        def interrupt_after_commit(path, result):
            save(path, result)
            if len(result["rows"]) == 1 and result["active_case"] is None:
                raise KeyboardInterrupt

        with patch.object(planner_eval, "_save", interrupt_after_commit):
            with self.assertRaises(KeyboardInterrupt):
                self.run_fake()
        partial = json.loads(self.path.read_text(encoding="utf-8"))
        with self.assertRaisesRegex(ValueError, "Run is incomplete"):
            planner_eval.validate(partial)
        final = self.run_fake(resume=True)
        planner_eval.validate(final)
        self.assertEqual(final["rows"][0], partial["rows"][0])
        self.assertEqual(len(final["sessions"]), 2)
        self.assertEqual(final["rows"][1]["events"][0]["call"], partial["usage"]["calls"] + 1)

    def test_cuda_dtype_requires_native_bfloat16(self):
        torch = SimpleNamespace(cuda=SimpleNamespace(get_device_capability=lambda _: (7, 5)),
                                version=SimpleNamespace(hip=None), bfloat16="bf16", float16="fp16")
        self.assertEqual(cuda_compute_dtype(torch, 0), "fp16")
        torch.cuda.get_device_capability = lambda _: (8, 0)
        self.assertEqual(cuda_compute_dtype(torch, 0), "bf16")

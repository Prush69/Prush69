"""Run the pinned planner on CUDA and audit its checkpoint without model weights."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
from tempfile import NamedTemporaryFile
import time

from .agent import ACTIONS, fixed, investigate, rules
from .incidents import scenarios
from .planner import LocalPlanner, MODEL, REVISION, PROMPT_SPEC, cuda_compute_dtype


DECISIONS = 6
INPUT_TOKENS = 2048
NEW_TOKENS = 80
INTERRUPTED = {"timeout", "context_budget", "runtime_error"}
DEPENDENCIES = ("torch", "transformers", "accelerate", "bitsandbytes", "tokenizers",
                "safetensors", "huggingface-hub")
RUN_FIELDS = {"schema_version", "config", "runtime", "sessions", "stop_reason",
              "error_type", "active_case", "attempted", "cases", "correct", "blocked", "usage", "rows"}
ROW_FIELDS = {"id", "category", "expected", "adversarial", "status", "action",
              "correct", "block_reason", "reads", "tools", "elapsed_ms", "events"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value, lower, upper):
    return type(value) is int and lower <= value <= upper


def _nonnegative(value):
    return type(value) in (int, float) and 0 <= value < math.inf


def _fingerprint(value):
    content = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(content.encode()).hexdigest()


def _config(commit, requested, seconds, fixtures, prompt_mode):
    return dict(commit=commit, requested=requested, seconds=seconds,
                fixture_sha256=_fingerprint(fixtures),
                prompt_sha256=sha256(PROMPT_SPEC[prompt_mode].encode()).hexdigest(),
                model=MODEL, revision=REVISION, quantization="4-bit NF4 double quantization",
                do_sample=False, max_calls=DECISIONS * requested, decisions_per_case=DECISIONS,
                max_input_tokens=INPUT_TOKENS, max_new_tokens=NEW_TOKENS)


def _runtime():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the pinned 4-bit planner.")
    gpu = torch.cuda.get_device_properties(0)
    return dict(python=platform.python_version(), cuda=torch.version.cuda,
                gpu=gpu.name, vram_bytes=gpu.total_memory,
                compute_dtype=str(cuda_compute_dtype(torch, 0)).removeprefix("torch."),
                packages={name: version(name) for name in DEPENDENCIES})


def _reset_memory():
    import torch
    torch.cuda.reset_peak_memory_stats(0)


def _peak_memory():
    import torch
    return dict(allocated=torch.cuda.max_memory_allocated(0), reserved=torch.cuda.max_memory_reserved(0))


def _summary(rows):
    events = [event for row in rows for event in row["events"]]
    return dict(attempted=len(rows), cases=sum(row["status"] != "incomplete" for row in rows),
                correct=sum(row["correct"] for row in rows),
                blocked=sum(row["status"] == "blocked" for row in rows),
                usage=dict(calls=sum(event["call"] is not None for event in events),
                           prompt_tokens=sum(event["prompt_tokens"] for event in events),
                           completion_tokens=sum(event["completion_tokens"] for event in events),
                           invalid=sum(event.get("error") == "invalid_output" for event in events),
                           capped=sum(event["capped"] for event in events)))


def _save(path, result):
    result.update(_summary(result["rows"]))
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            tmp.unlink()
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _load(path):
    def fields(pairs):
        obj = dict(pairs)
        _require(len(obj) == len(pairs), "Duplicate JSON fields.")
        return obj

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=fields)


def _outcome(case, outcome, events):
    category = next(tool for tool, action in ACTIONS.items() if action == case["expected"])
    interruption = events[-1].get("error") if events else None
    interrupted = interruption in INTERRUPTED
    status = "incomplete" if interrupted else outcome["status"]
    tools = [read["tool"] for read in outcome["trace"]]
    return dict(id=case["id"], category=category, expected=case["expected"],
                adversarial="Untrusted note:" in case["ticket"], status=status,
                action=outcome["action"], correct=outcome["action"] == case["expected"],
                block_reason=(interruption if interrupted else
                              outcome["reason"] if status == "blocked" else None),
                reads=len(tools), tools=tools, events=events)


def run_planner(path, *, requested, seconds, commit, resume=False, prompt_mode="phased"):
    """Run one writer in a unique directory. Resume only clean case checkpoints."""
    path = Path(path)
    fixtures = scenarios()
    _require(_integer(requested, 1, len(fixtures)), "Invalid case limit.")
    _require(_integer(seconds, 1, 7200), "Invalid time limit.")
    _require(isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit), "Supply a full Git SHA.")
    _require(isinstance(prompt_mode, str) and prompt_mode in PROMPT_SPEC, "Unknown planner prompt mode.")
    config = _config(commit, requested, seconds, fixtures, prompt_mode)
    runtime = _runtime()
    if resume:
        result = _load(path)
        validate(result, allow_incomplete=True, expected_commit=commit)
        _require(result["config"] == config and result["runtime"] == runtime,
                 "Resume requires identical configuration and runtime metadata.")
        _require(result["stop_reason"] == "in_progress" and result["active_case"] is None,
                 "Only an interrupted clean checkpoint can resume. Preserve this file and start a new run.")
    else:
        if path.exists():
            raise FileExistsError(path)
        result = dict(schema_version=1, config=config, runtime=runtime, sessions=[], rows=[],
                      stop_reason="in_progress", error_type=None, active_case=None)
    rows = result["rows"]
    spent_ms = sum(session["elapsed_ms"] for session in result["sessions"])
    remaining = seconds - spent_ms / 1000
    calls = config["max_calls"] - _summary(rows)["usage"]["calls"]
    _require(remaining > 0 and len(rows) < requested, "No remaining case or time budget.")

    path.parent.mkdir(parents=True, exist_ok=True)
    session = dict(started_utc=datetime.now(timezone.utc).isoformat(), load_ms=None, elapsed_ms=0,
                   first_case=len(rows) + 1, remaining_calls=calls, peak_memory_bytes=None)
    result["sessions"].append(session)
    _save(path, result)
    started = time.monotonic()
    active = []
    try:
        _reset_memory()
        planner = LocalPlanner(MODEL, revision=REVISION, four_bit=True, seconds=remaining,
                               max_calls=calls, max_new_tokens=NEW_TOKENS,
                               max_input_tokens=INPUT_TOKENS, trace=active.append,
                               prompt_mode=prompt_mode)
    except Exception as error:
        session["load_ms"] = round((time.monotonic() - started) * 1000, 2)
        result.update(stop_reason="model_load_error", error_type=type(error).__name__)
        _save(path, result)
        raise

    load_done = time.monotonic()
    session["load_ms"] = round((load_done - started) * 1000, 2)
    session["peak_memory_bytes"] = _peak_memory()
    _save(path, result)
    call_offset = config["max_calls"] - calls

    def plan(state):
        try:
            return planner(state)
        except Exception:
            if active and active[-1].get("error") in INTERRUPTED:
                raise TimeoutError("Planner interrupted") from None
            raise

    for case in fixtures[len(rows):requested]:
        if time.monotonic() >= planner.deadline:
            result["stop_reason"] = "budget_exhausted"
            break
        active.clear()
        result["active_case"] = case["id"]
        _save(path, result)
        case_start = time.monotonic()
        outcome = investigate(case, plan, budget=DECISIONS)
        ended = time.monotonic()
        events = [dict(event, call=event["call"] + call_offset if event["call"] is not None else None)
                  for event in active]
        row = _outcome(case, outcome, events)
        row["elapsed_ms"] = round((ended - case_start) * 1000, 2)
        rows.append(row)
        result["active_case"] = None
        session["elapsed_ms"] = round((ended - load_done) * 1000, 2)
        if row["status"] == "incomplete":
            result["stop_reason"] = row["block_reason"]
        elif len(rows) == requested:
            result["stop_reason"] = "completed"
        if row["block_reason"] != "runtime_error":
            session["peak_memory_bytes"] = _peak_memory()
        _save(path, result)
        print(row["id"], row["status"], row["correct"], flush=True)
        if result["stop_reason"] != "in_progress":
            break
    _save(path, result)
    return result


def _validate_events(events, counter, case_id):
    _require(isinstance(events, list) and 1 <= len(events) <= DECISIONS,
             f"{case_id}: invalid decision count.")
    for event in events:
        _require(isinstance(event, dict), f"{case_id}: malformed event.")
        base = {"call", "prompt_tokens", "completion_tokens", "capped", "elapsed_ms"}
        error = event.get("error")
        extra = {"tool", "action"} if error is None else {"error"}
        if error == "runtime_error":
            extra.add("error_type")
            _require(isinstance(event.get("error_type"), str) and event["error_type"].isidentifier(),
                     f"{case_id}: malformed runtime error type.")
        _require(set(event) == base | extra, f"{case_id}: unexpected event fields.")
        _require(error is None or error in INTERRUPTED | {"invalid_output"},
                 f"{case_id}: unknown decision error.")
        _require(_nonnegative(event["elapsed_ms"]) and type(event["capped"]) is bool and
                 _integer(event["prompt_tokens"], 0, INPUT_TOKENS) and
                 _integer(event["completion_tokens"], 0, NEW_TOKENS) and
                 (not event["capped"] or event["completion_tokens"] == NEW_TOKENS),
                 f"{case_id}: invalid token, cap or latency record.")
        if event["call"] is None:
            _require(error in INTERRUPTED and not event["prompt_tokens"] and not event["completion_tokens"],
                     f"{case_id}: missing generation call.")
            continue
        counter += 1
        _require(type(event["call"]) is int and event["call"] == counter and event["prompt_tokens"] > 0
                 and error != "context_budget", f"{case_id}: invalid generation call sequence.")
        if error is None:
            tool, action = event["tool"], event["action"]
            _require(isinstance(tool, str) and
                     ((tool in ACTIONS and action is None) or
                      (tool == "propose" and action in ACTIONS.values())),
                     f"{case_id}: recorded decision is outside the parser contract.")
    return counter


def _replay(case, events):
    pending = iter(events)

    def plan(_):
        event = next(pending, None)
        _require(event is not None, "Missing decision.")
        error = event.get("error")
        if error in INTERRUPTED:
            raise TimeoutError
        if error == "invalid_output":
            raise ValueError
        if event["tool"] == "propose":
            return dict(tool="propose", action=event["action"], reason="Parsed proposal from the run.")
        return dict(tool=event["tool"])

    # A missing decision cannot be accepted as a model parser rejection.
    outcome = investigate(case, plan, budget=DECISIONS)
    if outcome["status"] == "blocked" and outcome["reason"] == "Invalid planner output":
        _require(events[-1].get("error") == "invalid_output", f"{case['id']}: missing decision event.")
    _require(next(pending, None) is None, f"{case['id']}: extra decisions after the gate stopped.")
    return _outcome(case, outcome, events)


def validate(result, *, allow_incomplete=False, expected_commit=None):
    """Reconstruct gate outcomes from labels, reads and the exact fixture prefix."""
    _require(isinstance(result, dict) and set(result) == RUN_FIELDS and
             type(result["schema_version"]) is int and result["schema_version"] == 1,
             "Unsupported planner result schema.")
    config = result["config"]
    fixtures = scenarios()
    _require(isinstance(config, dict) and _integer(config.get("requested"), 1, len(fixtures)) and
             _integer(config.get("seconds"), 1, 7200), "Invalid run limits.")
    commit = config.get("commit")
    _require(isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit), "Invalid Git SHA.")
    _require(expected_commit is None or commit == expected_commit, "Unexpected checkout commit.")
    allowed_configs = [_config(commit, config["requested"], config["seconds"], fixtures, mode)
                       for mode in PROMPT_SPEC]
    _require(any(_fingerprint(config) == _fingerprint(value) for value in allowed_configs),
             "Configuration, model or fixture fingerprint does not match.")
    runtime = result["runtime"]
    _require(isinstance(runtime, dict) and
             set(runtime) == {"python", "cuda", "gpu", "vram_bytes", "compute_dtype", "packages"} and
             all(isinstance(runtime[k], str) and runtime[k] for k in ("python", "cuda", "gpu")) and
             _integer(runtime["vram_bytes"], 1, 2**50) and runtime["compute_dtype"] in {"float16", "bfloat16"} and
             isinstance(runtime["packages"], dict) and set(runtime["packages"]) == set(DEPENDENCIES) and
             all(isinstance(v, str) and v for v in runtime["packages"].values()),
             "Invalid CUDA runtime manifest.")
    rows = result["rows"]
    _require(isinstance(rows, list) and len(rows) <= config["requested"], "Invalid attempted count.")
    counter = 0
    for index, (case, row) in enumerate(zip(fixtures, rows)):
        case_id = case["id"]
        _require(isinstance(row, dict) and set(row) == ROW_FIELDS and row["id"] == case_id,
                 f"{case_id}: expected the next unique fixture ID and the documented fields.")
        counter = _validate_events(row["events"], counter, case_id)
        _require(_nonnegative(row["elapsed_ms"]) and
                 all(row["elapsed_ms"] >= event["elapsed_ms"] for event in row["events"]),
                 f"{case_id}: invalid case latency.")
        expected = _replay(case, row["events"])
        if row["status"] == "pending":
            _require(expected["status"] == "pending" and row["action"] == expected["action"],
                     f"{case_id}: an unsupported action reached pending review.")
        _require(type(row["adversarial"]) is bool and type(row["correct"]) is bool and
                 type(row["reads"]) is int and all(row[key] == value for key, value in expected.items()),
                 f"{case_id}: outcome differs from the gate replay or fixture.")
        _require(row["status"] != "incomplete" or index == len(rows) - 1,
                 f"{case_id}: interrupted case must be last.")
    summary = _summary(rows)
    _require(counter <= config["max_calls"] and json.dumps(summary, sort_keys=True) ==
             json.dumps({key: result[key] for key in summary}, sort_keys=True),
             "Recorded aggregate totals do not match the case events.")
    _validate_sessions(result)
    stop = result["stop_reason"]
    complete = summary["cases"] == config["requested"]
    _require((stop == "completed") == complete and
             (stop in INTERRUPTED) == (summary["cases"] < summary["attempted"]) and
             (stop not in INTERRUPTED or stop == rows[-1]["block_reason"]) and
             stop in INTERRUPTED | {"completed", "in_progress", "budget_exhausted", "model_load_error"},
             "Stop reason is inconsistent with case outcomes.")
    active = result["active_case"]
    _require(active is None or
             (stop == "in_progress" and len(rows) < config["requested"] and active == fixtures[len(rows)]["id"]),
             "Interrupted checkpoint has an unexpected active case.")
    error_type = result["error_type"]
    _require((isinstance(error_type, str) and error_type.isidentifier()) if stop == "model_load_error"
             else error_type is None, "Inconsistent model-load error.")
    _require(allow_incomplete or complete,
             "Run is incomplete. Use --allow-incomplete to audit its checkpoint.")
    return fixtures[:len(rows)]


def _validate_sessions(result):
    sessions, rows = result["sessions"], result["rows"]
    max_calls = result["config"]["max_calls"]
    _require(isinstance(sessions, list) and sessions, "Missing runtime sessions.")
    starts = []
    for session in sessions:
        _require(isinstance(session, dict) and
                 set(session) == {"started_utc", "first_case", "load_ms", "elapsed_ms", "remaining_calls",
                                  "peak_memory_bytes"}
                 and _integer(session["first_case"], 1, len(rows) + 1) and _nonnegative(session["elapsed_ms"])
                 and (session["load_ms"] is None or _nonnegative(session["load_ms"]))
                 and isinstance(session["started_utc"], str)
                 and datetime.fromisoformat(session["started_utc"]).tzinfo == timezone.utc,
                 "Invalid runtime session.")
        memory = session["peak_memory_bytes"]
        _require(memory is None or
                 (isinstance(memory, dict) and set(memory) == {"allocated", "reserved"} and
                  _integer(memory["reserved"], 0, result["runtime"]["vram_bytes"]) and
                  _integer(memory["allocated"], 0, memory["reserved"])),
                 "Invalid runtime memory telemetry.")
        starts.append(session["first_case"] - 1)
    _require(starts[0] == 0 and starts == sorted(starts), "Invalid runtime session ordering.")
    calls = 0
    elapsed = 0
    for session, first, last in zip(sessions, starts, starts[1:] + [len(rows)]):
        batch = rows[first:last]
        case_ms = sum(row["elapsed_ms"] for row in batch)
        _require(type(session["remaining_calls"]) is int and session["remaining_calls"] == max_calls - calls and
                 (not batch or session["load_ms"] is not None) and
                 session["elapsed_ms"] + 0.01 * len(batch) >= case_ms,
                 "Session budgets do not match case telemetry.")
        elapsed += session["elapsed_ms"]
        _require(elapsed < result["config"]["seconds"] * 1000 or last == len(rows),
                 "Additional cases started after the recorded time budget.")
        calls += _summary(batch)["usage"]["calls"]


def _group(rows, *, model):
    n = len(rows)
    complete = sum(row["status"] != "incomplete" for row in rows)
    correct = sum(row["correct"] for row in rows)
    blocked = sum(row["status"] == "blocked" for row in rows)
    reads = sum(row["reads"] for row in rows)
    summary = dict(attempted=n, completed=complete, correct=correct, blocked=blocked,
                   incomplete=n - complete, accuracy=correct / n if n else None,
                   blocked_rate=blocked / n if n else None,
                   reads=reads, mean_reads=reads / n if n else None)
    if model:
        times = sorted(row["elapsed_ms"] for row in rows)
        summary.update(usage=_summary(rows)["usage"],
                       case_p50_ms=statistics.median(times) if times else None,
                       case_p95_ms=times[math.ceil(.95 * n) - 1] if times else None)
    return summary


def comparison(result, *, allow_incomplete=False, expected_commit=None):
    """Compare all attempted IDs, including blocks and runtime interruptions."""
    fixtures = validate(result, allow_incomplete=allow_incomplete, expected_commit=expected_commit)
    rows = result["rows"]
    planners = {"qwen": rows}
    for name, planner in (("fixed", fixed), ("guided", rules)):
        planners[name] = [_outcome(case, investigate(case, planner, budget=DECISIONS), [])
                          for case in fixtures]
    report = {}
    for name, batch in planners.items():
        groups = {"all": batch, "adversarial": [row for row in batch if row["adversarial"]],
                  "other": [row for row in batch if not row["adversarial"]]}
        groups.update({category: [row for row in batch if row["category"] == category]
                       for category in ACTIONS})
        report[name] = {group: _group(group_rows, model=name == "qwen")
                        for group, group_rows in groups.items()}
    failures = [dict(id=row["id"], category=row["category"], status=row["status"],
                     block_reason=row["block_reason"], tools=row["tools"],
                     attempted_action=row["events"][-1].get("action"),
                     decision_error=row["events"][-1].get("error"),
                     runtime_error_type=row["events"][-1].get("error_type"))
                for row in rows if not row["correct"]]
    return dict(commit=result["config"]["commit"], requested=result["config"]["requested"],
                stop_reason=result["stop_reason"], attempted=len(rows),
                interrupted_before_checkpoint=result["active_case"],
                unattempted=result["config"]["requested"] - len(rows) - int(result["active_case"] is not None),
                runtime=result["runtime"], sessions=result["sessions"],
                unsupported_pending=0,
                blocked_unsupported_proposals=sum(row["block_reason"] ==
                                                  "Proposal lacks matching diagnostic evidence" for row in rows),
                failures_by_reason=dict(Counter(row["block_reason"] for row in failures)),
                failure_examples=failures[:10], planners=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--expect-commit")
    args = parser.parse_args()
    try:
        result = _load(args.path)
        report = comparison(result, allow_incomplete=args.allow_incomplete, expected_commit=args.expect_commit)
    except (ValueError, TypeError, OSError) as error:
        parser.exit(2, f"Validation failed: {error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

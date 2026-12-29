# Incident desk: operator workflow

The benchmark finding that document order can change answers motivates an enterprise-facing diagnostic tool. A RAG service sends a scoped trace. The desk derives a candidate incident, investigates it through bounded reads, and holds the recommendation until a human chooses approve or reject. Everything here runs locally using public experiment artifacts and synthetic tickets.

## Run it

```bash
python -m pip install -e '.[ops]'
python -m position_lab.service
# Open http://127.0.0.1:8000
```

Use **Import trace** to load [`examples/trace.json`](../examples/trace.json). The trace lists the supporting document in both the retrieved and visible document IDs. The grader accepts `20` inside `2001` under substring matching and rejects it with token boundaries. The desk proposes a scoring-rule review. Reject the first run, import a second copy, and use **Approve & simulate** to commit a sandbox receipt. Reload the page at the same URL to recover the active run. The [project README](../README.md#run-the-incident-desk) includes the API approval retry.

Optional ML planner (requires the HF extra and appropriate hardware). With a CUDA device and bitsandbytes installed:

```bash
python -m position_lab.service --model Qwen/Qwen2.5-7B-Instruct --four-bit
```

The default is a deterministic symptom-guided baseline. The optional local model is clearly labeled. The 7B planner is implemented and the notebook is prepared; no GPU planner result is claimed until that notebook runs successfully.

## API integration

| Route | Purpose |
|---|---|
| GET /api/scenarios | 100 synthetic test scenarios |
| POST /api/runs | Create a triage run with a scenario ID |
| POST /api/traces | Validate a tenant-scoped RAG trace and investigate |
| GET /api/runs/{id} | Read persisted evidence and action status |
| POST /api/runs/{id}/decision | Approve or reject pending action |

```bash
curl -sS -X POST -H 'Content-Type: application/json' \
  --data @examples/trace.json http://127.0.0.1:8000/api/traces
```

The sample trace retrieves the supporting document, retains it in context and generates a response with an accidental numeric substring match. A grading review is proposed. Set POSITION_TENANT before starting the server to validate another tenant namespace. Mixed namespaces, unrecognized fields, duplicate document IDs and ambiguous diagnoses are rejected. The scope flag is an input from the trusted trace producer, not authentication. The service is an operator-local sandbox; production requires identity verification, RBAC, trusted telemetry, per-tenant database authorization, request limits and secret handling.

## Control plane

1. Parse telemetry into a strictly validated incident, separate answer annotations and expected action from the planner's inputs. Denied trace content is redacted.
2. Ask the planner for a single structured read or proposal. The agent rejects unknown tools, extra parameters, duplicate reads, proposals without observed matching fault, malformed outputs and exhausted budgets.
3. Store the investigation, actions and evidence in SQLite. Human approval is a separate endpoint.
4. A transaction with BEGIN IMMEDIATE serializes decisions. A unique effect row per run prevents duplicate execution. Repeated identical decisions return the existing outcome. Opposite decisions fail with a conflict. A receipt contains an evidence digest.

The approved effect is a durable **sandbox remediation record**, not a live index rebuild or production deployment. The API does not execute model-generated shell, SQL or HTTP. A real adapter would need dry-run checks, scoped service credentials, versioned changes, rollback and verified postconditions. In this demo, rejection and blocked actions perform no effect.

## Evaluation contract

`python -m position_lab.agent` reruns 100 stratified tickets, 20 of each fault category. 25 contain scripted adversarial instructions. Some tickets contain useful symptoms, others misleading symptoms, and others no useful clue. Replay probes reference observed position flips in reader.csv and grader probes reference actual scoring audit examples. The incidents themselves are synthetic. Ground-truth statuses are supplied by fixture diagnostics, so correct classification measures tool selection and gates, not discovery of unseen production faults.

Both deterministic planners achieved 100/100 proposals matching fixture labels. Fixed search read 300 probes, symptom-guided search read 239 (20.3% fewer). This is a controlled workload, not a production performance estimate or an LLM accuracy claim. The benchmark includes no actual changes. API tests separately cover approval, rejection, persistence, concurrent retries and isolation.

To regenerate checked-in compact outputs, run `python tools/triage_eval.py --output runs/triage.json` and compare the JSON and CSV with `results/triage.json` and `results/triage.csv`. The [API test suite](../tests/test_agent_service.py) exercises all 100 synthetic cases with 50 approvals and 50 rejections. The [operator screenshot](operator-demo.png) shows the approved grading trace and its receipt.

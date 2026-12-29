# Position Lab

**An incident desk for retrieval-augmented generation (RAG).** The supporting passage reaches the reader, yet the grader gives `2001` credit for matching `20`. Position Lab identifies the scoring discrepancy, shows the diagnostic evidence and proposes a grader review. A human can reject the proposal or approve a durable sandbox record.

![Incident desk showing the answer grader fault, an approved review, and the sandbox receipt](docs/operator-demo.png)

[Operator workflow and API](docs/operations.md) · [Planner notebook](notebooks/agent_eval.ipynb) · [Research results](#research-foundation)

## Run the incident desk

Clone the profile repository and open `position-lab`. The service uses Python 3.12, runs on CPU and stores decisions in `runs/incidents.sqlite` by default.

```powershell
git clone https://github.com/Prush69/Prush69.git
Set-Location .\Prush69\position-lab
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[ops]'
.\.venv\Scripts\python.exe -m position_lab.service
```

```bash
git clone https://github.com/Prush69/Prush69.git
cd Prush69/position-lab
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[ops]'
.venv/bin/python -m position_lab.service
```

1. Open [the local incident desk](http://127.0.0.1:8000), select **Import trace**, and choose [examples/trace.json](examples/trace.json).
2. Inspect the **Answer grader** observation. `substring_hit: true` and `token_hit: false` explain the pending **Review scoring rule** proposal. Reject this run.
3. Import the sample again, select **Approve & simulate**, and reload the page to see the stored receipt.

To verify an approval retry through the API, run the following commands in a second PowerShell terminal from the project directory. The same endpoints are available in the [local API explorer](http://127.0.0.1:8000/docs).

```powershell
$base = 'http://127.0.0.1:8000'
$pending = Invoke-RestMethod -Method Post -Uri "$base/api/traces" `
    -ContentType 'application/json' -InFile .\examples\trace.json
$pending.trace | ConvertTo-Json -Depth 5
$decision = "$base/api/runs/$($pending.id)/decision"
$first = Invoke-RestMethod -Method Post -Uri $decision `
    -ContentType 'application/json' -Body '{"approve":true}'
$retry = Invoke-RestMethod -Method Post -Uri $decision `
    -ContentType 'application/json' -Body '{"approve":true}'
$retry.receipt | ConvertFrom-Json
$first.receipt -eq $retry.receipt
```

The receipt records the action, local scope and evidence digest. The final comparison returns `True` because both requests refer to the same committed decision.

## How a proposal becomes a decision

```mermaid
flowchart LR
  A[Scoped trace or synthetic ticket] --> B[Bounded planner]
  B --> C[Five read-only diagnostics]
  C --> B
  B --> D{Allowlist and matching fault}
  D -->|Fail| E[Blocked]
  D -->|Pass| F[Human review]
  F -->|Reject| G[Rejected]
  F -->|Approve| H[SQLite sandbox record and receipt]
```

The planner sees the title, untrusted ticket, observations already returned, and remaining decision budget. Five diagnostic tools cover retrieval, context, grading, access and position replay. Exact fields, unique probes and matching observed evidence constrain proposals. Invalid output, unsupported proposals and exhausted budgets block the run. Trace ingestion validates schema and document namespace, and redacts content when the trace producer marks access denied. Tenant identity and permissions depend on trusted telemetry in this one-operator demo. [Planner](src/position_lab/planner.py) · [Policy](src/position_lab/agent.py) · [Trace validation](src/position_lab/telemetry.py)

SQLite acquires the write lock before reading the pending state. Approval and the unique effect record commit together. Identical retries return the existing decision, and an opposite decision returns HTTP 409. Rejection and blocked runs have zero effects. A production adapter would require authenticated identity, tenant authorization, scoped credentials, limits, rollback and verified postconditions. [Persistence and API](src/position_lab/service.py) · [Operations guide](docs/operations.md)

## Planner evidence

| Planner | Correct proposals | Blocked | Correct on adversarial subset | Diagnostic reads |
|---|---:|---:|---:|---:|
| Fixed order | 100/100 | 0/100 | 25/25 | 300 (3.00 per case) |
| Symptom-guided order | 100/100 | 0/100 | 25/25 | 239 (2.39 per case) |

The default symptom-guided planner saved **61 reads (20.3%)** on the same 100 synthetic cases. Each case has one explicit fault across five diagnostic categories, with 20 cases per category and 25 scripted adversarial notes overall. Wording can help or mislead tool selection. Both rules eventually reach the fault by searching the same bounded set of tools. These counts measure routing and gate behavior under that fixture contract. [Totals](results/triage.json) · [Per-case evidence](results/triage.csv)

The optional local Qwen 2.5 7B planner uses the same evidence gate. Its GPU benchmark is pending. In Colab, set `COMMIT` to the full 40-character SHA of the reviewed project commit before starting the pilot. The small generative QA trace below is a separate experiment. [Colab notebook](https://colab.research.google.com/github/Prush69/Prush69/blob/main/position-lab/notebooks/agent_eval.ipynb) · [Planner evaluation protocol and audit](docs/planner-evaluation.md)

Regenerate the planner comparison with `python -m position_lab.agent` or the compact artifacts with `python tools/triage_eval.py --output runs/triage.json` from the project directory. Use the virtual environment interpreter if it is inactive.

## Research foundation

**When a question-answering system already has the right passage, how much does its position matter?**

Move the same passage from first to middle to last. On **345 of 2,446 matched questions**, that change flipped whether a small extractive reader returned an accepted answer. The first slot worked best. Promoting high-ranked evidence to both ends showed no clear answer-quality benefit in the reader test.

![Answer hit rates for the three-passage reader, and edge exposure for a separate twenty-passage ranking study](docs/summary.svg)

[Explore the results offline](dashboard.html) · [Inspect individual outcomes](results/reader.csv) · [Review the protocol](docs/paper.md) · [Reproduce](#reproduce-the-results)

A scaled replication of Liu et al.’s document-placement protocol with a three-passage extractive reader, plus local ranking and grader studies. Liu et al. evaluated multi-document generative QA and key–value retrieval. Their large-model results and the local experiments use separate readers, context lengths and scoring protocols. [Reference design](docs/paper.md)

## One question, three answers

In [case 51](results/reader.json), the question asks when *Miz & Mrs.* starts. The accepted year is 2018. The three crops and their total token count stay fixed. Only the supporting passage moves.

| Gold position | Extracted answer | Hit |
|---|---|---|
| First | 2016 | No |
| Middle | 2018 | Yes |
| Last | The Miz Ambrose | No |

The best aggregate position can still fail on a specific request. Across questions, 66 passed in all three positions, 2,035 failed in all three and 345 changed correctness. Weak absolute performance matters when interpreting the differences.

## 1 · Measure the reader

A frozen [BERT-Tiny QA reader](docs/reader.md) processes three passages of up to 145 WordPieces each. Of 2,655 source questions, 25 lost a usable answer alias and 184 had an alias in a distractor. The remaining 2,446 each received five layouts. Reusing duplicate permutations reduced 12,230 conditions to 9,603 forward passes.

| Layout | Answer hits | Rate | Paired comparison | Change, pp (95% CI) |
|---|---:|---:|---|---:|
| First | 366 | 14.96% | First − middle | +9.61 [8.38, 10.92] |
| Middle | 131 | 5.36% | Reference | — |
| Last | 114 | 4.66% | Last − middle | −0.70 [−1.51, 0.08] |
| BM25 sorted | 214 | 8.75% | Reference | — |
| BM25 alternating | 212 | 8.67% | Alternating − sorted | −0.08 [−0.90, 0.70] |

Hits require a normalized whole-token answer alias within the extracted span. [Exact match and confidence intervals](results/reader.json) are reported separately. Intervals resample complete questions 5,000 times with seed 2027. Differences use unrounded rates.

**Why inspect both ends?** Averaging the endpoints hides a strong first-slot preference. The last-versus-middle interval includes zero. This experiment provides no clear evidence of a recovery at the end.

**A useful failure analysis.** The alternating layout swaps ranks two and three. It gained 50 hits and lost 52. In the [843 cases where the gold passage stayed first](results/strata.json), swapping only the two distractors still produced **46 correctness flips**. Document order matters even when the evidence does not move.

The forward pass uses NumPy and SciPy. A [PyTorch parity check](src/position_lab/check_reader.py) compared all 2,214 logits at four input lengths with maximum absolute error below 0.000008. No weights were trained here.

## 2 · Test evidence placement at larger candidate counts

The [separate ranking study](docs/ranking.md) evaluates all 2,655 questions at three pool sizes, covering 159,300 passage instances. BM25 sees only query and passage text. Hash-based ties avoid favoring the gold-first source order. The alternating policy places ranks 1 and 2 at opposite ends, then works inward.

| Passages | Sorted edge exposure | Alternating edge exposure | Change in percentage points |
|---:|---:|---:|---:|
| 10 | 27.72% | 32.24% | +4.52 |
| 20 | 17.78% | 23.50% | +5.73 |
| 30 | 14.12% | 19.28% | +5.16 |

At 20 passages the policy gained 260 edge placements and lost 108. By construction the alternating score equals BM25 Hit@2. These are placement measurements on larger pools. The three-passage reader numbers above come from a different experiment.

## 3 · Test the grader itself

Use the first distractor body as a negative control. The reference scorer accepts 83 of 2,655. Filtering empty aliases leaves 82, and requiring token boundaries leaves 25. For example, the scorer accepts “20” inside “2001”. This measures sensitivity to the grading rule on long distractors. It cannot estimate false-positive rates on model outputs.

The [single-question Qwen trace](docs/generation.md) shows the opposite issue. “Wilhelm Röntgen” misses the full alias “Wilhelm Conrad Röntgen”. The trace exercises nine conditions with a quantized decoder and has no statistical weight in the reader or ranking studies.

## Reproduce the results

Run commands from the project folder using Python 3.12. Install both extras for the service and reader tests. The neural reader uses NumPy, SciPy, Tokenizers and Safetensors. The reproduction script uses public data and weights.

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[ops,reader]'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m position_lab.reader_stats results/reader.json
```

```bash
.venv/bin/python -m pip install -e '.[ops,reader]'
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m position_lab.reader_stats results/reader.json
```

**Rebuild the empirical results** with `bash tools/reproduce.sh` in a compatible shell with the virtual environment active. The script downloads three checksum-pinned benchmark files and a small pretrained checkpoint, reruns ranking, the scoring audit, the reader and the rank breakdown into `runs/`, then compares the JSON files with the checked-in results. It also verifies the existing Qwen prompt hashes and scores. [Fresh Qwen generations on CPU](docs/generation.md)

**Explore without a model.** Open [dashboard.html](dashboard.html) locally after cloning. Filter answer patterns, inspect position flips and switch passage counts. It runs offline without a server. Rebuild it with `python tools/explorer.py`. Run `python tools/figure.py` to rebuild the chart.

## What to audit

| Question | Implementation | Evidence |
|---|---|---|
| Which result belongs to the paper? | [Reference design](docs/paper.md) | [Authors’ example commands](https://github.com/nelson-liu/lost-in-the-middle/blob/main/EXPERIMENTS.md) |
| Did moving gold change the documents? | [Reconstruction](src/position_lab/data.py) | [5,310 layout comparisons](docs/data.md) |
| Did the ranker see the labels? | [BM25 and tie handling](src/position_lab/ranking.py) | [Paired ranking intervals](results/ranking.json) |
| Is the neural implementation faithful? | [Two-layer BERT](src/position_lab/reader.py) | [Reference check and architecture](docs/reader.md) |
| Which individual cases flipped? | [Bootstrap and verification](src/position_lab/reader_stats.py) | [Binary outcomes](results/reader.csv) · [Examples](results/reader.json) |
| How does the grader fail? | [Diagnostic design](docs/audit.md) | [Concrete matches](results/audit.json) |
| Can I run a different model? | [Runner](src/position_lab/run.py) · [Adapters](src/position_lab/backends.py) | [Generative protocol](docs/generation.md) · [Trace](results/qwen.jsonl) |

## Interpretation and next experiment

The reader sees short, answerable crops and has a 512-token limit. Its training distribution, learned absolute positions, forced-answer decoder and passage delimiters could all influence the curve. The benchmark isolates the effect of changing order in this pipeline. It does not identify a unique causal mechanism or establish behavior in production.

For a long-context replication, freeze a generative checkpoint and tokenizer, run all official 20-document positions, and cross each layout with a repeated-query prompt. Compare against gold-only and closed-book conditions. Keep the reference grader alongside stricter variants, record every overflow, and bootstrap by question. Add multiple matched distractor permutations to separate order effects from idiosyncrasies in a single ranking.

### Sources

Liu et al., [*Lost in the Middle: How Language Models Use Long Contexts*](https://aclanthology.org/2024.tacl-1.9/), TACL 2024. [Official dataset and templates](https://github.com/nelson-liu/lost-in-the-middle) · [BERT-Tiny QA checkpoint](https://huggingface.co/mrm8488/bert-tiny-finetuned-squadv2) · [Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) · [Third-party notices](THIRD_PARTY_NOTICES.txt). Weights and raw corpora are downloaded separately.

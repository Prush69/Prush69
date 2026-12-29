# Position Lab | RAG incident investigation & evaluation

**From a failing RAG answer to an evidence-backed remediation proposal.** An operator imports a trace or selects a synthetic incident. A bounded planner reads retrieval, context, grading, access and position-replay diagnostics. A human reviews the proposal; a transactional sandbox records an approved change exactly once.

**[Incident desk architecture and API](docs/operations.md)** · **[GPU benchmark notebook](https://colab.research.google.com/github/Prush69/Prush69/blob/main/position-lab/notebooks/agent_eval.ipynb)** · [Evaluation explorer](dashboard.html)

| Demo capability | Measured / implemented |
|---|---|
| Five diagnostic categories | 100 synthetic cases, 25 scripted prompt-injection tickets |
| Baseline triage | 100/100 correct proposals; 239 vs 300 reads for guided vs fixed order |
| Policy enforcement | evidence-backed proposal, bounded reads, rejection and approval separate |
| Persistence | SQLite run history, transactional decisions, duplicate-approval protection |
| Optional local agent | Qwen 2.5 7B JSON planner, GPU notebook prepared; GPU evaluation pending |
| Trace ingestion | strictly validated namespace and schema, redaction for denied traces |

```bash
git clone https://github.com/Prush69/Prush69.git
cd Prush69/position-lab
python -m pip install -e '.[ops]'
python -m position_lab.service
# Open http://127.0.0.1:8000
```

The default demo uses a deterministic baseline. The optional Qwen planner generates decisions locally; no GPU accuracy is claimed yet. Approved actions create durable local records only. No production service is modified. See the operations guide for the trust boundary and further integration needs.

## Research foundation

**When a question-answering system already has the right passage, how much does its position matter?**

Move the same passage from first to middle to last. On **345 of 2,446 matched questions**, that change flipped whether a small extractive reader returned an accepted answer. The first slot worked best. Promoting high-ranked evidence to both ends showed no clear answer-quality benefit in the reader test.

![Answer hit rates for the three-passage reader, and edge exposure for a separate twenty-passage ranking study](docs/summary.svg)

[Explore the results offline](dashboard.html) · [Inspect individual outcomes](results/reader.csv) · [Review the protocol](docs/paper.md) · [Reproduce](#reproduce-the-results)

A scaled replication and extension of Liu et al.’s *Lost in the Middle*. This project reproduces the document-placement protocol, implements an extractive reader with pretrained weights, evaluates two ranking policies and audits the answer grader. The original large-model results are [reported separately](docs/paper.md).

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

Use Python 3.12 and a fresh environment. Run commands from the project folder. The offline tests and lexical experiments use only the standard library. The neural reader uses NumPy, SciPy, Tokenizers and Safetensors. No API key is required.

~~~bash
git clone https://github.com/Prush69/Prush69.git
cd Prush69/position-lab
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[reader]'
python -m unittest discover -s tests -v
python -m position_lab.reader_stats results/reader.json
~~~

**Rebuild the empirical results** with `bash tools/reproduce.sh`. This downloads three checksum-pinned benchmark files and a small pretrained checkpoint, reruns ranking, the scoring audit, the reader and the rank breakdown into `runs/`, then compares each JSON file with the checked-in results. It verifies existing Qwen prompt hashes and scores. To generate fresh Qwen completions, follow [the separate CPU instructions](docs/generation.md).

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

# Can a distractor pass the answer grader?

**83 of 2,655 distractors passed the published scoring rule.** This negative control tests the grader without running a model. The percentages describe long distractor passages and cannot estimate false-positive rates for short generated answers.

For every question in the official 10-document gold-first file, take the body of the first non-gold passage as a deliberately unhelpful prediction. Exclude the title. Score its first line against all annotated answer aliases. Count a question once if any alias matches. Keep the same lowercasing, punctuation removal, article removal and whitespace normalization at each step.

| Rule | Hits | Share of all 2,655 | Removed at this step |
|---|---:|---:|---:|
| Published normalized substring rule | 83 | 3.126% | — |
| Also exclude empty normalized aliases | 82 | 3.089% | 1 |
| Also require complete whitespace-delimited token sequences | 25 | 0.942% | 57 |

Three mechanisms explain why stricter scores need interpretation.

- **Empty strings.** In `nq-1452`, the alias `*` loses its only character during punctuation removal. Every prediction then matches.
- **Partial matches.** In `nq-31`, `20` appears in `2001`. In `nq-222`, `ed` appears in `stampede`. A boundary check blocks both. It also rejects `thylakoid membrane` inside `thylakoid membranes` in `nq-88`, illustrating a possible cost in recall.
- **Surviving matches.** A complete token can occur in the wrong context. Some distractors may also contain legitimate paraphrases or normalized aliases that escaped the dataset's original filtering. The remaining 25 require semantic review.

Keep the published metric for paper comparisons. For a production QA system, inspect changed cases and check whether the generated answer is supported by the cited evidence before adopting a stricter rule.

## Reproduce

From the repository root, after [downloading NQ10](data.md), run the following with the package installed or `PYTHONPATH=src` set.

```bash
python -m position_lab.audit data/nq10.jsonl.gz > results/audit.json
```

The command verifies the source checksum and writes counts, rates and the first three witnesses per category to [audit.json](../results/audit.json). The primary model scorer remains unchanged.

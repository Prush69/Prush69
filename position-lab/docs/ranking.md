# Can a text-only policy put evidence at the edges?

Every candidate pool has one annotated supporting passage. A production system would have to infer which one. This experiment asks how often a policy that sees only a question and passage text places the evidence at the first or last slot. **The outcome is passage placement.** It does not measure generation quality.

## Reproduce the study

From the repository root, using Python and the standard library:

```sh
export PYTHONPATH=src
for n in 10 20 30; do
    python -m position_lab.data --n-docs "$n" --output "data/nq$n.jsonl.gz"
done
python -m unittest discover -s tests -p 'test_ranking.py'
python -m position_lab.ranking --data data --out results/ranking.json
```

The download step checks SHA-256 against the [pinned source](https://github.com/nelson-liu/lost-in-the-middle/tree/29b8a6d042ce29abccee3db1a73171a107d7e6af/qa_data). [Results](../results/ranking.json) record each file digest, estimates as fractions, counts, paired wins and losses, and confidence intervals. [Source code](../src/position_lab/ranking.py) and [tests](../tests/test_ranking.py) are included.

## Protocol and leakage checks

The same 2,655 NaturalQuestions questions appear at each of three sizes. That yields 7,965 candidate sets and 159,300 passage instances. No retriever is trained. This measures reranking conditional on gold inclusion, with hard negatives curated by Liu et al. It says nothing about first-stage recall against all Wikipedia.

In these source files **the gold passage always comes first**. Stable sorting by a score alone would favor it whenever tied. Both policies use an ascending SHA-256 digest of the UTF-8 title, newline and passage body as the secondary sort key, followed by the text itself in the event of a digest collision. Duplicate strings are rejected. Tests exhaust all permutations of a small tied candidate pool. The scoring functions take only the question and raw strings. Answer aliases, original ranks, retrieval scores and gold flags never enter the scores. The evaluation reads the gold flag after ranking.

Both policies case-fold Unicode text, split on non-alphanumeric characters, keep stop words and count each distinct query token once.

1. **Overlap** counts distinct query tokens present in each passage, including its title.
2. **BM25** computes document frequency and average passage length within each question's candidate set. For a query token with document frequency `df`, use `idf = log(1 + (N - df + 0.5)/(df + 0.5))`. A passage of length `L` with token frequency `f` receives `idf × f × (k1 + 1) / (f + k1 × (1 - b + b × L / mean_length))` for that token. Sum over query tokens with `k1 = 1.2`, `b = 0.75`. Local statistics can shift as distractors are added.
3. **Sorted** presents BM25 ranks in descending score order. **Alternating** fills the left edge, then the right edge, working inward. For six candidates, the displayed ranks are 1, 3, 5, 6, 4, 2. Neither layout discards a candidate.

Hit@k is one if the annotated passage ranks in the first k candidates. Edge exposure is one if that passage is first or last in the final presentation. Alternating edge exposure equals Hit@2 by construction. The paired gain over sorted exposure is the fraction ranked second minus the fraction ranked last. It need not be positive.

## Results

**At 20 documents, alternating increased the number of questions with gold evidence at an edge from 472 to 624.** The policy gained 260 and lost 108, a net gain of 152. Even after reordering, 2,031 of 2,655 questions had their evidence in the interior.

| Documents | Overlap Hit@1 | BM25 Hit@1 | Overlap Hit@2 | BM25 Hit@2 | Sorted edge | Alternating edge |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 14.69% | 18.87% | 27.01% | 32.24% | 27.72% | 32.24% |
| 20 | 10.89% | 13.71% | 19.02% | 23.50% | 17.78% | 23.50% |
| 30 | 9.08% | 11.60% | 15.93% | 19.28% | 14.12% | 19.28% |

Paired changes in percentage points with 95% bootstrap intervals, computed before rounding.

| Documents | BM25 − overlap, Hit@1 | BM25 − overlap, Hit@2 | Alternating − sorted, edge |
|---:|---:|---:|---:|
| 10 | +4.18 [2.75, 5.61] | +5.24 [3.62, 6.78] | +4.52 [2.75, 6.29] |
| 20 | +2.82 [1.51, 4.14] | +4.48 [3.05, 5.91] | +5.73 [4.33, 7.12] |
| 30 | +2.52 [1.28, 3.73] | +3.35 [1.92, 4.71] | +5.16 [3.95, 6.37] |

Each bootstrap replicate samples 2,655 questions with replacement. All policies receive the same sampled question indices. For each change, we compute the difference on that sample and then take nearest-rank 2.5th and 97.5th percentiles across 5,000 replicates (seed 2027). These are pointwise intervals reflecting variation across questions. They do not cover distribution shift, inference variability or simultaneous comparisons.

## How to use the result

Presentation can move the same evidence to a more accessible slot without reducing context. A top-two filter would instead **remove** the evidence in 76.50% of the 20-document sets. With alternating order those same passages are still available in the interior. This distinction matters when a system trades prompt length for accuracy.

Whether an edge helps depends on the reader and how it uses the last slot. To test the downstream consequence, run identical sets through the same frozen reader with both layouts, reject truncation and compare paired answer scores. A position-controlled intervention with perfect knowledge of the gold label alone cannot establish that a text-only policy helps.

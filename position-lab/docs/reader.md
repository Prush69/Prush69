# A small extractive reader as a position probe

**Question.** Given the same question, answer-bearing evidence and two distractors, does moving the evidence change which span an extractive model selects? A second, paired comparison asks how two implementable ranking policies perform when neither gets the gold label.

This is an extension of the controlled document-placement idea in [Liu et al.](https://aclanthology.org/2024.tacl-1.9/). The reader has 512 positions and extracts a span. It cannot reproduce the paper's long-context generative QA numbers. A position effect here could reflect its learned absolute positions, training distribution, passage separators, or decoding rules. Position interventions alone cannot isolate the mechanism.

## What changed when the evidence moved?

Of 2,655 source questions, 25 lost all nonempty normalized alias matches under the crop and matching rule, and 184 more had an alias match in a distractor. Those matches can reflect ambiguous strings rather than truly answer-bearing evidence. All 2,446 remaining questions fit the input window. Reusing identical input orders reduced 12,230 condition evaluations to 9,603 forward passes.

| Gold position or policy | Answer hits | Hit rate | Strict exact match |
| --- | ---: | ---: | ---: |
| First | 366 | 14.96% | 9.20% |
| Middle | 131 | 5.36% | 4.05% |
| Last | 114 | 4.66% | 3.68% |
| BM25 sorted | 214 | 8.75% | 5.64% |
| BM25 alternating | 212 | 8.67% | 5.97% |

The **first-position advantage** was 9.61 percentage points over the middle (95% paired interval 8.38 to 10.92). The last position differed from the middle by −0.70 points (−1.51 to +0.08), so the data offer no evidence of a rebound at the end. A single edge-minus-middle score of +4.46 points would have obscured this asymmetry.

Only 345 questions changed correctness across the three controlled positions. Another 66 were hits throughout and 2,035 were misses throughout. The low absolute accuracy limits conclusions about stronger readers. On case 30 the first position yielded “Tracy McConnell” while both subsequent positions yielded “bar”. Case 51 illustrates the reverse pattern, where only the middle yielded the reference year.

Alternating gained 50 hits and lost 52 versus sorted. The paired difference was −0.08 percentage points (−0.90 to +0.70). With strict exact match the difference switched sign to +0.33 points (−0.29 to +0.98). Neither metric establishes a clear policy winner.

## Reproduce the run

From the repository root, use Python 3.12 in a fresh environment. The code pins both artifact hashes, never loads pickle files and downloads weights only on first use. The checkpoint and source documents are not distributed here.

```bash
python -m pip install -e . numpy==2.3.5 scipy==1.17.0 tokenizers==0.21.4 safetensors==0.5.3
python -m position_lab.data --n-docs 10 --output data/nq10.jsonl.gz
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m position_lab.reader
python -m unittest discover -s tests -p test_reader.py -v
```

For a quick check, append `--limit 50 --out results/smoke.json` to the reader command. The limit counts source questions before filtering. The default processes all 2,655 rows, writes paired hits to [reader.csv](../results/reader.csv) and reports aggregate metrics, exclusions and selected examples in [reader.json](../results/reader.json). The CSV case ID is the one-based line number of the upstream compressed JSONL file. A case can appear only once. Each of the five result columns is a binary answer hit.

## Experimental design

1. Read the 10-document benchmark with the annotated gold passage first. Keep that passage and the first two distractors in their existing order. This constructs a **conditional reader test** with one known relevant document in the pool. It says nothing about the chance a retriever would actually include it. The BM25 policy test uses this three-document pool, while the separate retrieval study ranks full pools of 10, 20 or 30.
2. Use the checkpoint's WordPiece vocabulary with explicit lowercasing. Encode the title, newline and body together. Keep the first 145 WordPieces of each passage, without padding, and the entire question. Exclude examples lacking any visible nonempty normalized answer alias in the gold text, then examples with such an alias in a distractor, then any sequence over 512 tokens. A crop can end inside a multi-piece word. Record each exclusion once in first-match order.
3. For gold G and distractors D1 and D2, compare G/D1/D2, D1/G/D2 and D1/D2/G. This fixes distractor order and changes only the gold insertion point. The combined token count is constant within a question. The evidence's exact token offset varies across questions because passage lengths differ.
4. Separately score the same **cropped** passages with BM25. Use relevance ranks 1/2/3 for sorted and 1/3/2 for alternating. Neither ranking step receives answer aliases or passage labels. Score ties use content hashes. Cache only identical input orders within a question so repeated layouts share one forward pass.
5. Choose the highest-scoring contiguous answer span of at most 15 tokens within a single passage. Optimize start logit plus end logit. Exclude question tokens, separator tokens, cross-passage spans and the no-answer option because every retained example has visible evidence. Ties favor the earliest passage, then earliest start, then shortest span. Use original text offsets to reconstruct the answer.

### Worked metric example

For alias “Paris”, a prediction of “Paris, France” counts as a hit but fails strict exact match. “Parisian” fails both. Matching lowercases text, removes ASCII punctuation and English articles and normalizes whitespace. The primary metric requires a complete normalized alias on whitespace boundaries, which is stricter than unconstrained substring matching. The secondary metric requires the entire normalized prediction to equal an alias. Long answers and aliases longer than the span cap are harder to recover.

The score for edge advantage on one question is `(first + last) / 2 - middle`. A positive mean can come entirely from a strong first position. **Check first versus middle and last versus middle independently before describing a U-shaped curve.** The policy contrast is `alternating - sorted`.

For uncertainty, resample entire question rows with replacement 5,000 times (NumPy default generator, seed 2027). Report the 2.5th and 97.5th percentiles via the empirical inverse CDF. Each draw preserves the dependence between conditions. The intervals describe sampling variation among eligible questions under these fixed model and preprocessing choices. They do not quantify training variability or generalization to other architectures. Contrast intervals are exploratory and unadjusted for multiple comparisons. For the edge contrast, gains and losses count positive and negative rows, which may carry half-point weights.

## How the reader works

[The checkpoint](https://huggingface.co/mrm8488/bert-tiny-finetuned-squadv2/tree/89ff7e027bc8f66536628ebe6b51c43bbc56f8a2) was fine-tuned on SQuAD 2.0. We implemented its forward pass in NumPy and SciPy, using pretrained weights as supplied. There is no additional training. The model card describes an uncased BERT, while the saved tokenizer setting disables lowercasing. We chose explicit lowercasing for the uncased vocabulary. This choice is part of the protocol.

- Pack `[CLS] question [SEP] passage A [SEP] passage B [SEP] passage C [SEP]`. The question and its delimiters use segment 0. All passages and their delimiters use segment 1. No padding means every token may attend to every token.
- Add word, learned absolute position and segment embeddings. Apply layer normalization with epsilon 1e-12. At sequence length L the hidden state has shape L × 128.
- In each of two encoder layers, split projected queries, keys and values into two heads of width 64. Compute `softmax(QKᵀ / 8)V` per head. Concatenate, project, add the residual and normalize. Apply the 128 → 512 → 128 feed-forward network with exact GELU, then a second residual and normalization.
- A 128 → 2 linear head emits start and end logits for each token. Selecting a span maximizes the sum of logits because the two softmax normalizers are constant across candidate spans for that input. A banded search checks up to 15 end positions per possible start. The encoder's attention remains quadratic in L.

## Cross-check against Hugging Face

```bash
python -m pip install torch==2.6.0 transformers==4.51.3
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m position_lab.check_reader
```

The reference runs in evaluation mode using eager attention, the same weights and synthetic unpadded token IDs. It checks every start and end logit, with absolute tolerance 0.0001 and zero relative tolerance. The checkpoint's unused pooler is excluded. Observed on CPU with PyTorch 2.6.0 and Transformers 4.51.3:

| Input tokens | Maximum absolute logit error |
| ---: | ---: |
| 16 | 0.00000179 |
| 128 | 0.00000441 |
| 451 | 0.00000405 |
| 512 | 0.00000751 |

All 2,214 logits passed. This tests numerical agreement of the neural network forward pass. Tokenization, cropping, ordering and answer scoring are separate decisions covered by protocol review and unit tests.

## Audit without running a model

With NumPy installed, run `python -m position_lab.reader_stats results/reader.json` to recalculate all primary scores and paired intervals from the binary rows. The command checks the exclusion accounting and counts questions that flip between a hit and a miss as evidence moves. A flip refers to correctness, not every possible text change. The compact CSV does not store the model's full text or secondary exact-match rows. To check those secondary aggregates, rerun the reader into a fresh output path and compare the two JSON reports.

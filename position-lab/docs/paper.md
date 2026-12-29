# How to interpret a position experiment

A search system has already found the correct passage. Can the reader still use it when nineteen other passages compete for its attention? Move the passage while preserving the question, the evidence and the distractors. A change in the answer now tells us something about **ordering sensitivity conditional on evidence being present**.

## Reference experiment

The reference is Liu et al., [*Lost in the Middle: How Language Models Use Long Contexts*](https://aclanthology.org/2024.tacl-1.9.pdf), TACL 12 (2024), pp. 157–173, [DOI](https://doi.org/10.1162/tacl_a_00638). The [authors’ repository](https://github.com/nelson-liu/lost-in-the-middle) includes separate [QA](https://github.com/nelson-liu/lost-in-the-middle/tree/main/qa_data) and [key–value](https://github.com/nelson-liu/lost-in-the-middle/tree/main/kv_retrieval_data) data. This page describes their reference settings. Check the local run configuration before comparing numbers.

| Design choice | Multi-document QA (§2) | Key–value retrieval (§3) |
|---|---|---|
| Task | Answer a question from a passage set | Return the value associated with a requested JSON key |
| Cases | 2,655 NaturalQuestions-Open queries with paragraph long answers | 500 examples per size, with random unique UUIDs for keys and values |
| Length intervention | 10, 20 or 30 total Wikipedia passages | 75, 140 or 300 pairs |
| Position intervention | Insert the annotated passage among ranked distractors | Move the requested record in serialized order |
| Correctness | An accepted answer occurs in the generated response | The target value occurs in the generated response |

The paper uses greedy generation from existing models, including MPT-30B-Instruct and LongChat-13B (16K). The experimental contribution is the controlled input and evaluation procedure. No new network needs to be trained to perform the original test.

For QA the authors exclude passages containing accepted answers from the distractors retrieved with Contriever fine-tuned on MS MARCO. Ambiguous questions can still admit other plausible answers. The paper's Table 1 gives GPT-3.5-Turbo **56.1% with no passages** and **88.3% with the answer passage alone**. These are separate baselines. The first probes parametric recall. The second removes competition between passages.

## Secondary analysis of upstream examples

**All accuracy values below come from the authors’ [EXPERIMENTS.md](https://github.com/nelson-liu/lost-in-the-middle/blob/main/EXPERIMENTS.md).** These are approximate expected outputs of their example commands, separate from both local runs and the paper's figures. The final two columns are calculated here using the unrounded upstream values. The Llama row comes from the code repository.

| Task and model | First % | Second sample % | Middle % | Fourth sample % | Last % | Edge gap (pp) | Range (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| QA · MPT-30B-Instruct | 53.67 | 51.75 | 52.17 | 52.66 | 56.23 | 2.79 | 4.48 |
| QA · LongChat-13B-16K | 68.59 | 57.40 | 55.33 | 52.50 | 55.03 | 6.48 | 16.08 |
| QA · Llama-2-70B-chat | 56.77 | 53.32 | 54.08 | 59.66 | 69.49 | 9.05 | 16.17 |
| KV · MPT-30B-Instruct | 100.0 | 93.6 | 88.6 | 80.4 | 96.2 | 9.5 | 19.6 |
| KV · LongChat-13B-16K | 37.0 | 38.2 | 35.4 | 65.6 | 88.6 | 27.4 | 53.2 |

The five columns follow zero-based indices **0, 4, 9, 14, 19** for 20 documents and **0, 34, 69, 104, 139** for 140 pairs. The scorer is labeled `best_subspan_em` upstream. A correct phrase inside a longer response can pass even if the response also contradicts itself. Score only newly generated text, since including the prompt can expose the answer to the scorer.

- **Edge gap** = (first + last) / 2 − middle. For MPT on UUIDs, (100 + 96.2) / 2 − 88.6 = **9.5 percentage points**.
- **Range** = highest − lowest observed accuracy. For that same row the largest drop is **19.6 points**, at index 104 relative to index 0. Looking only at the center misses it.
- **Direction matters.** On QA, LongChat favors first over last by 13.56 points. Llama favors last over first by 12.71 points. Nearly equal ranges suggest similar sensitivity yet imply opposite ordering choices. A positive edge gap alone cannot establish a U-shaped curve.
- **Uncertainty needs raw observations.** These aggregate scores do not tell us which specific examples flipped. Avoid paired confidence intervals or significance claims based on these rows alone.

## What an interviewer may probe

**How would you distinguish a missing document from a reader failure?** Log whether the retrieved set contains supporting evidence, whether it survives tokenization and truncation, and whether the answer is correct given that evidence. A high answer score can also reflect memorization. Compare against the no-passage baseline and check supporting citations.

**Why repeat a query before the context?** In a causal decoder, a passage token can attend to an earlier query. With only a trailing query, the passage's representation cannot condition on it. Liu et al. §4.2 report that GPT-3.5-Turbo (16K) went from 45.6% at its worst position to perfect performance across positions on 300 pairs when the query appeared on both sides. The same intervention had little effect on the QA trend. Copying an identifier and resolving natural-language ambiguity are distinct demands. A matched-length control would help isolate the effect of the extra tokens.

**How would you test a production ordering policy?** Use labels only for scoring. Freeze retrieval, split questions before development, and compare original rank with an ordering that alternates high-ranked passages between the two ends. Hold the token budget and prompt template fixed. Estimate paired changes on held-out questions, track the worst slice and check end-to-end latency. Moving known gold to the front is an oracle diagnostic that a deployed service cannot directly implement.

**What makes the comparison credible?** Pair variants by base question or record set. Retain the distractors' relative order. Check the target actually survives serialization. Record the tokenizer, model revision, decoding limit, prompt length and output. Resample whole questions for uncertainty, keeping all their variants together. Document failures and timeouts by condition. Repeating deterministic decoding with the same inputs adds no independent examples.

**What can a smaller study establish?** A different checkpoint, a trained toy network, shorter keys, a restricted candidate set or an alternative scorer changes the task or the reader. Report those changes explicitly. An exact dictionary lookup is a useful invariant test. It cannot establish how a language model behaves. A flat curve at zero can signal a model that never learned the task. Always interpret the curve alongside absolute accuracy.

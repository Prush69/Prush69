# Run a generative position sweep

## What ran here

One end-to-end trace of the first NQ10 question, with nine conditions. The source question asks who received the first Nobel Prize in Physics. The ten documents are unabridged. Standard and repeated-query variants use the authors’ document layout with the model's chat template. We also run a gold-only upper-reference condition, a simple closed-book prompt and two passages chosen by BM25. These three controls use slot 0 in the log because they have no controlled gold insertion. The last control drops the other eight passages. It is distinct from alternating the complete ranked list.

The recorded trace is a **one-question slice** of a longer launch stopped for CPU cost. The saved manifest specifies the slice so rerunning the command rebuilds exactly those inputs. It checks the integration and cannot estimate model accuracy. The independent BERT study supplies the paired reader results.

## CPU replay

Use Python 3.12 on Linux. Install the project from its root. The wheel index below is maintained by the llama-cpp-python project. Source builds may require CMake and a compiler. The quantized model is about 470 MiB.

~~~bash
python -m pip install -e .
python -m pip install --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu llama-cpp-python==0.3.38
python -m position_lab.data --n-docs 10 --output data/nq10.jsonl.gz
mkdir -p weights
curl -fL 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf' -o weights/qwen.gguf
echo '74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db  weights/qwen.gguf' | sha256sum -c -
OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 python -m position_lab.run \
  --model weights/qwen.gguf --threads 1 --tokens 32 --context 4096 \
  --nq data/nq10.jsonl.gz --limit 1 --positions 1 5 10 \
  --variants standard repeat gold closed top2 --output runs/replay.jsonl
python -m position_lab.report runs/replay.jsonl --verify --nq data/nq10.jsonl.gz
~~~

The recorded machine exposed AMD EPYC 9V74 CPUs. We used a single llama.cpp CPU thread, greedy decoding, seed 0 and no GPU layers. Timing is wall clock and includes tokenization and possible prefix reuse. Hardware, prompt order, CPU scheduling and builds can change elapsed time and numerical tie breaks. The 32-token cap is shorter than the authors' example commands. A length stop can truncate an otherwise valid answer.

To check the published trace without downloading model weights, run the last command with `results/qwen.jsonl` instead of `runs/replay.jsonl`. Verification checks the compressed source hash, every reconstructed prompt digest and every hit. The digest is of the user prompt before backend-specific chat wrapping. It does not attest to a model's identity. The GGUF digest in the manifest identifies the weight file.

## Larger experiments to run separately

The following are examples, not reported scores. Use a checkpoint and adequate device memory before launching. A full 20-document run with two conditions needs 26,550 generations. Set a context budget that includes the answer and test the longest prompts. A context overflow aborts the run. Use distinct filenames for changes to model, revision, context, generation budget or sampling.

~~~bash
python -m pip install -e '.[hf]'
python -m position_lab.data --n-docs 20 --output data/nq20.jsonl.gz
python -m position_lab.run --backend hf --model Qwen/Qwen2.5-0.5B-Instruct \
  --nq data/nq20.jsonl.gz --limit 2655 --positions 1 5 10 15 20 \
  --variants standard repeat --tokens 100 --context 8192 --output runs/full.jsonl
python -m position_lab.report runs/full.jsonl --verify --nq data/nq20.jsonl.gz
~~~

For a running local vLLM server on port 8000 select `--backend vllm --model NAME` with the name exposed by that server. Use `--raw` for models without a chat template. The HF and vLLM adapters have mock contract tests. Live inference here used GGUF. Pin local model snapshots and server settings outside the CLI for HF/vLLM since a model name alone can change.

For a new UUID experiment omit `--nq`. For example, use `--docs 75 --positions 1 19 38 57 75 --variants standard repeat --limit 500 --seed 42 --tokens 100 --context 16384` with an appropriate model. This generates matched UUID-format records. The specific records differ from the original paper's files.

## Recovery and analysis

One writer per output. Reissue an unchanged command to skip complete case/variant/position keys. A malformed trailing line stops the run. Preserve the old file before repairing an interrupted write. The report rejects incomplete panels and duplicates. The default comparison is the mean of first and last minus the central sampled slot for odd grids. Query repetition is compared within question, averaging over positions. At least 20 questions are required for the report to display bootstrap intervals. This is a reporting guard, not a guarantee of adequate power.

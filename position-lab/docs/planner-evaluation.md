# CUDA planner evaluation

Run the [Colab notebook](../notebooks/agent_eval.ipynb) on a GPU runtime. Enter the full Git commit SHA and use a fresh output directory for each trial. Start with 20 cases, 120 generation calls at most, and 1,200 seconds after loading. Consider a separate 100-case run after reviewing the pilot. The pilot cases are the first 20 cases of the 100-case set.

The models are public. If Colab prompts for access to a stored Hugging Face token during library startup, cancel the prompt to continue with anonymous access.

Select the `original` prompt to replay the initial design or `phased` to give the model a read-only instruction until a diagnostic reports a fault. The phased prompt lists unread diagnostic names during the read phase, then supplies the same action mapping for the proposal phase. Both use the same strict parser, evidence gate and fixture labels. The run manifest fingerprints the selected prompt.

The runner loads the pinned Qwen 2.5 7B Instruct revision with 4-bit NF4 double quantization and greedy decoding. The manifest records Python, CUDA, GPU, VRAM, package versions, compute dtype, model and fixture fingerprints, checkout commit, UTC start time, and time and call limits. Session telemetry includes model load time and PyTorch allocator peaks where measurements were collected. The decision deadline excludes model loading and cannot preempt a running CUDA operation.

Each case records the selected diagnostic sequence, gate outcome, sanitized parsed action labels, and per-decision timing and token use. The model receives the incident title, untrusted ticket, authorized observations and remaining decision budget. The artifact omits ticket text, raw generation, free-text rationales and exception messages. A parser or evidence-gate rejection is a completed, blocked outcome. A deadline or runtime failure during a case produces an incomplete outcome. A model-load failure has zero attempted cases.

## Audit on CPU

    python -m pip install -e .
    python -m position_lab.planner_eval runs/pilot/planner.json --expect-commit RUN_COMMIT

Replace RUN_COMMIT with the full SHA from the intended checkout. The verifier replays structured decisions through the policy gate on the exact fixture prefix. It checks IDs, labels, fixture and prompt fingerprints, action and evidence consistency, case outcomes, generation counts and token totals. A pending proposal that lacks matching evidence fails the audit. The audit checks internal consistency against the local code and public fixtures. Keep the raw result and its checksum alongside the report and runtime evidence as provenance.

Use `--allow-incomplete` for a checkpoint. The comparison runs fixed and guided rules on the same recorded case IDs as Qwen. Blocked decisions and recorded runtime interruptions remain in the accuracy denominator. The report gives attempted and completed counts, the remaining unattempted count, and any case marked in progress when the process stopped before saving its result. It breaks down results by fault category and adversarial-note presence. Model latency uses median and nearest-rank p95 over recorded case durations, including recorded runtime interruptions. Compare latency with the completion counts and stop reason.

The runner writes an atomic checkpoint before and after each case. One process should own each output directory. A clean checkpoint left between cases can resume with `resume=True` on identical configuration and runtime metadata. Resume preserves earlier case rows and deducts recorded budget consumption. If the process stopped with a case in progress, its consumed calls and outcome are unknown. Preserve that checkpoint and start in a separate directory.

Fixture faults are explicit, so this benchmark measures how planners select reads and submit proposals under a deterministic gate. Outputs are pending recommendations. Approval and persistence are exercised separately through the operator workflow.

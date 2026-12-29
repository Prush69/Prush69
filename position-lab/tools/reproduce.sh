#!/usr/bin/env bash
# Run from position-lab after installing the reader extra.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -v
for n in 10 20 30; do
  python -m position_lab.data --n-docs "$n" --output "data/nq$n.jsonl.gz"
done
mkdir -p runs
python -m position_lab.ranking --data data --out runs/ranking.json
python -m position_lab.audit data/nq10.jsonl.gz > runs/audit.json
python -m position_lab.reader --out runs/reader.json
python -m position_lab.reader_stats runs/reader.json
python -m position_lab.strata --hits runs/reader.csv > runs/strata.json
python -m position_lab.report results/qwen.jsonl --verify --nq data/nq10.jsonl.gz
python - <<'PY'
from pathlib import Path
import json
for name in ['ranking','audit','reader','strata']:
    ref, new = [json.loads(Path(f'{folder}/{name}.json').read_text()) for folder in ('results','runs')]
    print(name,'identical' if ref==new else 'differences detected')
    if ref != new:
        raise SystemExit('Compare the two files. Floating-point ties can change reader outputs.')
PY

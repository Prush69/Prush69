"""Paired percentile intervals for the reader. Resample whole questions."""

import numpy as np


def summarize(rows, draws=5000, seed=2027):
    x = np.asarray(rows, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 5 or not np.isin(x, [0, 1]).all():
        raise ValueError("Expected five binary decisions per question")
    first, middle, last, sorted_hits, alt = x.T
    edge = (first + last) / 2
    values = np.column_stack((x, edge - middle, alt - sorted_hits,
                              first - middle, last - middle))
    labels = ["first", "middle", "last", "sorted", "alternating",
              "edge_minus_middle", "alternating_minus_sorted",
              "first_minus_middle", "last_minus_middle"]
    rng = np.random.default_rng(seed)
    sums = np.empty((draws, len(labels)))
    n = len(rows)
    for start in range(0, draws, 64):
        sample = rng.integers(n, size=(min(draws - start, 64), n))
        sums[start:start + 64] = values[sample].sum(axis=1)
    bounds = np.quantile(sums / n, [0.025, 0.975], axis=0, method="inverted_cdf")
    result = {}
    for i, label in enumerate(labels):
        col = values[:, i]
        result[label] = dict(count_or_net=float(col.sum()), estimate=round(float(col.mean()), 8),
                             ci95=bounds[:, i].round(8).tolist())
        if i >= 5:
            result[label].update(gained=int((col > 0).sum()), lost=int((col < 0).sum()))
    return result


def verify(path):
    """Recompute all primary estimates and paired intervals without model weights."""
    import csv
    import json

    result = json.loads(path.read_text(encoding="utf-8"))
    with path.with_suffix(".csv").open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        if next(reader) != ["case", "first", "middle", "last", "sorted", "alternating"]:
            raise ValueError("Unexpected CSV header")
        records = [[int(item) for item in row] for row in reader]
    counts = result["counts"]
    ids = [r[0] for r in records]
    if len(ids) != counts["retained"] or ids != sorted(set(ids)):
        raise ValueError("Missing or duplicate reader observations")
    if any(i < 1 or i > counts["source"] for i in ids):
        raise ValueError("Invalid source index")
    excluded = sum(counts.get(name, 0) for name in
                   ("no_retained_gold_alias", "distractor_alias", "overlength"))
    if len(ids) + excluded != counts["source"]:
        raise ValueError("Inconsistent exclusion counts")
    rows = [r[1:] for r in records]
    if summarize(rows) != result["metrics"]:
        raise ValueError("Results do not match the paired CSV")
    return {
        "verified_questions": len(ids),
        "position_flips": sum(len(set(r[:3])) > 1 for r in rows),
        "always_hit": sum(all(r[:3]) for r in rows),
        "always_miss": sum(not any(r[:3]) for r in rows),
    }


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, nargs="?", default=Path("results/reader.json"))
    print(verify(parser.parse_args().result))

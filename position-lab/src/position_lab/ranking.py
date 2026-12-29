"""Lexical reranking and position diagnostics on fixed NaturalQuestions candidate sets."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import re
from typing import Sequence

K1, B = 1.2, 0.75
LENGTHS = (10, 20, 30)
TOKEN = re.compile(r"[^\W_]+")
METRICS = ("overlap_top1", "overlap_top2", "bm25_top1", "bm25_top2",
           "bm25_sorted_edge", "bm25_alternating_edge")
CONTRASTS = {
    "bm25_minus_overlap_top1": ("bm25_top1", "overlap_top1"),
    "bm25_minus_overlap_top2": ("bm25_top2", "overlap_top2"),
    "alternating_minus_sorted_edge": ("bm25_alternating_edge", "bm25_sorted_edge"),
}


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.casefold())


def _orders(question: str, documents: Sequence[str]) -> tuple[list[int], list[int]]:
    """Return BM25 and distinct-token overlap orders on the same candidate pool."""
    if len(set(documents)) != len(documents):
        raise ValueError("Identical strings cannot be distinguished without external IDs")
    if not documents:
        return [], []
    # Deterministic summation order and explicit, text-only handling of score ties.
    terms = sorted(set(tokens(question)))
    counts = [Counter(tokens(doc)) for doc in documents]
    lengths = [sum(freqs.values()) for freqs in counts]
    n = len(documents)
    avg = sum(lengths) / n or 1.0
    df = {term: sum(term in freqs for freqs in counts) for term in terms}
    idf = {t: math.log1p((n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
    bm25, overlap = [], []
    for freqs, length in zip(counts, lengths):
        norm = K1 * (1.0 - B + B * length / avg)
        matches = [t for t in terms if t in freqs]
        bm25.append(sum(idf[t] * freqs[t] * (K1 + 1.0) / (freqs[t] + norm)
                        for t in matches))
        overlap.append(len(matches))
    keys = [hashlib.sha256(doc.encode("utf-8")).digest() for doc in documents]

    def order(scores):
        return sorted(range(n), key=lambda i: (-scores[i], keys[i], documents[i]))

    return order(bm25), order(overlap)


def rank(question: str, documents: Sequence[str]) -> list[int]:
    """Return zero-based indices, best first. Supply title + newline + body strings."""
    return _orders(question, documents)[0]


def alternating(order: Sequence[int]) -> list[int]:
    """Place successive ranks at left, right, next left, next right, ..."""
    return list(order[::2]) + list(order[1::2])[::-1]


def evaluate(row: dict, n: int) -> tuple[int, ...]:
    contexts = row["ctxs"]
    if len(contexts) != n or n < 2:
        raise ValueError("Wrong candidate count")
    documents = [doc["title"] + "\n" + doc["text"] for doc in contexts]
    bm, overlap = _orders(row["question"], documents)
    alt = alternating(bm)
    # Read labels only after finalizing both rankings and the prompt layout.
    correct = [i for i, doc in enumerate(contexts) if doc.get("isgold") is True]
    if len(correct) != 1:
        raise ValueError("Expected one gold document")
    gold = correct[0]
    return tuple(map(int, (gold == overlap[0], gold in overlap[:2], gold == bm[0],
                           gold in bm[:2], gold in (bm[0], bm[-1]),
                           gold in (alt[0], alt[-1]))))


def summarize(rows: list[tuple[int, ...]], draws: int, seed: int) -> dict:
    """Paired percentile bootstrap. Group equivalent row patterns for speed."""
    n = len(rows)
    if not n or draws < 2:
        raise ValueError("Expected observations and at least two bootstrap draws")
    ids = {}
    pattern_ids = [ids.setdefault(row, len(ids)) for row in rows]
    patterns = list(ids)
    rng = random.Random(seed)

    def counts(histogram):
        totals = {m: sum(weight * patterns[i][j] for i, weight in histogram.items())
                  for j, m in enumerate(METRICS)}
        totals.update({name: totals[a] - totals[b] for name, (a, b) in CONTRASTS.items()})
        return totals

    observed = counts(Counter(pattern_ids))
    samples = {m: [] for m in observed}
    for _ in range(draws):
        # One question sample per replicate shared across all methods and contrasts.
        values = counts(Counter(rng.choices(pattern_ids, k=n)))
        for name, value in values.items():
            samples[name].append(value)

    result = {}
    for name, count in observed.items():
        dist = sorted(samples[name])
        bounds = [dist[math.ceil(p * draws) - 1] for p in (0.025, 0.975)]
        result[name] = {"count_or_net": count, "estimate": round(count / n, 8),
                        "ci95": [round(x / n, 8) for x in bounds]}
        if name in CONTRASTS:
            a, b = (METRICS.index(m) for m in CONTRASTS[name])
            result[name]["gained"] = sum(row[a] > row[b] for row in rows)
            result[name]["lost"] = sum(row[a] < row[b] for row in rows)
    return result


def study(data: Path, draws: int = 5000, seed: int = 2027) -> dict:
    output = {"bootstrap": {"draws": draws, "seed": seed, "unit": "question",
                            "interval": "95% percentile, nearest rank"},
              "bm25": {"k1": K1, "b": B}, "by_size": {}}
    expected = None
    for n in LENGTHS:
        source = data / f"nq{n}.jsonl.gz"
        observations = {}
        with gzip.open(source, "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                question = row["question"]
                if question in observations:
                    raise ValueError("Duplicate question")
                observations[question] = evaluate(row, n)
        if len(observations) != 2655:
            raise ValueError("Expected all 2,655 questions")
        if expected is None:
            expected = sorted(observations)
        elif expected != sorted(observations):
            raise ValueError("Question sets differ across sizes")
        output["by_size"][str(n)] = {
            "questions": len(observations),
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "metrics": summarize([observations[q] for q in expected], draws, seed),
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results/ranking.json"))
    args = parser.parse_args()
    result = study(args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

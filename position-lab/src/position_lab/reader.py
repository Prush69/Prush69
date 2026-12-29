"""Three-passage extractive QA extension. See docs/reader.md for scope."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import time
from urllib.request import urlopen

import numpy as np
from safetensors.numpy import load_file
from scipy.special import ndtr, softmax
from tokenizers import BertWordPieceTokenizer

from .data import natural_questions, normalize_answer, DIGESTS
from .ranking import alternating, rank

REPO = "mrm8488/bert-tiny-finetuned-squadv2"
REV = "89ff7e027bc8f66536628ebe6b51c43bbc56f8a2"
HASH = {
    "model.safetensors": "85de102568316fe22c76f686893a1cca0df6fee00f432fd0f5600b649bce8649",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}
NAMES = ["first", "middle", "last", "sorted", "alternating"]
CROP = 145
SPAN = 15


def artifacts(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in HASH.items():
        path = folder / name
        if path.exists():
            raw = path.read_bytes()
        else:
            with urlopen(f"https://huggingface.co/{REPO}/resolve/{REV}/{name}", timeout=90) as r:
                raw = r.read()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Unexpected checksum for {name}")
        if not path.exists():
            path.write_bytes(raw)


def forward(weights, ids, segments):
    """Unpadded, bidirectional BERT-Tiny in evaluation mode. Output [length, 2]."""
    def dense(x, name):
        return x @ weights[name + ".weight"].T + weights[name + ".bias"]

    def norm(x, name):
        centered = x - x.mean(-1, keepdims=True)
        std = np.sqrt((centered * centered).mean(-1, keepdims=True) + 1e-12)
        return centered / std * weights[name + ".weight"] + weights[name + ".bias"]

    n = len(ids)
    if n != len(segments) or n > 512:
        raise ValueError("Invalid input length")
    prefix = "bert.embeddings."
    x = (weights[prefix + "word_embeddings.weight"][ids]
         + weights[prefix + "token_type_embeddings.weight"][segments]
         + weights[prefix + "position_embeddings.weight"][:n])
    x = norm(x, prefix + "LayerNorm")
    for layer in range(2):
        p = f"bert.encoder.layer.{layer}."
        q, k, v = (dense(x, p + "attention.self." + name).reshape(n, 2, 64).transpose(1, 0, 2)
                   for name in ("query", "key", "value"))
        attention = softmax((q @ k.transpose(0, 2, 1)) / 8, axis=-1)
        mixed = (attention @ v).transpose(1, 0, 2).reshape(n, 128)
        x = norm(x + dense(mixed, p + "attention.output.dense"),
                 p + "attention.output.LayerNorm")
        h = dense(x, p + "intermediate.dense")
        x = norm(x + dense(h * ndtr(h), p + "output.dense"), p + "output.LayerNorm")
    return dense(x, "qa_outputs")


def pack(question, docs, order):
    ids = [101, *question, 102]
    segments = [0] * len(ids)
    bounds = []
    for i in order:
        token_ids = docs[i][1].ids[:CROP]
        bounds.append((len(ids), len(ids) + len(token_ids), i))
        ids.extend(token_ids + [102])
    segments.extend([1] * (len(ids) - len(segments)))
    return ids, segments, bounds


def decode(logits, bounds, docs):
    """Choose the best legal span inside one document. Always answer."""
    best = -np.inf
    offsets = np.arange(SPAN)
    for lo, hi, i in bounds:
        ends = np.arange(lo, hi)[:, None] + offsets
        scores = logits[lo:hi, 0, None] + logits[np.minimum(ends, hi - 1), 1]
        scores[ends >= hi] = -np.inf
        start, delta = np.unravel_index(scores.argmax(), scores.shape)
        if scores[start, delta] > best:
            best = scores[start, delta]
            text, encoded = docs[i]
            spans = encoded.offsets
            prediction = text[spans[start][0]:spans[start + delta][1]]
    return " ".join(prediction.split())


def contains(text, aliases):
    normalized = " " + normalize_answer(text) + " "
    return any(" " + a + " " in normalized for a in aliases)


def trials(ex, tokenizer, weights, counts):
    q = tokenizer.encode(ex.question, add_special_tokens=False).ids
    docs = []
    for original in ex.documents[:3]:
        enc = tokenizer.encode(original, add_special_tokens=False)
        docs.append((original[:enc.offsets[:CROP][-1][1]], enc))
    aliases = set(map(normalize_answer, ex.answers)) - {""}
    if not contains(docs[0][0], aliases):
        counts["no_retained_gold_alias"] += 1
        return
    if any(contains(d[0], aliases) for d in docs[1:]):
        counts["distractor_alias"] += 1
        return
    if len(pack(q, docs, (0, 1, 2))[0]) > 512:
        counts["overlength"] += 1
        return
    bm = rank(ex.question, [d[0] for d in docs])
    orders = [(0, 1, 2), (1, 0, 2), (1, 2, 0), tuple(bm), tuple(alternating(bm))]
    cache = {}
    for order in dict.fromkeys(orders):
        ids, segs, bounds = pack(q, docs, order)
        pred = decode(forward(weights, ids, segs), bounds, docs)
        counts["forward_passes"] += 1
        cache[order] = pred
    predictions = [cache[o] for o in orders]
    hits = [int(contains(pred, aliases)) for pred in predictions]
    exact = [int(normalize_answer(pred) in aliases) for pred in predictions]
    return hits, exact, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nq", type=Path, default=Path("data/nq10.jsonl.gz"))
    parser.add_argument("--cache", type=Path, default=Path("data/bert"))
    parser.add_argument("--out", type=Path, default=Path("results/reader.json"))
    parser.add_argument("--limit", type=int, default=2655)
    args = parser.parse_args()
    if hashlib.sha256(args.nq.read_bytes()).hexdigest() != DIGESTS[10]:
        raise ValueError("Expected the pinned 10-document set")
    artifacts(args.cache)
    weights = load_file(str(args.cache / "model.safetensors"))
    tokenizer = BertWordPieceTokenizer(str(args.cache / "vocab.txt"), lowercase=True)
    counts = Counter()
    examples, hits, exact = {}, [], []
    args.out.parent.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    with args.out.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["case", *NAMES])
        for ex in natural_questions(args.nq, (1,), args.limit):
            counts["source"] += 1
            result = trials(ex, tokenizer, weights, counts)
            if result is None:
                continue
            h, em, preds = result
            counts["retained"] += 1
            hits.append(h)
            exact.append(em)
            writer.writerow([int(ex.case_id.split("-")[1]), *h])
            if h[0] != h[1] or h[3] != h[4]:
                key = "".join(map(str, h))
                if key not in examples and len(examples) < 5:
                    examples[key] = dict(case=ex.case_id, question=ex.question, answers=ex.answers,
                                         predictions=dict(zip(NAMES, preds)))
            if len(hits) in (1, 10, 50) or len(hits) % 100 == 0:
                f.flush()
                print(len(hits), round(time.perf_counter() - start, 2), flush=True)
    from .reader_stats import summarize
    output = dict(repo=REPO, revision=REV, counts=dict(counts), limit=args.limit,
                  metrics=summarize(hits), exact_match=summarize(exact), examples=examples)
    args.out.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()

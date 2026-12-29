"""Matched examples for Lost in the Middle. All public positions are 1-based.

Prompts follow Liu et al. (2023), see THIRD_PARTY_NOTICES.txt. Only the
question and document strings are visible to the model. Annotations and
the gold position remain private to evaluation.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import string
import tempfile
import urllib.request
import uuid
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Iterable, Iterator

REVISION = "29b8a6d042ce29abccee3db1a73171a107d7e6af"
DIGESTS = {
    10: "192a05b27af2b09eec33ca0c94bb5cf82bcaf70d78b3bdff1258df34bf37aab9",
    20: "69a8dd87a45f07fb3ed9b804917a89db975cd6e488682fc838edca029cc3881f",
    30: "0500933e0957ee264a8bf57ca4cd58042124f222c814302dbe2e3af788ff4e95",
}


@dataclass(frozen=True)
class Example:
    case_id: str
    question: str
    answers: tuple[str, ...]
    documents: tuple[str, ...]
    position: int
    task: str


def _positions(values: Iterable[int], n: int) -> tuple[int, ...]:
    positions = tuple(values)
    if not positions or any(type(i) is not int or not 1 <= i <= n for i in positions):
        raise ValueError(f"Positions must be integers from 1 to {n}")
    if len(set(positions)) != len(positions):
        raise ValueError("Duplicate positions would double-count an observation")
    return positions


def _insert(others: tuple[str, ...], gold: str, position: int) -> tuple[str, ...]:
    i = position - 1
    return others[:i] + (gold,) + others[i:]


def synthetic(n_cases: int = 100, n_docs: int = 20,
              positions: Iterable[int] = (1, 5, 10, 15, 20), seed: int = 42) -> Iterator[Example]:
    """Generate paired UUID4 lookups. Keys and values are synthetic test data."""
    if n_cases < 1 or n_docs < 2:
        raise ValueError("Need at least one case and two records")
    slots = _positions(positions, n_docs)
    for index in range(n_cases):
        rng = random.Random(f"{seed}:{index}")
        ids: list[str] = []
        seen: set[str] = set()
        while len(ids) < 2 * n_docs:
            token = str(uuid.UUID(int=rng.getrandbits(128), version=4))
            if token not in seen:
                seen.add(token)
                ids.append(token)
        records = tuple(f"{k}: {v}" for k, v in zip(ids[::2], ids[1::2]))
        for p in slots:
            yield Example(f"kv-{seed}-{index}", ids[0], (ids[1],),
                          _insert(records[1:], records[0], p), p, "kv")


def natural_questions(path: str | Path, positions: Iterable[int] = (1, 5, 10, 15, 20),
                      limit: int | None = None) -> Iterator[Example]:
    """Read one official JSONL file. Move the sole gold passage, preserving distractor order.

    limit refers to source rows before expansion. IDs use 1-based source lines.
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    slots = tuple(positions)
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_no, line in enumerate(islice(stream, limit), 1):
            row = json.loads(line)
            contexts = row["ctxs"]
            gold = [i for i, c in enumerate(contexts) if c.get("isgold") is True]
            if len(gold) != 1 or any(c.get("hasanswer") and not c.get("isgold") for c in contexts):
                raise ValueError(f"Line {line_no}: expected one gold passage and no answer-bearing distractors")
            if not row["question"] or not row["answers"] or not all(row["answers"]):
                raise ValueError(f"Line {line_no}: missing question or answers")
            docs = [f"{c['title']}\n{c['text']}" for c in contexts]
            target = docs.pop(gold[0])
            for p in _positions(slots, len(contexts)):
                yield Example(f"nq-{line_no}", row["question"], tuple(row["answers"]),
                              _insert(tuple(docs), target, p), p, "nq")


def format_prompt(example: Example, query_aware: bool = False) -> str:
    """Use the upstream prompt layout. Repeat the query before context if requested."""
    if example.task == "nq":
        intro = ("Write a high-quality answer for the given question using only the "
                 "provided search results (some of which might be irrelevant).")
        query = f"Question: {example.question}"
        passages = []
        for i, doc in enumerate(example.documents, 1):
            title, _, text = doc.partition("\n")
            passages.append(f"Document [{i}](Title: {title}) {text}")
        body = "\n".join(passages)
        suffix = "Answer:"
    elif example.task == "kv":
        intro = "Extract the value corresponding to the specified key in the JSON object below."
        query = f'Key: "{example.question}"'
        records = [doc.split(": ", 1) for doc in example.documents]
        entries = [f'"{k}": "{v}"' for k, v in records]
        body = "JSON data:\n{" + ",\n ".join(entries) + "}"
        suffix = "Corresponding value:"
    else:
        raise ValueError(f"Unknown task {example.task!r}")
    sections = [intro, *([query] if query_aware else []), body, query + "\n" + suffix]
    return "\n\n".join(sections)


_PUNCT = str.maketrans("", "", string.punctuation)


def normalize_answer(value: str) -> str:
    """SQuAD-style normalization used in upstream best_subspan_em."""
    text = value.lower().translate(_PUNCT)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def score(example: Example, prediction: str) -> bool:
    """Score only generated text. NQ uses first-line normalized substring matching.

    KV uses case-insensitive containment in the full output. Neither is strict
    whole-answer equality. Never pass the input prompt as part of prediction.
    """
    if example.task == "kv":
        return example.answers[0].lower() in prediction.lower()
    if example.task != "nq":
        raise ValueError(f"Unknown task {example.task!r}")
    answer = normalize_answer(prediction.partition("\n")[0])
    return any(normalize_answer(alias) in answer for alias in example.answers)


def download(n_docs: int, output: str | Path) -> None:
    """Fetch a pinned benchmark file, verify SHA-256, then atomically install."""
    path = Path(output)
    if n_docs not in DIGESTS or not path.name.endswith(".jsonl.gz"):
        raise ValueError("Choose 10, 20 or 30 documents and an output ending in .jsonl.gz")
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() == DIGESTS[n_docs]:
            return
        raise FileExistsError(f"Refusing to replace a different file: {path}")
    url = (f"https://raw.githubusercontent.com/nelson-liu/lost-in-the-middle/{REVISION}/"
           f"qa_data/{n_docs}_total_documents/nq-open-{n_docs}_total_documents_gold_at_0.jsonl.gz")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        stage = Path(temp) / "download"
        digest = hashlib.sha256()
        with urllib.request.urlopen(url, timeout=90) as response, stage.open("wb") as dest:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                dest.write(chunk)
        if digest.hexdigest() != DIGESTS[n_docs]:
            raise ValueError("Source data checksum mismatch")
        stage.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download Liu et al.'s NaturalQuestions benchmark.")
    parser.add_argument("--n-docs", type=int, choices=sorted(DIGESTS), default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    download(args.n_docs, args.output)
    print(f"{args.output}  sha256={DIGESTS[args.n_docs]}")

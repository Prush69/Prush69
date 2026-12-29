"""Negative control: score the first distractor passage as if it were a prediction."""
import argparse
import hashlib
import json
from pathlib import Path

from .data import DIGESTS, natural_questions, normalize_answer, score


def audit(cases):
    counts = dict(upstream=0, nonempty=0, whole_tokens=0)
    examples = dict(empty_only=[], partial_only=[], whole_tokens=[])
    n = 0
    for case in cases:
        if case.task != "nq" or case.position != 1 or len(case.documents) < 2:
            raise ValueError("Expected gold-first NQ cases with distractors")
        n += 1
        # Document strings are title, newline, body. Never score the title.
        body = case.documents[1].split("\n", 1)[1]
        if not score(case, body):
            continue
        counts["upstream"] += 1
        text = normalize_answer(body.partition("\n")[0])
        hits = [a for a in map(normalize_answer, case.answers) if a and a in text]
        whole = [a for a in hits if f" {a} " in f" {text} "]
        counts["nonempty"] += bool(hits)
        counts["whole_tokens"] += bool(whole)
        kind = "whole_tokens" if whole else "partial_only" if hits else "empty_only"
        if len(examples[kind]) < 3:
            alias = (whole or hits or [""])[0]
            witness = alias
            if kind == "partial_only":
                start = text.index(alias)
                left = text.rfind(" ", 0, start) + 1
                right = (text + " ").index(" ", start + len(alias))
                witness = text[left:right]
            examples[kind].append(dict(case=case.case_id, alias=alias, witness=witness))
    if not n:
        raise ValueError("No cases")
    return dict(cases=n, hits=counts, percent={k: round(100*v/n, 3) for k, v in counts.items()},
                examples=examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256(args.path.read_bytes()).hexdigest()
    if digest != DIGESTS[10]:
        parser.error("Expected the official 10-document gold-first gzip")
    result = audit(natural_questions(args.path, positions=[1]))
    print(json.dumps(dict(sha256=digest, **result), indent=2, ensure_ascii=False))

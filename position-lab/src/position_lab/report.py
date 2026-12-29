"""Summarize a rectangular paired run and audit prompts and labels offline."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import random
from . import data
from .run import inputs


def paired(diffs, seed=2718, draws=5000):
    # Resample whole questions, preserving all within-case comparisons.
    rng = random.Random(seed)
    effect = {"delta_pp": round(mean(diffs)*100, 3)}
    if len(diffs) >= 20:
        sims = sorted(sum(rng.choices(diffs, k=len(diffs))) for _ in range(draws))
        effect['ci95_pp'] = [round(100*sims[i]/len(diffs), 3)
                             for i in (int(.025*draws), int(.975*draws)-1)]
    return effect


def summarize(rows, positions, variants, n):
    groups = defaultdict(dict)
    expected = {(v, p) for v in variants
                for p in (positions if v in ('standard','repeat') else [0])}
    for row in rows:
        group = groups[row['case']]
        key = row['variant'], row['position']
        if key in group or row['hit'] not in (0,1):
            raise ValueError('Invalid or repeated observation')
        group[key] = row['hit']
    if len(groups) != n or any(set(g) != expected for g in groups.values()):
        raise ValueError('Missing or unexpected observations. Resume the run first.')
    hits = {f'{v}/{p}': sum(g[v,p] for g in groups.values()) for v,p in sorted(expected)}
    report = dict(questions=n, generations=len(rows), hits=hits,
                  total_prompt_tokens=sum(r['prompt_tokens'] for r in rows),
                  total_completion_tokens=sum(r['completion_tokens'] for r in rows),
                  capped=sum(r['finish_reason']=='length' for r in rows),
                  median_request_ms=median(r['latency_ms'] for r in rows))
    lo, hi = min(positions), max(positions)
    mid = sorted(positions)[len(positions)//2]
    for v in ('standard','repeat'):
        if v in variants and len(positions) >= 3 and len(positions)%2:
            report[v+'_edges_minus_central_slot'] = paired(
                [(g[v,lo]+g[v,hi])/2-g[v,mid] for g in groups.values()])
            report[v+'_questions_with_flips'] = sum(
                len({g[v,p] for p in positions}) > 1 for g in groups.values())
    if {'repeat','standard'} <= set(variants):
        report['repeat_minus_standard'] = paired([
            mean(g['repeat',p]-g['standard',p] for p in positions)
            for g in groups.values()])
    return report


def verify(rows, config, nq=None):
    if config['nq']:
        if not nq or sha256(Path(nq).read_bytes()).hexdigest() != config['nq_sha256']:
            raise ValueError('Supply the exact --nq source for replay')
        cases = data.natural_questions(nq, config['positions'], config['limit'])
    else:
        cases = data.synthetic(config['limit'],config['docs'],config['positions'],config['seed'])
    index = {(r['case'],r['variant'],r['position']):r for r in rows}
    checked = 0
    for ex in cases:
        for v in config['variants']:
            p = ex.position if v in ('standard','repeat') else 0
            if not p and ex.position != config['positions'][0]:
                continue
            r = index[ex.case_id,v,p]
            if (sha256(inputs(ex,v).encode()).hexdigest() != r['prompt_sha256']
                    or int(data.score(ex,r['text'])) != r['hit']):
                raise ValueError(f'Prompt or score mismatch at {ex.case_id} {v} {p}')
            checked += 1
    if checked != len(rows):
        raise ValueError('Unexpected row count')
    return checked


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--nq')
    a = p.parse_args()
    config = json.loads(a.output.with_suffix('.config.json').read_text(encoding='utf-8'))
    rows = [json.loads(line) for line in a.output.read_text(encoding='utf-8').splitlines()]
    result = summarize(rows, config['positions'], config['variants'], config['limit'])
    if a.verify:
        result['verified'] = verify(rows, config, a.nq)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

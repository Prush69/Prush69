"""Case-paired evaluation with an append-only output and checked resume."""
import argparse
import hashlib
import json
from pathlib import Path
from dataclasses import replace
from . import data, backends


def inputs(ex, variant):
    if variant in ('standard', 'repeat'):
        return data.format_prompt(ex, query_aware=variant == 'repeat')
    if ex.task != 'nq':
        raise ValueError('QA-only control')
    if variant == 'closed':
        return f'Answer the following question.\n\nQuestion: {ex.question}\nAnswer:'
    if variant == 'gold':
        docs = (ex.documents[ex.position-1],)
    elif variant == 'top2':
        from .ranking import rank
        docs = tuple(ex.documents[i] for i in rank(ex.question, ex.documents)[:2])
    else:
        raise ValueError(variant)
    return data.format_prompt(replace(ex, documents=docs, position=1))


def evaluate(examples, engine, variants, path, config):
    seen = set()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = path.with_suffix('.config.json')
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8')) != config:
            raise ValueError('Run configuration changed. Choose another output.')
    elif path.exists():
        raise ValueError('Missing manifest for existing run')
    else:
        manifest.write_text(json.dumps(config, indent=2, sort_keys=True)+'\n', encoding='utf-8')
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            key = row['case'], row['variant'], row['position']
            if key in seen:
                raise ValueError('Duplicate trial')
            seen.add(key)
    with path.open('a', encoding='utf8') as out:
        for ex in examples:
            for v in variants:
                pos = ex.position if v in ('standard','repeat') else 0
                key = ex.case_id, v, pos
                if key in seen:
                    continue
                prompt = inputs(ex, v)
                result = engine.generate(prompt)
                row = dict(case=ex.case_id, variant=v, position=pos,
                           prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                           hit=int(data.score(ex, result['text'])), **result)
                print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
                seen.add(key)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--backend', choices=['gguf','hf','vllm'], default='gguf')
    p.add_argument('--nq', help='NQ gzip path. Omit for synthetic key-value.')
    p.add_argument('--docs', type=int, default=20, help='Key-value pairs')
    p.add_argument('--positions', type=int, nargs='+', default=[1,5,10])
    p.add_argument('--variants', nargs='+', default=['standard'],
                   choices=['standard','repeat','closed','gold','top2'])
    p.add_argument('--limit', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--tokens', type=int, default=32)
    p.add_argument('--context', type=int, default=4096)
    p.add_argument('--threads', type=int, default=6)
    p.add_argument('--raw', action='store_true')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    if a.limit < 1 or Path(a.output).suffix != '.jsonl':
        p.error('Use a positive limit and .jsonl output')
    config = vars(a).copy()
    del config['output']
    for name in ('nq','model'):
        if config[name] and Path(config[name]).is_file():
            with open(config[name], 'rb') as f:
                config[name+'_sha256'] = hashlib.file_digest(f, 'sha256').hexdigest()
            config[name] = Path(config[name]).name
    params = dict(max_new_tokens=a.tokens, context_limit=a.context, chat=not a.raw)
    if a.backend == 'gguf':
        engine = backends.GGUFBackend(a.model, threads=a.threads, **params)
    elif a.backend == 'hf':
        engine = backends.HFBackend(a.model, **params)
    else:
        engine = backends.VLLMBackend(a.model, **params)
    cases = (data.natural_questions(a.nq, positions=a.positions, limit=a.limit) if a.nq
             else data.synthetic(a.limit, a.docs, a.positions, a.seed))
    evaluate(cases, engine, a.variants, a.output, config)


if __name__ == '__main__':
    main()

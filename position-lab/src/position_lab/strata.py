"""Join paired reader outcomes to label-blind ranks on the identical crops."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from .data import DIGESTS, natural_questions
from .ranking import rank
from .reader import CROP, HASH, BertWordPieceTokenizer


def analyze(source, hits, vocab):
    if hashlib.sha256(source.read_bytes()).hexdigest() != DIGESTS[10]:
        raise ValueError('Unexpected corpus')
    if hashlib.sha256(vocab.read_bytes()).hexdigest() != HASH['vocab.txt']:
        raise ValueError('Unexpected vocabulary')
    tokenizer = BertWordPieceTokenizer(str(vocab), lowercase=True)
    with hits.open() as f:
        rows = list(csv.DictReader(f))
    index = {int(r['case']):r for r in rows}
    if len(index) != len(rows):
        raise ValueError('Duplicate case')
    strata = {i:dict(questions=0, sorted_hits=0, alternating_hits=0, gains=0, losses=0)
              for i in (1,2,3)}
    for i, ex in enumerate(natural_questions(source,(1,)),1):
        if i not in index:
            continue
        row = index.pop(i)
        docs = []
        for doc in ex.documents[:3]:
            tokens = tokenizer.encode(doc, add_special_tokens=False)
            docs.append(doc[:tokens.offsets[:CROP][-1][1]])
        order = rank(ex.question, docs)
        bucket = strata[order.index(0)+1]
        a, b = int(row['sorted']), int(row['alternating'])
        bucket['questions'] += 1
        bucket['sorted_hits'] += a
        bucket['alternating_hits'] += b
        bucket['gains'] += int(b>a)
        bucket['losses'] += int(a>b)
    if index:
        raise ValueError('Unmatched case')
    return strata


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--nq',type=Path,default=Path('data/nq10.jsonl.gz'))
    p.add_argument('--hits',type=Path,default=Path('results/reader.csv'))
    p.add_argument('--vocab',type=Path,default=Path('data/bert/vocab.txt'))
    a = p.parse_args()
    print(json.dumps(analyze(a.nq,a.hits,a.vocab),indent=2))

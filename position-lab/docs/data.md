# Audit the benchmark

The [authors' release](https://github.com/nelson-liu/lost-in-the-middle/tree/29b8a6d042ce29abccee3db1a73171a107d7e6af/qa_data) supplies one gzip file per gold position. Each 10-, 20- and 30-document file has 2,655 question rows. We only need the gold-first file for each length. The downloader pins the Git revision and verifies SHA-256 before moving a file into place. Raw passages remain local.

From the repository root, with the package installed or `PYTHONPATH=src` set, run

```bash
python -m position_lab.data --n-docs 10 --output data/nq10.jsonl.gz
```

| Document count | Positions used in the release (1-based) | SHA-256 of gold-first gzip |
|---|---|---|
| 10 | 1, 5, 10 | `192a05b27af2b09eec33ca0c94bb5cf82bcaf70d78b3bdff1258df34bf37aab9` |
| 20 | 1, 5, 10, 15, 20 | `69a8dd87a45f07fb3ed9b804917a89db975cd6e488682fc838edca029cc3881f` |
| 30 | 1, 5, 10, 15, 20, 25, 30 | `0500933e0957ee264a8bf57ca4cd58042124f222c814302dbe2e3af788ff4e95` |

## Why move a single passage?

Remove the annotated gold passage, preserve the other passages in order, then insert the gold at the requested 1-based position. This holds distractor identity and relative order fixed. Moving the gold still shifts some distractors and their document numbers. The experiment measures the entire ordering intervention, with no claim that a single attention mechanism caused any difference.

A case is a source row. `nq-1` means the first row, and `limit` takes a prefix before position expansion. A sample of 20 cases at three positions gives 60 predictions but only 20 paired units. Prefix sampling can introduce selection bias. Use the full data for comparisons with paper-level estimates.

## Recompute the layout audit

We checked the 10-document reconstruction against both remaining official files. All 2,655 questions at position 5 and all 2,655 at position 10 matched, including aliases and ordered titles and bodies. These 5,310 comparisons test data equivalence. They do not count as inference trials.

The following command fetches two additional gzip files into memory, about 15 MiB in total. It compares ordered documents directly with upstream fields to avoid testing the loader against itself.

```bash
python - <<'PY'
import gzip, hashlib, io, json, urllib.request
from position_lab.data import REVISION, natural_questions

checksums = {
    5: "f8425253dafc19cd9de31c06ab6c8b57d4da2bf48b8ea2d0790b805fb3aa1968",
    10: "fab97badc6d69bae53c805bb198e8742a78ddf3c40a076989ef62891b76c997f",
}
for p, digest in checksums.items():
    url = (f"https://raw.githubusercontent.com/nelson-liu/lost-in-the-middle/{REVISION}/"
           f"qa_data/10_total_documents/nq-open-10_total_documents_gold_at_{p-1}.jsonl.gz")
    with urllib.request.urlopen(url, timeout=90) as response:
        raw = response.read()
    assert hashlib.sha256(raw).hexdigest() == digest
    local = natural_questions("data/nq10.jsonl.gz", [p])
    with gzip.open(io.BytesIO(raw)) as rows:
        count = 0
        for item, row in zip(local, map(json.loads, rows), strict=True):
            assert item.question == row["question"]
            assert item.answers == tuple(row["answers"])
            assert item.documents == tuple(c["title"]+"\n"+c["text"] for c in row["ctxs"])
            count += 1
        assert count == 2655
        print(f"position {p}: {count} identical layouts")
PY
```

## Scoring edge cases

- **NQ.** The [evaluation script](https://github.com/nelson-liu/lost-in-the-middle/blob/29b8a6d042ce29abccee3db1a73171a107d7e6af/scripts/evaluate_qa_responses.py) takes the first generated line. We lowercase, delete ASCII punctuation, remove English articles and collapse whitespace. A hit requires at least one normalized alias as a substring of the normalized prediction. This can reward an answer such as `123` for reference `12`. Python's standard `re` handles the article pattern here. The upstream implementation uses the third-party `regex` engine, which can handle Unicode word boundaries differently.
- **Empty alias.** Row `nq-1452` has a `*` alias that normalizes to an empty string. The original metric awards a hit for every prediction on that row, including an empty answer. We preserve the behavior for comparability. For the full corpus, a useful sensitivity analysis is to exclude that row or ignore empty aliases and report the change separately.
- **Synthetic lookup.** A seeded generator draws unique UUID4-format keys and values. Each paired example queries the same key with its record moved across slots. This is new synthetic data, distinct from the authors' released UUID instances. Following the [KV evaluator](https://github.com/nelson-liu/lost-in-the-middle/blob/29b8a6d042ce29abccee3db1a73171a107d7e6af/scripts/evaluate_kv_responses.py), a hit requires the target value anywhere in the case-insensitive generated output.
- **Leakage.** Never score prompt text together with the answer. The gold value occurs in the input by construction. The prompt templates use only the question and visible documents. The gold position, labels, retrieval scores and answer strings remain outside the formatting code.

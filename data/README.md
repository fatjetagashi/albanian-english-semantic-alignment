# Data sources and preparation

The project uses official fastText Wikipedia word vectors and the official
MUSE Albanian-English dictionaries. It keeps the original train/test split.
No queries are removed based on the models' predictions.

| Input | Role | Source |
|---|---|---|
| `wiki.sq.100000.vec` | First 100,000 Albanian vector rows | [fastText](https://dl.fbaipublicfiles.com/fasttext/vectors-wiki/wiki.sq.vec) |
| `wiki.en.100000.vec` | First 100,000 English vector rows | [fastText](https://dl.fbaipublicfiles.com/fasttext/vectors-wiki/wiki.en.vec) |
| `sq-en.0-5000.txt` | Supervised training dictionary | [MUSE training](https://dl.fbaipublicfiles.com/arrival/dictionaries/sq-en.0-5000.txt) |
| `sq-en.5000-6500.txt` | Held-out test dictionary | [MUSE test](https://dl.fbaipublicfiles.com/arrival/dictionaries/sq-en.5000-6500.txt) |

The vector files have one token and 300 coordinates per row. The first line
contains the row count and dimension. The downloader streams a frequency-ordered
subset rather than the complete English file of about 6.6 GB. Local vector
subsets occupy 262,007,573 and 261,485,723 bytes. Dictionary sizes are 106,946
and 31,420 bytes. Checksums are recorded in `results/data_manifest.json`.

## Download and preparation

```powershell
python -m scripts.download_data --include-embeddings
python -m scripts.inspect_data
python -m scripts.prepare_data
```

Inputs go in `data/raw/`; generated matrices and grouped answers go in
`data/processed/`. Both folders are excluded from Git. Temporary downloads use
`.part` files and are renamed after successful completion.

Tokens use Unicode NFC and case folding. Diacritics remain. Duplicate normalized
tokens keep the first vector. Entries that cannot represent one dictionary
token are skipped. Numeric dimensions and finite values are checked. Pairs
without both vectors are excluded; all surviving answers for one source word
are grouped for evaluation.

## Validated counts

| Measure | Training | Test |
|---|---:|---:|
| Original unique pairs | 6,944 | 1,931 |
| Retained pairs | 6,838 | 1,890 |
| Pair coverage | 98.47% | 97.88% |
| Original source queries | 4,998 | 1,500 |
| Retained source queries | 4,937 | 1,468 |
| Query coverage | 98.78% | 97.87% |
| Pairs missing only an English vector | 106 | 41 |
| Pairs missing an Albanian vector | 0 | 0 |

After token normalization, 99,863 Albanian and 99,982 English vectors remain.
Train/test pair overlap and source-query overlap are both zero. The MUSE names
`0-5000` and `5000-6500` describe source-frequency bands, not literal row counts.

The 32 excluded test queries have Albanian vectors, but none of their listed
English translations survives the target cutoff. Reported retrieval metrics
use 1,468 evaluable queries; a second result counts exclusions as misses over
all 1,500 original queries.

## Vocabulary cutoff and limitations

The earlier comparison measured 50,000 and 100,000 raw rows. Query coverage
rose from 94.73% to 97.87%. Because this decision consulted official test
coverage, test information influenced dataset design. The follow-up retains
the same cutoff and does not claim a fresh external evaluation.

## Licensing

fastText vectors are distributed under CC BY-SA 3.0. Cite the fastText paper
and MUSE when using these resources. See the official [fastText vector page](https://fasttext.cc/docs/en/pretrained-vectors.html)
and [MUSE repository](https://github.com/facebookresearch/MUSE) for source details.

# Data sources and preparation

The project uses two complementary resources:

1. monolingual fastText Wikipedia vectors for Albanian and English;
2. the MUSE Albanian-English dictionaries for supervised training and testing.

## Official sources

| Resource | Role | Official URL | Remote size |
|---|---|---|---:|
| `wiki.sq.vec` | Albanian embeddings | <https://dl.fbaipublicfiles.com/fasttext/vectors-wiki/wiki.sq.vec> | 366,102,468 bytes |
| `wiki.en.vec` | English embeddings | <https://dl.fbaipublicfiles.com/fasttext/vectors-wiki/wiki.en.vec> | 6,597,238,061 bytes |
| `sq-en.0-5000.txt` | Training dictionary | <https://dl.fbaipublicfiles.com/arrival/dictionaries/sq-en.0-5000.txt> | 106,946 bytes |
| `sq-en.5000-6500.txt` | Test dictionary | <https://dl.fbaipublicfiles.com/arrival/dictionaries/sq-en.5000-6500.txt> | 31,420 bytes |

The official fastText vectors are 300-dimensional and frequency ordered. To
avoid downloading and loading the complete 6.6 GB English file, the preparation
script streams only the first 100,000 vectors from each language. This keeps the
most frequent real pretrained vectors and applies the same limit to both
languages.

The MUSE filenames describe source-vocabulary frequency bands, not literal row
counts. After UTF-8 parsing and exact-pair deduplication, the current official
files contain 6,944 unique training pairs and 1,931 unique test pairs. Their
official `0-5000` / `5000-6500` split is preserved to prevent test leakage.

## Download

Download the small bilingual dictionaries:

```powershell
python -m scripts.download_data
```

Download the dictionaries and stream 100,000 vectors per language:

```powershell
python -m scripts.download_data --include-embeddings
```

Downloaded resources are stored under `data/raw/` and are excluded from Git.
Temporary files use the `.part` suffix and are atomically renamed only after a
successful download.

## Validation and preprocessing decisions

Run:

```powershell
python -m scripts.inspect_data
python -m scripts.prepare_data
```

The pipeline applies the following deterministic decisions:

- Unicode NFC normalization;
- Unicode case folding for consistent matching;
- first occurrence retained for normalized duplicate vocabulary tokens;
- whitespace-only or whitespace-containing vocabulary tokens skipped because
  the MUSE dictionaries contain one token per language;
- float32 embedding storage to reduce memory use;
- exact train/test overlap detection;
- source-query train/test overlap detection;
- explicit OOV counts for source-only, target-only, and both-missing pairs;
- pair and query coverage reporting;
- L2 normalization of training vectors before alignment;
- grouping of all valid English translations for each Albanian test word.

Generated matrices, filtered pairs, grouped test answers, and summaries are
written to `data/processed/`. This directory remains local because the files are
deterministically reproducible from the official sources. Reviewed summaries
are copied into the versioned `results/` directory.

## Vocabulary-size decision

Both 50,000 and 100,000 rows per language were measured before selecting the
final default. The 100,000-row configuration improves test-pair coverage from
93.47% to 97.88% and test-query coverage from 94.73% to 97.87%. Only 32 of the
1,500 test queries are then out of vocabulary. Downloading the complete English
file would require about 6.6 GB for at most a further 2.13 percentage-point gain
in query coverage, so the complete dataset is not justified for this laptop-scale
experiment.

## Validated 100,000-row subset

The preprocessing pipeline was executed on 8 December 2026 with the default
100,000-row configuration and produced the following statistics:

| Measure | Value |
|---|---:|
| Embedding dimension | 300 |
| Albanian vocabulary after normalization | 99,863 |
| English vocabulary after normalization | 99,982 |
| Local Albanian subset size | 262,007,573 bytes |
| Local English subset size | 261,485,723 bytes |
| Original unique training pairs | 6,944 |
| Retained training pairs | 6,838 |
| Training pair coverage | 98.47% |
| Retained training queries | 4,937 / 4,998 (98.78%) |
| Original unique test pairs | 1,931 |
| Retained test pairs | 1,890 |
| Test pair coverage | 97.88% |
| Retained test queries | 1,468 / 1,500 (97.87%) |
| Exact train/test pair overlap | 0 |
| Train/test source-query overlap | 0 |

All removed dictionary pairs were caused by English target words falling
outside the 100,000-row subset. The machine-readable validated summary is stored
in `results/data_preparation_summary.json`.

## Licensing and citation

The fastText vectors are distributed under CC BY-SA 3.0. The final IEEE report
must cite the fastText paper and the MUSE work, and must record the exact
vocabulary size and retained dictionary coverage used in every experiment.

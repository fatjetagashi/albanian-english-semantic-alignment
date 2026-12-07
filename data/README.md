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
script streams only the first 50,000 vectors from each language. The resulting
local subset remains real pretrained data and uses the same vocabulary limit for
both languages.

The MUSE filenames describe source-vocabulary frequency bands, not literal row
counts. After UTF-8 parsing and exact-pair deduplication, the current official
files contain 6,944 unique training pairs and 1,931 unique test pairs. Their
official `0-5000` / `5000-6500` split is preserved to prevent test leakage.

## Download

Download the small bilingual dictionaries:

```powershell
python -m scripts.download_data
```

Download the dictionaries and stream 50,000 vectors per language:

```powershell
python -m scripts.download_data --include-embeddings --max-vocab 50000
```

Downloaded resources are stored under `data/raw/` and are excluded from Git.
Temporary files use the `.part` suffix and are atomically renamed only after a
successful download.

## Validation and preprocessing decisions

Run:

```powershell
python -m scripts.inspect_data --vocab-size 50000
```

The pipeline applies the following deterministic decisions:

- Unicode NFC normalization;
- Unicode case folding for consistent matching;
- first occurrence retained for normalized duplicate vocabulary tokens;
- whitespace-only or whitespace-containing vocabulary tokens skipped because
  the MUSE dictionaries contain one token per language;
- float32 embedding storage to reduce memory use;
- exact train/test overlap detection;
- explicit OOV counts for source-only, target-only, and both-missing pairs;
- coverage reported as retained pairs divided by original pairs.

The generated summary is written to `data/processed/data_summary.json`. This
summary is local until final experiment results are reviewed and copied into the
versioned `results/` directory.

## Validated 50,000-row subset

The pipeline was executed on 7 December 2026 with `--max-vocab 50000` and
produced the following validated statistics:

| Measure | Value |
|---|---:|
| Embedding dimension | 300 |
| Albanian vocabulary after normalization | 49,952 |
| English vocabulary after normalization | 49,994 |
| Local Albanian subset size | 130,684,237 bytes |
| Local English subset size | 130,950,956 bytes |
| Original unique training pairs | 6,944 |
| Retained training pairs | 6,675 |
| Training coverage | 96.13% |
| Original unique test pairs | 1,931 |
| Retained test pairs | 1,805 |
| Test coverage | 93.47% |
| Exact train/test pair overlap | 0 |

All removed dictionary pairs were caused by English target words falling
outside the 50,000-row subset. The machine-readable validated summary is stored
in `results/data_preparation_summary.json`.

## Licensing and citation

The fastText vectors are distributed under CC BY-SA 3.0. The final IEEE report
must cite the fastText paper and the MUSE work, and must record the exact
vocabulary size and retained dictionary coverage used in every experiment.

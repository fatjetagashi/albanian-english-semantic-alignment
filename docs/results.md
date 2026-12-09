# Results and Discussion

## 1. Dataset validation

The selected 100,000-row fastText configuration produced 99,863 normalized
Albanian tokens and 99,982 normalized English tokens. All omitted dictionary
pairs were missing an English target from the selected vocabulary; no retained
Albanian source vector was missing.

| Split | Original pairs | Retained pairs | Pair coverage | Original queries | Retained queries | Query coverage |
|---|---:|---:|---:|---:|---:|---:|
| Train | 6,944 | 6,838 | 98.47% | 4,998 | 4,937 | 98.78% |
| Test | 1,931 | 1,890 | 97.88% | 1,500 | 1,468 | 97.87% |

There are zero shared bilingual pairs and zero shared Albanian queries between
training and test data. The reported evaluation therefore does not retrieve
answers for source words already observed during mapping training.

## 2. Full-data baseline

The main model uses all 6,838 retained training pairs and exact cosine retrieval
over all 99,982 English candidates.

| Metric | Score | Direct interpretation |
|---|---:|---|
| Precision@1 | 38.15% | 560 of 1,468 queries have a valid translation first |
| Precision@5 | 59.95% | 880 of 1,468 have a valid translation in the first five |
| MRR | 48.26% | correct translations are generally concentrated near the top |

Examples from the generated prediction file illustrate that the mapping often
preserves both direct equivalence and nearby semantic structure:

| Albanian query | First prediction | Other close English candidates | Gold translation |
|---|---|---|---|
| `adresë` | `address` | `subnet`, `email`, `requester`, `login` | `address` |
| `aeroport` | `airport` | `airliner`, `airliners`, `heathrow`, `airports` | `airport` |
| `analizë` | `analysis` | `analytical`, `analytically`, `analyses`, `analysing` | `analysis` |
| `ardhja` | `arrival` | `impending`, `imminent`, `departure`, `upheaval` | `arrival` |
| `arritje` | `achievement` | `accomplishment`, `achievements`, `achieving` | `achievement` or `accomplishment` |

## 3. Effect of training dictionary size

| Training pairs | Precision@1 | Precision@5 | MRR |
|---:|---:|---:|---:|
| 1,000 | 24.73% | 43.60% | 33.99% |
| 3,000 | 34.13% | 56.13% | 44.43% |
| 5,000 | 36.85% | 58.86% | 46.91% |
| 6,838 | **38.15%** | **59.95%** | **48.26%** |

Increasing supervision from 1,000 to 6,838 pairs improves Precision@1 by 13.42
percentage points, Precision@5 by 16.35 points, and MRR by 14.26 points. The
largest gain occurs between 1,000 and 3,000 pairs.

The improvement becomes smaller after 5,000 pairs. Adding the remaining 1,838
pairs improves Precision@1 by 1.29 points, Precision@5 by 1.09 points, and MRR
by 1.34 points. This indicates diminishing returns, but the full dictionary is
still the best configuration for all three metrics.

## 4. Interpretation

The monotonic trend supports the expected conclusion that more bilingual anchor
pairs estimate the cross-lingual rotation more accurately. The 38.15% P@1 score
also shows that a single global linear map does not solve every translation.
Polysemy, rare words, named entities, morphological variation, and differences
between the monolingual Wikipedia spaces remain difficult.

Precision@5 is 21.80 percentage points above Precision@1. Therefore, many valid
translations are close to the top even when they are not the first result. This
makes the aligned space potentially useful for candidate generation, while a
downstream reranker or context-aware model would be needed for more reliable
single-answer translation.

## 5. Reproducibility

The reviewed machine-readable outputs are:

- `results/data_preparation_summary.json` for coverage and OOV statistics;
- `results/preprocessing_summary.json` for matrix and split validation;
- `results/alignment_summary.json` for the full-data baseline;
- `results/training_size_comparison.json` and `.csv` for the controlled
  supervision experiment.

Running `python -m scripts.run_alignment` regenerates the mapping, metrics, and
per-query predictions. Running `python -m scripts.compare_training_sizes`
regenerates the comparison with seed 42.

## 6. Conclusion

The project demonstrates that real Albanian and English monolingual fastText
spaces can be aligned with a small supervised and fully reproducible pipeline.
The final model retrieves a valid translation first for 38.15% of unseen
Albanian queries and within five candidates for 59.95%. Controlled experiments
show that all tested increases in bilingual supervision improve performance,
with diminishing gains beyond 5,000 pairs.

# Results and discussion

## Final comparison

All rows rank 99,982 English candidates for the same 1,468 Albanian queries.
Final fitting uses 6,838 bilingual pairs. The final system combines a learned
embedding map with a validated spelling signal.

| Method | P@1 (%) | P@5 (%) | MRR × 100 |
|---|---:|---:|---:|
| Procrustes + cosine | 38.15 | 59.95 | 48.26 |
| Procrustes + CSLS | 41.62 | 63.83 | 52.20 |
| RCSLS + CSLS | 44.28 | 64.44 | 53.61 |
| **RCSLS + CSLS + spelling bonus** | 62.67 | 79.43 | 70.19 |

The pure RCSLS+CSLS result is retained as a baseline. Adding the spelling bonus
raises P@1 by 18.39 percentage points. With no mean
centering selected, the embedding map itself is unchanged in this comparison.
The gain therefore measures the auxiliary spelling signal, not improved
semantic geometry.

## Validation selection

The original RCSLS grid selected learning rate 25 and 10 updates by validation
MRR. The follow-up fixes those settings and compares two preprocessing choices,
two mappings and four spelling weights. These are 16 settings on the same 987
validation queries; fitting uses 5,476 pairs. Best weight within each combination:

| Centering | Mapping | Best bonus | P@1 (%) | MRR × 100 |
|---|---|---:|---:|---:|
| No | procrustes | 0.4 | 68.79 | 75.60 |
| No | rcsls | 0.4 | 71.33 | 77.50 |
| Yes | procrustes | 0.4 | 68.19 | 74.88 |
| Yes | rcsls | 0.4 | 70.92 | 77.11 |

The selected system has validation P@1 71.33%
and MRR 77.50%. Mean centering did not
improve the selected validation result. A negative normalization result is kept
in the experiment record rather than removed from the comparison.

## Paired gains and coverage

Compared with the rerun uncentered RCSLS+CSLS baseline:

| Measure | Gain (points) | 95% interval |
|---|---:|---:|
| P@1 | 18.39 | 16.35 to 20.50 |
| P@5 | 14.99 | 13.15 to 16.89 |
| MRR × 100 | 16.58 | 14.74 to 18.48 |

Intervals use 10,000 paired query-bootstrap draws. They condition on the fitted
models; they do not account for choosing the experiment after seeing earlier
benchmark results.

The final system retrieves a listed answer first for
920 queries and within five for
1166. Over all 1,500 original test queries,
counting 32 exclusions as misses, P@1 is 61.33% and
P@5 is 77.73%. All exclusions result from missing
English targets. There are no missing Albanian source vectors in these counts.

## Original controlled experiments

Holding Procrustes fixed, CSLS raises P@1 from 38.15% to 41.62%. Holding CSLS
fixed, RCSLS reaches 44.28%. The original paired gain is 2.66 points, with a
95% interval of 1.02 to 4.22. Its P@5 gain has an interval including zero.

The Procrustes+cosine supervision study gives:

| Training pairs | P@1 (%) | P@5 (%) | MRR × 100 |
|---:|---:|---:|---:|
| 1,000 | 24.73 | 43.60 | 33.99 |
| 3,000 | 34.13 | 56.13 | 44.43 |
| 5,000 | 36.85 | 58.86 | 46.91 |
| 6,838 | 38.15 | 59.95 | 48.26 |

Seeds 7, 101 and 2026 give P@1 ranges of 22.62–24.73% at 1,000 pairs,
32.97–34.33% at 3,000 and 36.31–37.94% at 5,000. Full-budget fits use identical
pair order. This ablation describes Procrustes+cosine, not the final hybrid.

The separate pseudo-dictionary experiment lowered validation MRR from 65.02%
to 61.99% and then 61.71%. Its update replaces supervised seed pairs with
predicted mutual neighbors. No self-learning iteration was selected.

## Interpreting the spelling result

The original dictionary accepts an identical English string for 361 test
queries. The original RCSLS system hits 74 of those at rank one. Among the
other 1,107 queries it hits 576. An always-copy reference would satisfy 361 of
the 1,468 queries, or 24.59%, if an unavailable string is counted as a miss.

These groups describe exact spelling, not Latin origin or an annotation of
cognates. They include names, abbreviations and technical strings. A spelling
bonus can retrieve these entries, but can also promote a shared spelling with
the wrong meaning. The per-query CSV includes successes and regressions.

| Gold-set group | Queries | RCSLS top-one hits | Hybrid top-one hits |
|---|---:|---:|---:|
| Identical spelling is accepted | 361 | 74 | 356 |
| Different spelling required | 1107 | 576 | 564 |

These counts use gold sets only to describe outcomes after ranking. The
spelling rule itself never receives a gold-set group label.

## Reproduction and scope

Run `python -m scripts.reproduce --skip-download` when the source files are
available, then `python -m pytest -q`. The current suite has 53 tests, including
checks that saved-model lookup matches evaluation with and without centering,
and that the spelling rule makes the same predictions regardless of gold labels.

The current follow-up used Python 3.13.3 and NumPy
2.2.5. Its recorded runtime was 218.83
seconds. Input hashes are in `results/data_manifest.json`.

The original vocabulary cutoff consulted test coverage, and the follow-up was
designed after inspection of the existing benchmark. The results support a
useful extension within this project. They do not establish performance on an
independent test, nor translation quality for every Albanian word or sentence.

The main evidence files are `results/rcsls_comparison.json`,
`results/improvement_comparison.json` and their corresponding query CSV files.
`results/query_analysis.json` describes the original Procrustes/RCSLS comparison;
it must not be interpreted as subgroup analysis of the final hybrid.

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

There are zero shared bilingual pairs and zero shared Albanian source queries
between training and test. The reported evaluation therefore does not retrieve
answers for source words already observed during mapping training.

## 2. Validation-based method selection

The method and RCSLS hyperparameters were selected on 987 validation queries,
split by Albanian source word from the training dictionary (seed 42). The
official test split was kept separate. The search selected learning rate 25 and
10 RCSLS iterations by validation MRR.

| Validation method | P@1 | P@5 | MRR |
|---|---:|---:|---:|
| Procrustes + cosine | 53.39% | 71.33% | 61.70% |
| Procrustes + CSLS | 57.35% | 73.76% | 65.02% |
| **RCSLS + CSLS (selected)** | **59.68%** | **75.68%** | **66.70%** |

A separate pseudo-dictionary self-learning experiment did not improve validation
results. Its first and second iterations reached MRRs of 61.99% and 61.71%,
below the Procrustes+CSLS starting value of 65.02%. That refinement was not
selected for the final model.

## 3. Final test comparison

The selected RCSLS setting was retrained on all 6,838 retained training pairs
before evaluation on the 1,468 official test queries. Every method below ranks
all 99,982 retained English candidates. P@1 is the percentage of queries with a
valid translation ranked first; P@5 counts a valid translation within the top
five; MRR averages the reciprocal rank of the first valid translation.

| Test method | P@1 | P@5 | MRR |
|---|---:|---:|---:|
| Procrustes + cosine | 38.15% | 59.95% | 48.26% |
| Procrustes + CSLS | 41.62% | 63.83% | 52.20% |
| **RCSLS + CSLS (selected)** | **44.28%** | **64.44%** | **53.61%** |

Relative to Procrustes+CSLS, RCSLS improves P@1 by 2.66 percentage points,
P@5 by 0.61 points, and MRR by 1.41 points on this test set. Further language
pairs or repeated data splits would be needed to establish how consistently the
gains generalize.

The paired query analysis records 91 new first-position hits and 52 displaced
hits, giving the net gain of 39. With 10,000 paired bootstrap draws and seed 42,
the 95% intervals for gains in percentage points are as follows.

| Measure | Gain | Lower bound | Upper bound |
|---|---:|---:|---:|
| P@1 | 2.66 | 1.02 | 4.22 |
| P@5 | 0.61 | -0.68 | 1.91 |
| MRR × 100 | 1.41 | 0.38 | 2.43 |

The P@5 interval includes zero. The intervals condition on the fitted models.
Counting all 32 excluded queries as misses gives 43.33% P@1 and 63.07% P@5 over
the original 1,500 queries. The 100,000-row cutoff was chosen partly from test
vocabulary coverage, which exposes test information at dataset-design time.

RCSLS training neighborhoods use the first 10,000 frequency-ordered vectors
per language to control training cost. Final CSLS retrieval still ranks every
retained English candidate. This result does not represent RCSLS training with
the complete 100,000-vector negative pools.

## 4. Effect of training dictionary size

This separate ablation uses the Procrustes+cosine baseline, not the selected
RCSLS+CSLS model.

| Training pairs | Precision@1 | Precision@5 | MRR |
|---:|---:|---:|---:|
| 1,000 | 24.73% | 43.60% | 33.99% |
| 3,000 | 34.13% | 56.13% | 44.43% |
| 5,000 | 36.85% | 58.86% | 46.91% |
| 6,838 | **38.15%** | **59.95%** | **48.26%** |

Increasing supervision from 1,000 to 6,838 pairs improves P@1 by 13.42
percentage points, P@5 by 16.35 points, and MRR by 14.26 points. The largest
gain occurs between 1,000 and 3,000 pairs. The improvement becomes smaller
after 5,000 pairs: the final 1,838 pairs add 1.29 points in P@1, 1.09 in P@5,
and 1.34 in MRR.

## 5. Interpretation

Changing the subset seed to 7, 101 or 2026 gives P@1 ranges of 22.62–24.73% at
1,000 pairs, 32.97–34.33% at 3,000 and 36.31–37.94% at 5,000. Each full-budget
fit uses canonical pair order and reaches 38.15%. The individual results are in
`results/training_size_seeds.csv`.

For RCSLS+CSLS, P@5 is 20.16 percentage points above P@1. Many valid
translations are therefore close to the top even when they are not ranked
first. The aligned space can serve as a translation-candidate generator, while
a context-aware reranker could improve single-answer selection.

Examples from the generated predictions illustrate both direct equivalence and
nearby semantic structure:

| Albanian query | First RCSLS prediction | Gold translation | Gold rank, Procrustes to RCSLS |
|---|---|---|---|
| `aeroport` | `airport` | `airport` | 1 to 1 |
| `mishi` | `flesh` | `flesh`, `gravy`, `meat` | 3 to 1 |
| `acidi` | `acid` | `acid` | 7 to 1 |
| `akte` | `enactments` | `acts` | 2 to 3 |
| `altlink` | `ustring` | `altlink` | 1 to 6 |

Both methods in the paired comparison use CSLS. The complete query CSV records
all accepted targets, both top-five lists and the exact first accepted ranks.
Among 361 queries accepting an identical English string, Procrustes and RCSLS
record 73 and 74 top-one hits. Among the other 1,107 queries they record 538 and
576 hits. These subgroups describe exact dictionary matches.

Errors often involve named entities, inflectional variants, polysemy, or broad
topical association. The static vectors cannot use sentence context to resolve
these cases. CSLS reduces the effect of frequent hubs, but it does not remove
morphological or semantic ambiguity.

## 6. Reproducibility

The reviewed machine-readable outputs are:

- `results/data_preparation_summary.json` for coverage and OOV statistics;
- `results/preprocessing_summary.json` for matrix and split validation;
- `results/alignment_summary.json` for the Procrustes baseline;
- `results/training_size_comparison.json` and `.csv` for the controlled
  Procrustes+cosine supervision experiment;
- `results/retrieval_method_comparison.json` for cosine versus CSLS;
- `results/rcsls_comparison.json` for validation selection and final test metrics;
- `results/refinement_comparison.json` for the self-learning validation study.
- `results/rcsls_comparison_queries.csv` for all 1,468 paired predictions;
- `results/query_analysis.json` for counts and gold-set subgroups;
- `results/training_size_seeds.csv` for all four supervision seeds;
- `results/data_manifest.json` for source URLs, sizes and SHA-256 hashes.

`python -m scripts.reproduce --skip-download` regenerates all experiments with
local data. Verified RCSLS comparisons took approximately four to six minutes on the
verified workstation with four BLAS threads. Its exact wall time and numerical
environment are recorded in its JSON output.

Running `python -m scripts.procrustes_csls.run_alignment` regenerates the
Procrustes mapping and cosine baseline. Add `--retrieval-metric csls` to run
CSLS. Running `python -m scripts.procrustes_csls.compare_training_sizes`
regenerates the training-size comparison with seed 42.

Running `python -m scripts.rcsls.compare_rcsls` reproduces the RCSLS validation
search and final comparison. Running
`python -m scripts.muse_self_learning.compare_refinement` reproduces the
pseudo-dictionary validation experiment.

## 7. Conclusion

The project aligns real Albanian and English fastText spaces with a reproducible
supervised pipeline. RCSLS with CSLS is the best tested method: it retrieves a
valid translation first for 44.28% of unseen Albanian queries and within five
candidates for 64.44%. The gain over Procrustes+CSLS is modest but positive on
all three reported test metrics. The self-learning experiment did not improve
validation results, and RCSLS training with full 100,000-vector negative pools
remains future work.

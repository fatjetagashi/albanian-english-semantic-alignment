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

The RCSLS grid tested four learning rates and two iteration checkpoints. The
setting with the highest validation MRR was selected before final test scoring.

| Learning rate | Iterations | P@1 | P@5 | MRR |
|---:|---:|---:|---:|---:|
| 1 | 10 | 57.65% | 74.16% | 65.35% |
| 1 | 20 | 58.36% | 74.77% | 65.87% |
| 10 | 10 | 59.17% | 75.68% | 66.56% |
| 10 | 20 | 59.47% | 75.38% | 66.56% |
| **25** | **10** | **59.68%** | **75.68%** | **66.70%** |
| 25 | 20 | 58.87% | 74.37% | 65.98% |
| 50 | 10 | 58.87% | 74.06% | 65.93% |
| 50 | 20 | 57.14% | 73.96% | 64.82% |

The pseudo-dictionary self-learning comparison used the same validation queries.

| Iteration | Pseudo pairs | P@1 | P@5 | MRR |
|---:|---:|---:|---:|---:|
| 0 (Procrustes+CSLS) | 0 | 57.35% | 73.76% | 65.02% |
| 1 | 4,277 | 54.31% | 71.12% | 61.99% |
| 2 | 4,710 | 54.20% | 70.82% | 61.71% |

The zero-iteration Procrustes+CSLS checkpoint remained best, so the
pseudo-dictionary refinement was not selected for the final model.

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
| **RCSLS + CSLS (selected)** | **44.28%** | **64.44%** | **53.59%** |

Relative to Procrustes+CSLS, RCSLS improves P@1 by 2.66 percentage points,
P@5 by 0.61 points, and MRR by 1.38 points on this test set. Further language
pairs or repeated data splits would be needed to establish how consistently the
gains generalize.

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

For RCSLS+CSLS, P@5 is 20.16 percentage points above P@1. Many valid
translations are therefore close to the top even when they are not ranked
first. The aligned space can serve as a translation-candidate generator, while
a context-aware reranker could improve single-answer selection.

Examples from the generated RCSLS+CSLS test predictions illustrate direct
equivalence and nearby semantic structure. The full per-query file is
`results/generated/rcsls_predictions.csv`:

| Albanian query | First prediction | Other close English candidates | Gold translation |
|---|---|---|---|
| `adresë` | `address` | `subnet`, `adress`, `login`, `caller` | `address` |
| `aeroport` | `airport` | `airliner`, `airliners`, `heathrow`, `airports` | `airport` |
| `analizë` | `analysis` | `analytical`, `analytically`, `analyze`, `analysing` | `analysis` |
| `ardhja` | `arrival` | `impending`, `departure`, `imminent`, `demise` | `arrival` |
| `arritje` | `achievement` | `accomplishment`, `achievements`, `achiever`, `achieved` | `accomplishment` or `achievement` |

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
- `results/generated/rcsls_predictions.csv` for per-query final-model results;
- `models/rcsls_mapping.npy` for the trained RCSLS matrix (kept local);
- `results/refinement_comparison.json` for the self-learning validation study.

Running `python -m scripts.procrustes_csls.run_alignment` regenerates the
Procrustes mapping and cosine baseline. Add `--retrieval-metric csls` to run
CSLS. Running `python -m scripts.procrustes_csls.compare_training_sizes`
regenerates the training-size comparison with seed 42.

Running `python -m scripts.rcsls.compare_rcsls` reproduces the RCSLS validation
search and final comparison; the command also saves the RCSLS mapping and
per-query test predictions to `models/` and `results/generated/`. Running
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
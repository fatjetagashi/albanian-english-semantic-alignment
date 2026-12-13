# Methodology

## Task and resources

The task is Albanian-to-English bilingual lexicon induction. A query is one
Albanian word type, and the output is a ranking of English words. The project
does not translate sentences or infer the historical origin of words.

The inputs are independently trained, 300-dimensional fastText Wikipedia
vectors and the official MUSE Albanian-English train/test dictionaries. We
retain the first 100,000 raw vector rows in each language. After normalization,
99,863 Albanian and 99,982 English tokens remain. Sources and coverage are in
[the data description](../data/README.md).

## Data preparation

Tokens use Unicode NFC and case folding. Diacritics such as ë and ç remain.
The first vector is retained when normalized tokens collide. Malformed rows
are rejected; entries that cannot represent a single token are skipped.
Vectors use float32. A bilingual pair is retained only when both words have
vectors. All retained English answers for each Albanian query are accepted.

The original MUSE split is preserved. Its training and test files contain
different source-frequency bands. Both exact pair overlap and source-word
overlap are zero. English targets can occur in both splits because retrieval
uses one shared English candidate vocabulary.

Validation holds out 20% of retained training source words with seed 42. All
translations of a word stay in the same split. This gives 5,476 fitting pairs
and 987 validation queries. Final fitting uses all 6,838 retained training pairs.

## Alignment

### Orthogonal Procrustes

Training matrices X and Y contain corresponding Albanian and English rows.
Each row is L2-normalized. We solve:

```text
minimize ||XW - Y||², subject to WᵀW = I
XᵀY = U S Vᵀ
W = U Vᵀ
```

Source row vectors multiply W on the right. The orthogonality constraint
preserves source inner products. It does not guarantee that every mapped
neighbor is a translation. The implementation is in `src/alignment.py`.

### RCSLS

RCSLS initializes W with Procrustes, then updates it using a retrieval loss:

```text
loss = average over training pairs of:
       -2 dot(xW, y)
       + mean of the 10 highest dot(xW, target_negative)
       + mean of the 10 highest dot(source_negative W, y)
```

The map is unconstrained during refinement. Training uses dot products of
normalized input vectors; mapped vectors are normalized again for retrieval.
Backtracking reduces a proposed step when the loss increases. The original
validation grid compared learning rates 1, 10, 25 and 50 at 10 and 20 updates.
It selected rate 25 and 10 updates. The follow-up keeps those settings fixed.
Negative pools contain the first 10,000 retained vectors per language.

## Retrieval

Cosine ranks by vector direction. CSLS adjusts for crowded neighborhoods:

```text
CSLS(x, y) = 2 cosine(xW, y) - r_target(xW) - r_source(y)
```

Each density is a mean over 10 nearest neighbors. Source references use the
first 10,000 Albanian vectors. Final retrieval searches all 99,982 English
words. For a fixed query, r_target is constant and can be omitted when ranking.
Candidate densities are computed in blocks; no full reference-by-candidate
matrix is stored. A precomputed density is reused only for the same map and
candidate vocabulary when the spelling weight changes.

## Simple follow-up experiment

`scripts/improve_alignment.py` compares 16 validation settings:

- preprocessing: the existing L2 pipeline, or L2 normalization followed by
  subtraction of the language mean and a second L2 normalization;
- mapping: Procrustes or RCSLS;
- identical-spelling bonus: 0, 0.1, 0.2 or 0.4.

Mean centering uses the unlabeled retained vocabulary of each language.
It is applied to training rows, queries, candidates and references alike.
This is one normalization experiment, not an implementation of all VecMap steps.

The optional retrieval score is:

```text
score(x, y) = 2 cosine(xW, y) - r_source(y)
              + bonus * indicator(normalized_source == normalized_target)
```

The spelling rule sees only the query and candidate strings. It never checks
whether the identical candidate is in the gold answers. It can therefore help
shared names and hurt false friends. It does not reward approximate spellings,
identify Latin loanwords or change the test population. This simple auxiliary
signal is motivated by work on orthographic features [Riley and Gildea, 2018](https://aclanthology.org/P18-2062/);
it is not a reproduction of their full method.

Highest validation MRR selects one setting. Ties keep the first setting in
the fixed search order. The selected configuration is retrained on the full
training dictionary before evaluation. The model stores W, the centering flag,
the spelling weight and the retrieval sizes. `scripts.translate` applies the
same settings to user queries.

## Evaluation and uncertainty

For each query, the earliest accepted English translation determines rank R.
P@1 is the fraction with R = 1. P@5 is the fraction with R ≤ 5; it is a hit
rate, not the proportion of correct items among five suggestions. MRR averages
1/R. Exact ties use English vocabulary order for both metrics and printed output.

We report the 1,468 evaluable queries and a second denominator of all 1,500
original queries, counting exclusions as misses. The 32 exclusions have no
retained gold English target; their Albanian vectors are available.

Paired bootstrap intervals use 10,000 resamples of the same query indices for
both systems, seed 42 and percentile bounds at 2.5% and 97.5%. They describe
uncertainty conditional on these fitted models and this benchmark.

## Other experiments and limits

The supervision study uses nested Procrustes+cosine subsets of 1,000, 3,000,
5,000 and 6,838 pairs, with seeds 42, 7, 101 and 2026. A separate mutual-CSLS
self-learning trial replaces seed pairs with induced pairs. It lowered
validation MRR and is not part of the selected system.

The vocabulary cutoff was originally chosen partly using test coverage. The
follow-up was designed after the benchmark had been inspected, although its
new settings are selected using validation MRR. These are exploratory follow-up
results. A new external test would be needed for stronger generalization claims.
Static vectors do not resolve sentence context, and dictionary answers can omit
valid translations. Hybrid gains must be distinguished from gains in the
embedding geometry itself.

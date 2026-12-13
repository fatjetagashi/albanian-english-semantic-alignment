# Methodology

## 1. Objective

The task is Albanian-to-English bilingual lexicon induction. Given an Albanian
word, the system ranks English words so that valid translations appear near the
top. The monolingual fastText spaces were trained independently, so their vector
coordinates cannot be compared directly before alignment.

The project compares supervised orthogonal Procrustes with RCSLS, a mapping
objective designed around word retrieval. CSLS is used to rank candidates for
the selected model. A separate Procrustes+cosine experiment measures the effect
of training dictionary size.

## 2. Processing pipeline

```text
fastText sq/en vectors + MUSE dictionaries
                  |
         normalize and validate
                  |
       remove out-of-vocabulary pairs
                  |
       source-disjoint validation split
                  |
    Procrustes baseline -> RCSLS refinement
                  |
      CSLS over all English candidates
                  |
          P@1, P@5, and MRR
```

The official MUSE `0-5000` and `5000-6500` files remain the training and test
splits. The pipeline verifies zero exact-pair overlap and zero Albanian
source-query overlap after normalization. The RCSLS comparison further splits
training source words into an 80% fitting portion and a 20% validation portion.

## 3. Data preparation

### 3.1 Vocabulary selection

The official fastText text files are frequency ordered. The downloader streams
the first 100,000 rows for each language. This was selected empirically:
50,000 rows retained 94.73% of unique test queries, while 100,000 rows retained
97.87%. The latter leaves only 32 of 1,500 original test queries without any
in-vocabulary gold translation and avoids downloading the approximately 6.6 GB
complete English text file.

The cutoff decision consulted test vocabulary coverage. It therefore uses
information about the test dictionary at the data-design stage. Hyperparameters
and mapping selection use the source-disjoint validation set after this cutoff
is fixed. An external replication can fix its cutoff in advance and evaluate a
separate dictionary.

### 3.2 Token normalization

Each token is normalized with Unicode NFC and Unicode case folding. The first
occurrence is kept when multiple raw entries collapse to the same normalized
token. Whitespace-only and whitespace-containing vocabulary items are skipped
because the bilingual dictionary format represents one token per language.

Vectors are loaded as `float32` to halve memory use relative to `float64`.
Dictionary pairs are retained only if both the Albanian source and English
target occur in their respective embedding vocabularies. All exclusions are
reported as source-only, target-only, or both-missing counts.

### 3.3 Multiple translations

One Albanian query can have more than one valid English answer. Test pairs are
grouped by Albanian source word and every retained English translation is
treated as correct. This avoids incorrectly penalizing a prediction when it is
a valid alternative translation.

## 4. Alignment methods

### 4.1 Orthogonal Procrustes baseline

Let `X` and `Y` be row-aligned Albanian and English training matrices, with one
300-dimensional row per bilingual pair. Every row is L2-normalized. The
Procrustes mapping `W` minimizes squared reconstruction error subject to an
orthogonality constraint:

```text
minimize ||XW - Y||_F^2    subject to W^T W = I
```

The implementation computes the singular value decomposition `X^T Y = U S V^T`
and uses `W = U V^T`. Orthogonality approximately preserves distances and
angles in the Albanian embedding space. The measured Frobenius error
`||W^T W - I||_F` is 0.00000905. This normalized orthogonal formulation follows
Xing et al. [3]; MUSE also uses Procrustes-style supervised alignment [4], [5].

### 4.2 RCSLS mapping

RCSLS starts from the Procrustes solution and then optimizes a relaxed version
of the CSLS retrieval criterion [6]. For a bilingual pair `(x_i, y_i)`, the
loss rewards the gold pair and contrasts it with nearby target and source
vectors:

```text
L(W) = mean_i[
    -2 dot(x_i W, y_i)
    + mean_top_k_target dot(x_i W, y')
    + mean_top_k_source dot(x' W, y_i)
]
```

The mapping is unconstrained during this refinement, so it need not remain
orthogonal after initialization. The dot products operate on input rows that
were normalized before mapping. Mapped rows are normalized again for cosine
retrieval. Training neighborhoods use `k = 10` and the
first 10,000 frequency-ordered Albanian and English vectors. This
compute-conscious choice means the RCSLS loss does not use the full 100,000-row
frequency-limited vocabularies as negative pools.

Hyperparameters were selected using mean reciprocal rank on the source-disjoint
validation split: learning rates 1, 10, 25, and 50 were compared at iterations
10 and 20. The selected setting was learning rate 25 at iteration 10. RCSLS
was then retrained on all 6,838 retained training pairs. The official test set
was used for final retrieval evaluation after model selection. Its earlier
coverage use is described in Section 3.1.

## 5. Retrieval and evaluation

For a normalized Albanian query `x`, the aligned vector is `xW`. Cosine
similarity is kept as a baseline. The selected system uses cross-domain
similarity local scaling (CSLS):

```text
CSLS(x, y) = 2 cosine(xW, y) - r_target(xW) - r_source(y)
```

`r_target` and `r_source` are the mean cosine similarities to each vector's 10
nearest neighbors in the opposite language. The source reference pool contains
the first 10,000 frequency-ordered Albanian vectors. For final retrieval, every
one of the 99,982 retained English vectors is a candidate.

For queries with multiple gold translations, the rank of the highest-ranked
valid translation is used.

- Precision@1 is the fraction of queries with a gold translation at rank 1.
- Precision@5 is the fraction with a gold translation within ranks 1 through 5.
- Mean Reciprocal Rank is the mean of `1 / first_gold_rank` across queries.

The evaluator counts candidates above the best gold score and earlier candidates
with an equal score. Vocabulary order resolves exact ties for both displayed
suggestions and metrics. Query batches and partial sorting bound memory use.
CSLS candidate density is computed in target blocks over the source references.
The query's own density is constant across its candidates and can be omitted
when calculating ranks.

Paired percentile bootstrap intervals resample the same query indices for both
systems. Each of 10,000 draws recomputes the mean gain in P@1, P@5 and reciprocal
rank. The seed is 42 and the interval level is 95%. These intervals condition
on the fitted models and retained dictionary.

## 6. Training-size experiment

The supervision-size experiment uses the Procrustes+cosine baseline with 1,000,
3,000, 5,000, and all 6,838 retained bilingual pairs. The smaller sets are
nested random subsets created with NumPy seed 42; each smaller set is contained
in larger sets. The complete set preserves canonical dataset order.

The subset sampling is repeated with seeds 7, 101 and 2026. All sixteen
measurements are recorded in `results/training_size_seeds.csv`. This study varies
pair selection while holding the official test set fixed.

All configurations use the same embeddings, 1,468 test queries, 99,982 English
candidates, preprocessing, and retrieval method. Training size is therefore
the only experimental variable. These results describe the baseline and should
not be interpreted as a training-size study of RCSLS.

## 7. Component responsibilities

| Component | Responsibility |
|---|---|
| `src/text.py` | Unicode and case normalization |
| `src/embedding_loader.py` | validated, memory-conscious fastText loading |
| `src/dictionary_loader.py` | MUSE parsing, OOV filtering, and leakage checks |
| `src/preprocessing.py` | normalized training matrices and grouped gold answers |
| `src/alignment.py` | normalization, Procrustes mapping, and vector alignment |
| `src/rcsls.py` | supervised RCSLS objective, gradient, and optimization |
| `src/refinement.py` | mutual-CSLS pseudo-dictionary refinement experiment |
| `src/evaluation.py` | batched exact retrieval and P@1/P@5/MRR |
| `src/experiments.py` | deterministic nested training subsets and validation split |
| `src/uncertainty.py` | paired query bootstrap intervals |
| `scripts/reproduce.py` | complete experiments and input checksum manifest |
| `scripts/translate.py` | inference with the selected model and saved settings |
| `scripts/analyze_predictions.py` | query-level consistency and subgroup analysis |
| `scripts/procrustes_csls/` | Procrustes alignment, cosine/CSLS retrieval, and size ablation |
| `scripts/rcsls/` | validation-selected RCSLS and Procrustes comparison |
| `scripts/muse_self_learning/` | experimental pseudo-dictionary refinement |

## 8. Project contribution

The contribution is the reproducible Albanian-English experimental pipeline and
its measured engineering and evaluation decisions, not a new alignment
algorithm. It includes explicit Unicode handling, measured vocabulary
selection, train/test leakage checks, support for multiple translations, exact
full-vocabulary ranking, validation-based model selection, and versioned
experiment results. The code uses NumPy for the core alignment and retrieval
pipeline, with automated tests for normal and edge cases.

## 9. Limitations

- Static word vectors cannot distinguish context-dependent senses.
- Case folding removes distinctions carried only by capitalization.
- A single global mapping cannot represent every local relation between spaces.
- RCSLS training neighborhoods and CSLS source references use only the first
  10,000 frequency-ordered vectors; full-vocabulary RCSLS training remains
  untested.
- The RCSLS setting was selected on one validation split. The four-seed
  experiment repeats supervision sampling for Procrustes. Repeated RCSLS
  selection splits remain a separate question.
- The self-learning experiment reduced validation performance and was not used
  in the final model.
- The training-size ablation was run for Procrustes+cosine, not RCSLS.
- The 100,000-row vocabulary excludes infrequent words, although measured test
  query coverage is 97.87%.

## References

[1] P. Bojanowski, E. Grave, A. Joulin, and T. Mikolov, "Enriching Word
Vectors with Subword Information," *TACL*, vol. 5, pp. 135-146, 2017.
<https://aclanthology.org/Q17-1010/>

[2] T. Mikolov, Q. V. Le, and I. Sutskever, "Exploiting Similarities among
Languages for Machine Translation," arXiv:1309.4168, 2013.

[3] C. Xing, D. Wang, C. Liu, and Y. Lin, "Normalized Word Embedding and
Orthogonal Transform for Bilingual Word Translation," *NAACL-HLT*,
pp. 1006-1011, 2015. <https://aclanthology.org/N15-1104/>

[4] G. Lample, A. Conneau, M. Ranzato, L. Denoyer, and H. Jégou, "Word
Translation Without Parallel Data," *ICLR*, 2018.
<https://openreview.net/forum?id=H196sainb>

[5] Facebook Research, "MUSE: Multilingual Unsupervised or Supervised Word
Embeddings." <https://github.com/facebookresearch/MUSE>

[6] A. Joulin, P. Bojanowski, T. Mikolov, H. Jégou, and E. Grave, "Loss in
Translation: Learning Bilingual Word Mapping with a Retrieval Criterion," in
*Proceedings of EMNLP*, pp. 2979-2984, Brussels, Belgium, 2018.
<https://aclanthology.org/D18-1330/>

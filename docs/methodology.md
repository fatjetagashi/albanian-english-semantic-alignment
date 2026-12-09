# Methodology

## 1. Objective

The task is bilingual lexicon induction from Albanian to English. Given an
Albanian query word, the system must rank English words so that semantically
equivalent translations occur near the top. The two embedding spaces were
trained independently, so coordinates are not directly comparable before
alignment.

The implemented approach is a supervised linear baseline: learn an orthogonal
mapping from Albanian to English with a bilingual seed dictionary, then retrieve
English candidates by cosine similarity. This design is small enough to inspect
and reproduce while following established cross-lingual embedding methodology.

## 2. Processing pipeline

```text
fastText sq/en vectors + MUSE dictionaries
                  |
         normalize and validate
                  |
       remove out-of-vocabulary pairs
                  |
       create aligned training matrices
                  |
       learn orthogonal Procrustes map
                  |
       map Albanian test embeddings
                  |
    exact cosine retrieval over English
                  |
          P@1, P@5, and MRR
```

The official MUSE `0-5000` and `5000-6500` files remain the training and test
splits. The pipeline verifies that they have zero exact-pair overlap and zero
source-query overlap after normalization.

## 3. Data preparation

### 3.1 Vocabulary selection

The official fastText text files are frequency ordered. The downloader streams
only the first 100,000 rows for each language. This was selected empirically:
50,000 rows retained 94.73% of unique test queries, while 100,000 rows retained
97.87%. The latter leaves only 32 of 1,500 original test queries without any
in-vocabulary gold translation and avoids downloading the approximately 6.6 GB
complete English text file.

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
treated as correct. This avoids incorrectly penalizing a prediction when it is a
valid alternative translation.

## 4. Orthogonal alignment

Let `X` and `Y` be the row-aligned Albanian and English training matrices, with
one 300-dimensional row per bilingual pair. Every row is L2-normalized:

```text
x_normalized = x / ||x||_2
```

The mapping `W` minimizes the squared reconstruction error subject to an
orthogonality constraint:

```text
minimize ||XW - Y||_F^2    subject to W^T W = I
```

The implementation computes the singular value decomposition
`X^T Y = U S V^T` and uses `W = U V^T`. Orthogonality approximately preserves
distances and angles in the original Albanian embedding space. The measured
Frobenius error `||W^T W - I||_F` is 0.00000905.

This normalized orthogonal formulation follows Xing et al. [3]. MUSE also uses
Procrustes-style supervised alignment with bilingual dictionaries [2], [4].

## 5. Retrieval and evaluation

For a normalized Albanian query vector `x`, the aligned vector is `xW`. Every
normalized English candidate `y` receives the cosine score:

```text
score(x, y) = (xW) dot y
```

Candidates are ranked from highest to lowest score. For queries with multiple
gold translations, the rank of the highest-ranked valid translation is used.

- Precision@1 is the fraction of queries with a gold translation at rank 1.
- Precision@5 is the fraction with a gold translation within ranks 1 through 5.
- Mean Reciprocal Rank is the mean of `1 / first_gold_rank` across all queries.

The evaluator searches the complete retained English vocabulary rather than a
small candidate list. Similarities are computed in batches of 64 queries. The
exact gold rank is calculated by counting candidates whose score exceeds the
best gold score, so a full sort of nearly 100,000 values is unnecessary. Only
the five best scores use partial sorting.

## 6. Training-size experiment

To measure the effect of supervision, the same model is trained with 1,000,
3,000, 5,000, and all 6,838 retained bilingual pairs. The smaller sets are
nested random subsets created with NumPy seed 42: every smaller set is contained
in the larger sets. The complete set preserves canonical dataset order.

All configurations use the same embeddings, 1,468 test queries, 99,982 English
candidates, preprocessing, and retrieval method. Training size is therefore the
only experimental variable.

## 7. Component responsibilities

| Component | Responsibility |
|---|---|
| `src/text.py` | Unicode and case normalization |
| `src/embedding_loader.py` | validated, memory-conscious fastText loading |
| `src/dictionary_loader.py` | MUSE parsing, OOV filtering, and leakage checks |
| `src/preprocessing.py` | normalized training matrices and grouped gold answers |
| `src/alignment.py` | normalization, Procrustes mapping, and vector alignment |
| `src/evaluation.py` | batched exact retrieval and P@1/P@5/MRR |
| `src/experiments.py` | deterministic nested training subsets |
| `scripts/*.py` | reproducible end-to-end entry points |

## 8. Original contribution

The project contribution is a compact, tested, and reproducible Albanian-English
pipeline built directly around the available official resources. It includes
explicit Unicode decisions, measured vocabulary-size selection, leakage checks,
support for multiple valid translations, exact full-vocabulary evaluation, and
a controlled supervision-size experiment. These engineering and experimental
decisions are project-specific even though the core alignment method is based on
established research.

## 9. Limitations

- The model represents static word types and cannot distinguish senses from
  sentence context.
- Case folding removes distinctions carried only by capitalization.
- A single global orthogonal map assumes the two monolingual spaces have similar
  geometry.
- Plain nearest-neighbor retrieval can be affected by hubness; CSLS is a
  possible future comparison.
- The 100,000-row vocabulary excludes infrequent words, although measured test
  coverage remains 97.87%.

## References

[1] P. Bojanowski, E. Grave, A. Joulin, and T. Mikolov, "Enriching Word
Vectors with Subword Information," *TACL*, vol. 5, pp. 135-146, 2017.
<https://aclanthology.org/Q17-1010/>

[2] G. Lample, A. Conneau, M. Ranzato, L. Denoyer, and H. Jegou, "Word
Translation Without Parallel Data," *ICLR*, 2018.
<https://openreview.net/forum?id=H196sainb>

[3] C. Xing, D. Wang, C. Liu, and Y. Lin, "Normalized Word Embedding and
Orthogonal Transform for Bilingual Word Translation," *NAACL-HLT*,
pp. 1006-1011, 2015. <https://aclanthology.org/N15-1104/>

[4] Facebook Research, "MUSE: Multilingual Unsupervised or Supervised Word
Embeddings." <https://github.com/facebookresearch/MUSE>

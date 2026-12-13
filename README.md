# Cross-Lingual Word Embeddings for Albanian-English Semantic Alignment

This repository contains an academic Natural Language Processing project that
aligns independently trained Albanian and English word embeddings. It compares
a supervised orthogonal Procrustes baseline with a supervised RCSLS mapping and
uses CSLS to retrieve English translations.

## Academic context

| Field | Details |
|---|---|
| University | University of Prishtina "Hasan Prishtina" |
| Faculty | Faculty of Electrical and Computer Engineering |
| Study program | Computer and Software Engineering |
| Study level | Master, Semester III |
| Course | Natural Language Processing (NLP), academic year 2026/27 |
| Instructor | Prof. Asst. Dr. Mërgim H. Hoti, MSc. Blend Berisha |
| Student contributors | Diellza Pervetica, Fatjeta Gashi |
| Project topic | Cross-Lingual Word Embeddings for Albanian-English Semantic Alignment |

## Project objective

The project studies bilingual lexicon induction: given a word in Albanian, find
its English translation by mapping independently trained monolingual word
embeddings into a shared space. The experiment compares a supervised
orthogonal Procrustes baseline with RCSLS, and compares cosine retrieval with
Cross-domain Similarity Local Scaling (CSLS).

The central question is whether RCSLS training and CSLS retrieval improve
Albanian-to-English word retrieval over the Procrustes baseline when both
methods use the same pretrained fastText vectors and held-out MUSE queries.

## Main result

RCSLS with CSLS retrieval was selected by validation MRR before final test
evaluation. It was trained with 6,838 in-vocabulary Albanian-English pairs and
evaluated on 1,468 unseen Albanian queries against all 99,982 retained English
candidates.

| Test method | Precision@1 | Precision@5 | MRR |
|---|---:|---:|---:|
| Procrustes + cosine | 38.15% | 59.95% | 48.26% |
| Procrustes + CSLS | 41.62% | 63.83% | 52.20% |
| **RCSLS + CSLS** | **44.28%** | **64.44%** | **53.58%** |

The RCSLS training neighborhoods use the first 10,000 frequency-ordered vectors
in each language; final retrieval still searches the full retained English
vocabulary. Full results, validation comparisons, and limitations are in
[docs/results.md](docs/results.md).

The paired P@1 gain is 2.66 percentage points, with a 95% query-bootstrap
interval of 1.02–4.22 points. Counting excluded queries as misses gives 43.33%
P@1 on the original 1,500 test words.

On paired test queries, MRR increases by 1.38 points [0.35, 2.40]. The P@5
gain is 0.61 points [-0.68, 1.91]; this interval includes zero, so the test
sample does not show a clear P@5 improvement. These intervals compare the
methods on the same test queries; they do not measure performance on every
Albanian word.

## Evaluation design

The MUSE training dictionary is split by Albanian source word: 80% is used to
fit each validation candidate and 20% is held out for model selection. This
produces 5,476 validation training pairs and 987 validation queries. The final
RCSLS configuration is selected by validation MRR, then retrained on all 6,838
retained training pairs. The official test split is used for the final
comparison of the selected system and baselines.

| Choice | Setting |
|---|---|
| Random seed | 42 |
| Validation split | 20%, grouped by Albanian source word |
| RCSLS learning rates checked | 1, 10, 25, 50 |
| RCSLS checkpoints checked | 10 and 20 iterations |
| Selected RCSLS setting | learning rate 25, 10 iterations |
| RCSLS training neighborhood | 10,000 frequency-ordered vectors per language |
| Final retrieval | CSLS with 10 neighbors over 99,982 English candidates |

The selection and test counts, candidate settings, and bootstrap results are
recorded in [results/rcsls_comparison.json](results/rcsls_comparison.json).
Per-query rankings used for the paired comparison are in
[results/rcsls_comparison_queries.csv](results/rcsls_comparison_queries.csv).

## Final report

The IEEE report is available in editable Word and PDF forms:

- [IEEE-style report (PDF)](docs/report/Cross_Lingual_Embeddings_Albanian_English_IEEE.pdf)
- [Editable Word source (DOCX)](docs/report/Cross_Lingual_Embeddings_Albanian_English_IEEE.docx)

The A4 report uses a two-column IEEE layout and includes 25 references. The
Word copy is the editable source; the PDF is the final export.

## Dataset

The project uses official frequency-ordered fastText Wikipedia vectors and the
official MUSE Albanian-English train/test dictionaries.

| Resource | Objects used | Attributes per object | Local size | Source |
|---|---:|---:|---:|---|
| Albanian fastText subset | 100,000 raw rows; 99,863 normalized tokens | token + 300 vector values | 262,007,573 bytes | [fastText `wiki.sq.vec`](https://dl.fbaipublicfiles.com/fasttext/vectors-wiki/wiki.sq.vec) |
| English fastText subset | 100,000 raw rows; 99,982 normalized tokens | token + 300 vector values | 261,485,723 bytes | [fastText `wiki.en.vec`](https://dl.fbaipublicfiles.com/fasttext/vectors-wiki/wiki.en.vec) |
| MUSE training dictionary | 6,944 unique pairs; 6,838 retained | Albanian token + English token | 106,946 bytes | [MUSE train split](https://dl.fbaipublicfiles.com/arrival/dictionaries/sq-en.0-5000.txt) |
| MUSE test dictionary | 1,931 unique pairs; 1,890 retained | Albanian token + English token | 31,420 bytes | [MUSE test split](https://dl.fbaipublicfiles.com/arrival/dictionaries/sq-en.5000-6500.txt) |

The filenames `0-5000` and `5000-6500` refer to source-word frequency bands,
not literal row counts. Multiple English translations may exist for one
Albanian word. After grouping them, the test split contains 1,468 retained
source queries. Exact train/test pair overlap and source-query overlap are both
zero.

The first 100,000 vectors per language were selected after measuring both
50,000 and 100,000 rows. The larger subset provides 97.87% test-query coverage,
while avoiding the complete English text file of approximately 6.6 GB. This
cutoff decision used coverage measured on the official test dictionary, so the
test data influenced dataset design. This is a methodological limitation and
the measured scores should be interpreted with that in mind. Model
hyperparameters were selected separately using the validation split.

Of the 1,500 original test source words, 32 are outside the retained Albanian
vocabulary. The reported retrieval metrics use the 1,468 queries with source
vectors. When the 32 out-of-vocabulary queries are counted as misses, P@1 is
43.33% and P@5 is 63.07% over all 1,500 original words. More dataset details
are recorded in [data/README.md](data/README.md).

## Repository structure

```text
data/       dataset source documentation
docs/       methodology, results, and the final report
results/    reviewed, versioned experiment summaries
scripts/    data preparation and algorithm entry points
  procrustes_csls/       Procrustes baseline and cosine/CSLS retrieval
  rcsls/                supervised RCSLS comparison
  muse_self_learning/    experimental pseudo-dictionary refinement
src/        reusable loading, alignment, evaluation, and experiment modules
tests/      automated unit and edge-case tests
```

The raw and processed datasets and trained model stay in local folders
excluded by `.gitignore`. The reviewed experiment summary and paired query
rankings are versioned in `results/`, so the reported metrics can be checked
without committing the large fastText vectors.

## Installation

The recorded final reproduction used Python 3.13.14 and NumPy 2.2.5 on Windows 11.
For closest reproduction, use Python 3.13 and install the requirements from
this repository. From PowerShell:

```powershell
git clone https://github.com/fatjetagashi/albanian-english-semantic-alignment.git
cd albanian-english-semantic-alignment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

The application requires only NumPy. The development requirements also install
pytest for verification and Matplotlib for the scientific figures.

## Reproduce the project

Run the commands from the repository root.

Reproduce all comparisons, the four-seed supervision study, source checksums and
paired-query analysis with one command.

```powershell
python -m scripts.reproduce
```

With the four source files already present in `data/raw/`, run:

```powershell
python -m scripts.reproduce --skip-download
```

The full run includes model comparisons, uncertainty analysis, and the
four-seed training-size study; it took about six minutes in the recorded
environment. It writes reviewed CSV and JSON outputs into `results/`,
regenerates files under `results/generated/`, and saves the selected mapping
and retrieval settings in `models/selected_model.npz`. Generated model and
intermediate files are ignored by Git. Use the generated prediction file only
after a full reproduction run; the versioned paired rankings in
`results/rcsls_comparison_queries.csv` are the canonical query-level results.

To check the reproduced project and try the translation command:

```powershell
python -m pytest -q
python -m scripts.translate aeroport acidi mishi
```

The translation command requires `models/selected_model.npz`, which the full
reproduction run creates. If the model is absent, rerun the reproduction
command before using the translator.

The individual steps are also available.

1. Download the MUSE dictionaries and stream the first 100,000 fastText vectors
   for each language:

   ```powershell
   python -m scripts.download_data --include-embeddings
   ```

2. Validate coverage and prepare normalized training/test artifacts:

   ```powershell
   python -m scripts.inspect_data
   python -m scripts.prepare_data
   ```

3. Reproduce the Procrustes cosine baseline:

   ```powershell
   python -m scripts.procrustes_csls.run_alignment --retrieval-metric cosine
   ```

4. Compare Procrustes+CSLS with RCSLS+CSLS and select RCSLS settings on
   validation MRR:

   ```powershell
   python -m scripts.rcsls.compare_rcsls
   ```

5. Reproduce the separate Procrustes+cosine training-size comparison with seed
   42:

   ```powershell
   python -m scripts.procrustes_csls.compare_training_sizes
   ```

6. Run all automated tests:

   ```powershell
   python -m pytest -q
   ```

Use the fitted model to retrieve real English candidates.

```powershell
python -m scripts.translate aeroport acidi mishi
```

The lookup accepts words with Unicode normalization and case folding. It
reports a missing Albanian vector explicitly. Its top-five suggestions use the
same candidate vocabulary, tie order and CSLS settings as the saved model.

Regenerate the two report figures from the reviewed results with
`python -m scripts.plot_results`.

## Method summary

The pipeline applies Unicode NFC normalization and case folding, filters
out-of-vocabulary dictionary pairs, and L2-normalizes vectors. The Procrustes
baseline learns an orthogonal map with singular value decomposition. RCSLS
refines that initialization with a retrieval-based objective; its selected
training uses a 10,000-vector neighborhood pool per language. Final evaluation
uses CSLS over all 99,982 retained English words. The training-size study is a
separate Procrustes+cosine ablation.

The mathematical definitions, implementation decisions, and limitations are
documented in [docs/methodology.md](docs/methodology.md).

### Interpretation and limitations

- Evaluation covers dictionary words represented in the selected 100,000-row
  embedding subsets; it does not measure translation quality for every
  Albanian word or sentence-level translation.
- The vocabulary cutoff was informed partly by test-query coverage. This
  limitation is disclosed here and in the methodology and results documents.
- The confidence interval for the P@5 difference includes zero. The results
  support gains in P@1 and MRR for this test set, but do not establish a clear
  P@5 gain.
- The MUSE dictionary is a benchmark lexicon. Domain coverage, spelling
  variants, and words with multiple valid translations can affect scores.

For a stricter follow-up experiment, choose the vocabulary cutoff using only
training or validation information and evaluate once on an independent test
set. Do not tune the current cutoff or model settings against the reported test
scores.

## Testing and verification

The test suite covers vector normalization, orthogonal mapping, the RCSLS
objective and gradient, dictionary and embedding parsing, out-of-vocabulary
filtering, multiple valid translations, retrieval metrics, invalid inputs, and
reproducible nested training subsets. Additional regressions cover tied scores,
truncated vector files and paired bootstrap intervals. The current suite has 49
tests. Run `python -m pytest -q` from the repository root to verify it.

## References

[1] P. Bojanowski, E. Grave, A. Joulin, and T. Mikolov, "Enriching Word
Vectors with Subword Information," *Transactions of the Association for
Computational Linguistics*, vol. 5, pp. 135-146, 2017.
[doi:10.1162/tacl_a_00051](https://aclanthology.org/Q17-1010/)

[2] G. Lample, A. Conneau, M. Ranzato, L. Denoyer, and H. Jegou, "Word
Translation Without Parallel Data," in *International Conference on Learning
Representations*, 2018. [OpenReview](https://openreview.net/forum?id=H196sainb)

[3] C. Xing, D. Wang, C. Liu, and Y. Lin, "Normalized Word Embedding and
Orthogonal Transform for Bilingual Word Translation," in *Proceedings of
NAACL-HLT*, pp. 1006-1011, 2015.
[doi:10.3115/v1/N15-1104](https://aclanthology.org/N15-1104/)

[4] Facebook Research, "MUSE: Multilingual Unsupervised or Supervised Word
Embeddings." [GitHub repository](https://github.com/facebookresearch/MUSE)

[5] A. Joulin, P. Bojanowski, T. Mikolov, H. Jégou, and E. Grave, "Loss in
Translation: Learning Bilingual Word Mapping with a Retrieval Criterion," in
*Proceedings of EMNLP*, pp. 2979-2984, 2018.
[ACL Anthology](https://aclanthology.org/D18-1330/)

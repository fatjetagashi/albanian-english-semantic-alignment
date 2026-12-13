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
| Instructor | Prof. Asst. Dr. Mërgim H. Hoti |
| Student contributors | Fatjeta Gashi and Diellza Pervetica |
| Project topic | Cross-Lingual Word Embeddings for Albanian-English Semantic Alignment |

## Main result

RCSLS with CSLS retrieval was selected by validation MRR before final test
evaluation. It was trained with 6,838 in-vocabulary Albanian-English pairs and
evaluated on 1,468 unseen Albanian queries against all 99,982 retained English
candidates.

| Test method | Precision@1 | Precision@5 | MRR |
|---|---:|---:|---:|
| Procrustes + cosine | 38.15% | 59.95% | 48.26% |
| Procrustes + CSLS | 41.62% | 63.83% | 52.20% |
| **RCSLS + CSLS** | **44.28%** | **64.44%** | **53.61%** |

The RCSLS training neighborhoods use the first 10,000 frequency-ordered vectors
in each language; final retrieval still searches the full retained English
vocabulary. Full results, validation comparisons, and limitations are in
[docs/results.md](docs/results.md).

The paired P@1 gain is 2.66 percentage points, with a 95% query-bootstrap
interval of 1.02–4.22 points. The P@5 gain interval spans zero. Counting excluded
queries as misses gives 43.33% P@1 on the original 1,500 test words.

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
while avoiding the complete English text file of approximately 6.6 GB. More
dataset details are recorded in [data/README.md](data/README.md).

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

The raw and processed datasets and the trained model stay in local folders
excluded by `.gitignore`. The paired query predictions are versioned alongside
the metrics so that error analysis can be reproduced directly.

## Installation

The final experiments use Python 3.13.3 and NumPy 2.2.5. From PowerShell:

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

With the four source files already present in `data/raw/`, use
`python -m scripts.reproduce --skip-download`.
The command writes the reviewed CSV and JSON outputs into `results/`.
It also saves the selected mapping and its retrieval settings in
`models/selected_model.npz`.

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

## Submission rule

The course deadline is 13 December 2026 at 23:59:59. According to the course
instructions, no commit may be added after submission until the corresponding
project defense is complete.

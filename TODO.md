# Project Tasks

## Data Preparation

- [x] Download frequency-limited pretrained fastText embeddings for Albanian and English.
- [x] Add the official MUSE Albanian-English bilingual dictionary.
- [x] Preserve and validate the official training and test splits.
- [x] Document the source, size, and format of each dataset.

## Preprocessing

- [x] Normalize words with Unicode NFC and case folding.
- [x] Filter dictionary entries missing from the embedding vocabularies and report coverage.
- [x] Normalize embedding vectors before alignment.

## Semantic Alignment

- [x] Load and validate real Albanian and English fastText vectors.
- [x] Learn an orthogonal mapping from Albanian to English embeddings.
- [x] Retrieve the closest English words using cosine similarity.

## Evaluation

- [x] Measure Precision@1 and Precision@5.
- [x] Measure Mean Reciprocal Rank (MRR).
- [x] Compare results for different training dictionary sizes.
- [x] Save experiment results in a reproducible format.

## Quality and Documentation

- [x] Add automated tests for preprocessing and alignment.
- [x] Add installation and execution instructions.
- [x] Document the final methodology and results.


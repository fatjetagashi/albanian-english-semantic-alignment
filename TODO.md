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
- [ ] Learn an orthogonal mapping from Albanian to English embeddings.
- [ ] Retrieve the closest English words using cosine similarity.

## Evaluation

- [ ] Measure Precision@1 and Precision@5.
- [ ] Measure Mean Reciprocal Rank (MRR).
- [ ] Compare results for different training dictionary sizes.
- [ ] Save experiment results in a reproducible format.

## Quality and Documentation

- [ ] Add automated tests for preprocessing and alignment.
- [ ] Add installation and execution instructions.
- [ ] Document the final methodology and results.


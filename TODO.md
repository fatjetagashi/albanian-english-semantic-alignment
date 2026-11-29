# Project Tasks

## Data Preparation

- [ ] Download pretrained fastText embeddings for Albanian and English.
- [ ] Add a bilingual Albanian-English training dictionary.
- [ ] Separate the bilingual dictionary into training and test sets.
- [ ] Document the source, size, and format of each dataset.

## Preprocessing

- [ ] Normalize words to lowercase and Unicode NFC format.
- [ ] Remove dictionary entries missing from the embedding vocabularies.
- [ ] Normalize embedding vectors before alignment.

## Semantic Alignment

- [ ] Load real Albanian and English fastText vectors.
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


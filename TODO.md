# Project Tasks

## Data Preparation

- [x] Download frequency-limited pretrained fastText embeddings for Albanian and English.
- [x] Add the official MUSE Albanian-English bilingual dictionary.
- [x] Preserve and validate the official training and test splits.
- [x] Document dataset sources, sizes, coverage, and formats.

## Preprocessing

- [x] Normalize words with Unicode NFC and case folding.
- [x] Filter dictionary entries missing from the embedding vocabularies and report coverage.
- [x] Normalize embedding vectors before alignment.
- [x] Check pair overlap and Albanian source-word overlap across splits.
- [x] Reject incomplete fastText downloads.

## Semantic Alignment

- [x] Load and validate real Albanian and English fastText vectors.
- [x] Learn an orthogonal Procrustes mapping as the transparent baseline.
- [x] Compare cosine and CSLS retrieval over the retained English vocabulary.
- [x] Implement and evaluate a supervised RCSLS mapping initialized by Procrustes.
- [x] Test mutual-CSLS pseudo-dictionary refinement and keep it out of the final model after validation results declined.

## Evaluation

- [x] Measure Precision@1, Precision@5, and Mean Reciprocal Rank.
- [x] Select RCSLS hyperparameters by source-disjoint validation MRR.
- [x] Compare Procrustes+cosine, Procrustes+CSLS, and RCSLS+CSLS on held-out data.
- [x] Compare results for different training dictionary sizes.
- [x] Save experiment results in machine-readable JSON and CSV files.

## Quality and Documentation

- [x] Add automated tests for preprocessing, alignment, retrieval, and edge cases.
- [x] Add installation and reproduction instructions.
- [x] Document the final methodology, results, limitations, and references.
- [x] Update and render the editable IEEE report and PDF.
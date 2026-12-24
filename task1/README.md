# Task 1 — Chess Player Elo Prediction

## Approach
1. Audit the provided training and test CSVs.
2. Parse numeric Elo targets and treat invalid sentinel/out-of-range values as missing.
3. Deduplicate training rows by `game_id`.
4. Extract metadata and notation-derived features from SAN/UCI move strings, including time-control fields, move counts, captures, checks, castling, promotions, piece-move counts, and short opening prefixes.
5. Train separate LightGBM regressors for White and Black Elo.
6. Validate with a fixed 18% holdout split (random seed 42), reporting MAE separately for each target.
7. Refit on all valid training labels and create `submission.csv` in the exact `sample_submission.csv` order.

## Validation snapshot
On the fixed local holdout split, the current feature/model setup achieved approximately:
- White MAE: 200.24
- Black MAE: 200.40

These are local validation results, not the hidden Kaggle score.

## Data and compliance
Only the supplied `train.csv`, `test.csv`, and `sample_submission.csv` are used. No external chess-platform rating lookup, PGN database lookup, runtime chess engine, or pre-trained rating predictor is used.

## Reproduction
Run `solution.ipynb` from a directory containing the three supplied CSV files. It writes `submission.csv` to the working directory.

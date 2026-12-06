# LSTM results

Code: `src/model.py` (network), `src/train.py` (one experiment), `src/evaluate_model.py` (one-time test scoring). Scoring uses the same `src/evaluation.py`, windows, mask and kW conversion as the baselines, so the numbers are directly comparable (`reports/baseline_results.md`).

## The model

One model serves all 12 feeders.

- **Feeder embedding:** each feeder ID becomes a small learned vector (8 numbers) that tells the model "this is F06".
- **Encoder (LSTM):** reads the 168 past hours (10 features) plus the embedding and summarises them into a memory.
- **Decoder (LSTM):** starts from that memory and steps through the 24 target hours. At each hour it receives:
  - the known-future inputs (temperature, hour, weekday, weekend, holiday)
  - the load at the same hour yesterday and last week (taken from the past window)
  - the embedding
- **Direct output:** it outputs all 24 hours in one pass. Its own predictions are never fed back in.
- **Loss:** mean absolute error on load ÷ rated_kw, weighted by rated_kw, so the loss matches WAPE in kW. **Outage target hours are masked out** (y_mask).
- **Training:**
  - Adam optimiser, batch 64, gradient clipping at 1.0
  - early stopping on validation loss (best epoch kept)
  - fixed seed 42, 4 CPU threads

## Experiments (validation only)

| Run | Cell | Hidden | Layers | Dropout | LR | Train windows | Weights | Best / run epochs | **Val WAPE** | Val holiday | Val F06 | Minutes* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lstm_h64_l1 (start) | LSTM | 64 | 1 | 0.1 | 0.001 | 5,376 | 42,913 | 79 / 80 | 3.354% | 3.45% | 2.73% | 6.6 |
| lstm_h64_l1_long | LSTM | 64 | 1 | 0.1 | 0.001 | 5,376 | 42,913 | 81 / 96 | 3.345% | 3.47% | 2.72% | 10.8 |
| lstm_h64_l1_lr3e-3 | LSTM | 64 | 1 | 0.1 | 0.003 | 5,376 | 42,913 | 36 / 51 | 3.367% | 3.51% | 2.57% | 6.2 |
| lstm_h128_l1 | LSTM | 128 | 1 | 0.1 | 0.003 | 5,376 | 151,265 | 54 / 69 | 3.335% | 3.72% | 2.56% | 30.9 |
| lstm_h64_l2 | LSTM | 64 | 2 | 0.2 | 0.003 | 5,376 | 109,473 | 36 / 51 | 3.372% | 3.49% | 2.63% | 15.2 |
| gru_h64_l1 | GRU | 64 | 1 | 0.1 | 0.003 | 5,376 | 32,225 | 47 / 62 | 3.411% | 4.17% | 2.65% | 19.6 |
| **lstm_h64_l1_stride6** | LSTM | 64 | 1 | 0.1 | 0.003 | **21,465** | 42,913 | 36 / 46 | **3.331%** | **3.11%** | 2.64% | 21.2 |

\*Wall-clock time. Only the first run had the CPU to itself; the others ran two at a time, which made each roughly 2–2.5× slower than alone.

What the experiments show:

- **Learning rate 0.003** reaches the same quality as 0.001 in less than half the epochs.
- **Bigger or deeper models** (hidden 128, 2 layers) cost 3× more weights and time for no real gain.
- **GRU** is slightly worse than LSTM.
- **More training windows** (one every 6 hours instead of at midnight only, training only) gave the best validation WAPE and clearly the best holiday score.
- The spread across all seven runs is small (3.33–3.41%): the architecture choice matters much less than having the model at all.
- No run overfitted: training and validation loss fall together and level off (`reports/figures/07_lstm_training_curve.png`).

**Chosen by validation WAPE: `lstm_h64_l1_stride6`.** It was then scored on test **once**.

## Test results: same table as the baselines

| Model | Validation WAPE | **Test WAPE** | Test MAE (kW) | Test RMSE (kW) |
|---|---|---|---|---|
| Same hour yesterday | 11.15% | 10.64% | 7.10 | 13.15 |
| Same hour last week | 7.57% | 6.54% | 4.36 | 9.17 |
| Ridge | 4.73% | 4.56% | 3.05 | 4.58 |
| **LSTM** | **3.33%** | **3.39%** | **2.26** | **3.46** |

**Holidays vs normal days (WAPE)**

| Split | Day type | Yesterday | Last week | Ridge | **LSTM** |
|---|---|---|---|---|---|
| Validation | Holiday (2 days) | 83.8% | 82.7% | 19.4% | **3.1%** |
| Validation | Normal | 10.2% | 6.6% | 4.5% | **3.3%** |
| Test | Holiday (2 days) | 82.4% | 68.1% | 16.0% | **3.2%** |
| Test | Normal | 9.7% | 5.7% | 4.4% | **3.4%** |

**Per feeder (test WAPE)**

| Model | F01 | F02 | F03 | F04 | F05 | F06 | F07 | F08 | F09 | F10 | F11 | F12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Last week | 5.5 | 8.7 | 6.2 | 7.3 | 5.1 | 3.7 | 6.1 | 6.8 | 6.7 | 6.8 | 6.1 | 6.4 |
| Ridge | 4.3 | 5.7 | 3.9 | 5.9 | 4.5 | 5.7 | 4.5 | 4.4 | 4.4 | 4.8 | 3.8 | 4.2 |
| **LSTM** | **3.2** | **4.6** | **3.3** | **4.3** | **3.2** | **2.6** | **2.5** | **3.4** | **3.3** | **3.5** | **2.8** | **3.1** |

**By hour of day (test WAPE):** the LSTM ranges from 2.9% (20:00) to 3.8% (night and early morning, 01:00–06:00). Ridge ranges from 4.0% to 5.6%. The LSTM is better than Ridge at **every hour**. Full table: `reports/results/by_hour.csv`.

## Does the LSTM beat Ridge?

**Yes, clearly.**

- Test WAPE drops from **4.56% to 3.39%**: 1.17 points lower, about **26% less error**. MAE drops from 3.05 to 2.26 kW, and RMSE from 4.58 to 3.46 kW.

**Is it big enough to matter?** Yes, for four reasons:

- It is **consistent:** better on all 12 feeders, at all 24 hours, and on both validation and test.
- It is **much larger than the noise between settings:** the seven runs differ by at most 0.08 points; the gap to Ridge is 1.17 points.
- **Validation and test agree** (3.33% vs 3.39%), so the choice of setting did not overfit validation.
- The **biggest gains are where Ridge was weakest:** holidays and F06.

**F06** (the Hills feeder with the unusual evening-peak shape) improved the most:

- test WAPE: Ridge **5.7%** → LSTM **2.6%**, also better than copying last week (3.7%)
- validation: 6.4% → 2.6%

Ridge used one shared daily shape for every feeder; the feeder embedding lets the LSTM learn F06's own shape.

**Holidays** drop from 16–19% (Ridge) to about 3%. That is a big improvement, but it rests on only **2 holiday days per split** (24 windows), so the exact number is uncertain.

## Caveats

- **Actual weather is used as input** for the target hours. In real use it would be a forecast, so errors will be somewhat higher. If the LSTM leans on temperature more than Ridge does, part of its advantage could shrink. This should be tested with noisy temperature before the review.
- **One seed per setting.** The ranking between settings (all within 0.08 points) is not reliable; the gap to Ridge is.
- Only one train/validation/test split so far (no rolling-origin check yet).
- The data is synthetic (`data/DATA_CARD.md`); the holiday effect is probably simpler than in real life, which helps the model.

## Where the model is saved (outside git)

- **Chosen model:** `services/forecast/models/lstm_h64_l1_stride6/`
  - `model.pt` (weights, 175 KB)
  - `config.json` (settings)
  - `scaler.json` (copy of the scaler)
  - `history.csv` and `training_curve.png`
- **All experiments:** the other six runs are in `services/forecast/models/<run name>/`.
- **MLflow:** every run is also logged in experiment `gridsense-forecast` (`services/forecast/mlflow.db`, artifacts in `services/forecast/mlruns/`).
- `models/`, `mlflow.db` and `mlruns/` are git-ignored. To look at the runs: `mlflow ui --backend-store-uri sqlite:///mlflow.db` from `services/forecast`.

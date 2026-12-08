# Model gate demo (8 Dec 2026)

A real run of the model gate and the release path (register → gate → promote → rollback), as the brief asks ("rollback demonstrated"). The gate itself is described in `MODEL_CARD.md` section 12 and `gate.toml`.

## Setup: a copy, never the real registry

- **The copy:** the real MLflow store (`services/forecast/mlflow.db`) was copied with SQLite's backup function, opened read-only, to a demo folder **outside git**. `MLFLOW_TRACKING_URI` pointed at that copy for the whole run.
- **Artifacts:** in the copy only, the experiment's artifact folder was pointed at the demo folder. New demo runs therefore wrote nothing into `services/forecast/mlruns/`.
- **Training without touching the real store:** `src/train.py` and `src/package_models.py` always log to the real `mlflow.db`, and `package_models.py --full` writes `models/lstm-v1-full/`. So a small driver script in the demo folder (not in git):
  - repeated `package_models.train_full` exactly (same data, windows, `train_lstm` and 36 epochs), but saved to the demo folder and logged to the copy;
  - then called the service's own registry commands (`python -m app.registry ...`) against the copy.
- **Checked at the end:**
  - the real `mlflow.db` is byte-for-byte unchanged: the same SHA-256 before and after (`0effdb62…d6b7a1`), last modified before the demo started;
  - `gate.toml` and `models/lstm-v1-full/` are unchanged;
  - no file was written to `mlruns/`.

## 1. Starting point (demo copy)

```
python -m app.registry status
  v1   lstm-v1          aliases=-
  v2   lstm-v1-full     aliases=champion   (one-time setup, not gated)
```

- No challenger alias.
- Gate: delta = 0.02, holdout 2 Sep to 29 Sep 2024 (India dates), holdout id `holdout-2024-09-02_2024-09-29@e449de9885bd`.
- Champion reference WAPE: **3.3719%** (lstm-v1 on the holdout). A challenger must reach **≤ 3.3045%** (`(1 − 0.02) × 3.3719`) and also beat Ridge.

## 2. Challenger 1: same recipe, seed 7 instead of 42

```
<driver> train-full lstm-v1-seed7 --seed 7                 # all data, 36 epochs: 21.5 min
python -m app.registry register --run-name lstm-v1-seed7   # -> v3
python -m app.registry train-holdback --version 3 --out <demo>/models/holdback-v3   # 22.7 min
python -m app.registry gate --version 3 --holdback <demo>/models/holdback-v3        # 0.4 min
```

Result: **GATE FAIL** (exit status 1). Only the WAPE margin failed:

| Check | Result | Detail |
|---|---|---|
| holdout | ok | scored on `holdout-2024-09-02_2024-09-29`, same holdout id |
| **vs_champion** | **FAIL** | **3.360% vs champion 3.372%: needs ≤ 3.304%** |
| beats_ridge | ok | 3.360% vs Ridge 4.671% |
| forecast_shape, no_missing_values, no_negative_values | ok | 336 forecasts × 24 h, 0 missing, 0 negative |
| edge_cases | ok | first window after the gap 1×24, Diwali 11×24, hottest day 12×24 |
| speed_budget | ok | 8.7 ms (budget 50 ms) |
| size_budget | ok | 0.18 MB (budget 5 MB) |
| recorded_in_mlflow | ok | training run, data version and code commit recorded |

**What this means:** a new seed was 0.4% better than the champion. That is inside the seed-to-seed noise the 2% margin is there to ignore. The gate did its job: it refused a model that was not clearly better.

## 3. Challenger 2: hidden size 128 (stopped)

- **What was tried:** the same recipe with hidden size 128, from the earlier tuning run `lstm_h128_l1`.
- **Why it was stopped:** after about 65 minutes its full-data training had not finished; hidden 128 has 3.5× the weights of the chosen model. It was stopped for time.
- **Left behind:** nothing was saved, logged or registered.
- **Result:** none. **It was not gated.**

## 4. Deliberately weak challenger: not run

Planned as a 1-epoch model that must fail the gate. **Not run, for time.**

The refusal of a failed model is still shown below (step 5A) with challenger 1. The gate's checks against weak models (wrong shape, missing or negative values, worse WAPE, worse than Ridge, too slow, too big) are covered by the 27 tests in `tests/test_gate.py`.

## 5. Promote and rollback

**No real challenger passed**, so nothing was really promoted. The release mechanics were shown with challenger 1 (v3) on the demo copy. In step B, a demo-only copy of `gate.toml` was used with **delta = 0.0** and every other number unchanged; it is labelled in the log as **"MECHANICS DEMO, NOT A REAL PROMOTION"**. The real `gate.toml` was never edited.

**A. The real gate refuses the failed version:**

```
python -m app.registry promote --version 3
refused: version 3 has not passed the gate (gate result: fail); run the gate first     (exit status 1)
```

**B. Mechanics demo only: re-gate v3 with delta = 0.0.**
- Result: GATE PASS. The limit becomes 3.372%; v3 scores 3.360%, and every other check is ok.
- On the demo copy, v3 is now tagged `gate.result = pass` with `gate.delta = 0`, so the record shows which rule it passed.

**C. Mechanics demo only: promote:**

```
python -m app.registry promote --version 3
champion: v2 -> v3 (lstm-v1-seed7)
```

**D. The service on the demo registry** (`FORECAST_MODEL_SOURCE=registry`, restarted):

```
GET /health      -> 200
GET /ready       -> 200
GET /model-info  -> model_version lstm-v1-seed7, model_source registry, registry_version 3, registry_alias champion
GET /api/v1/forecast/F06?horizon=2 -> lstm-v1-seed7  [14.045, 12.487] kW
```

**E. Rollback in one step:**

```
python -m app.registry rollback
champion rolled back: v3 (lstm-v1-seed7) -> v2 (lstm-v1-full)
```

**F. The service restarted: the old champion serves again:**

```
GET /health      -> 200
GET /ready       -> 200
GET /model-info  -> model_version lstm-v1-full, model_source registry, registry_version 2, registry_alias champion
GET /api/v1/forecast/F06?horizon=2 -> lstm-v1-full  [13.613, 12.651] kW   (the same values the folder model serves)
```

## What the demo proves and what it does not

**It proves:**
- **The gate scores a real challenger.** It used the documented holdout, the stored champion reference and Ridge, and reported every check with numbers.
- **The gate refuses a challenger that is better, but not clearly enough.** 3.360% against a limit of 3.304%.
- **`promote` refuses a version that failed the gate.**
- **Promotion is one alias move,** and the service, restarted in registry mode, then serves the new version (`/model-info`, `/ready` 200).
- **Rollback is one step:** the alias moves back, nothing is retrained or deleted, and the old champion serves again with the same forecasts as before.
- **All of it ran on a copy:** the real registry is unchanged.

**It does not prove:**
- **That any new model is better than the champion.** None passed the real gate.
- **Anything about hidden 128.** It was stopped before it was scored.
- **A real promotion.** The only promotion was the mechanics demo with delta = 0.0.
- **A running weak challenger.** That check is only covered by the unit tests.
- **Timings under normal load.** The speed check read 8.7 ms in step 2 and 3.2 ms in step 5B. The CPU was busy training challenger 2 during step 2.

**The honest limit:** the gate scores the **hold-back copy** (same settings, trained only up to 1 Sep 2024), not the model that is served.
- The served challenger is trained on all data, holdout included. It cannot itself be scored on the holdout, because it has seen those weeks.
- The gate checks the served model only for shape, missing or negative values, edge cases, speed and size.
- So the WAPE decision assumes that the full model is at least as good as its hold-back copy. That is the same assumption behind the first champion, `lstm-v1-full`, whose reference score is `lstm-v1`'s.

## Training times (laptop CPU)

| Step | Time |
|---|---|
| Challenger 1, full data, 36 epochs | 21.5 min |
| Challenger 1, hold-back copy, 36 epochs | 22.7 min |
| Gate (scoring, Ridge, timing, edge cases) | 0.4 min |
| Challenger 2 (hidden 128), full data | stopped after about 65 min, not finished |
| Promote, rollback | a few seconds each; service restart about 1 min |

# 0003: An LSTM encoder-decoder with a feeder embedding

**Status:** decided · **Owner:** Diya · **Sources:** `reports/lstm_results.md`, `reports/baseline_results.md`, `reports/rolling_origin.md`, `reports/eda_notes.md` (sections 2 and 5), `MODEL_CARD.md` (sections 6 and 8)

## Context
The deep learning model had to beat the best simple baseline, Ridge regression (**4.56%** test WAPE), for all 12 feeders, on a CPU-only laptop.
The feeders share a similar shape, but F06 (Hills) has its own evening peak; Ridge used one shared daily shape and did badly on F06 (**5.7%**).

## Options
- **One model per feeder:** 12 models, each with less data.
- **GRU instead of LSTM:** a simpler recurrent cell with fewer weights.
- **Transformer:** attention instead of a recurrent cell. Not tried: the data is small (5,376 midnight training windows) and training is CPU only.
- **Bigger LSTMs:** hidden size 128, or 2 layers.

## Decision
**One LSTM encoder-decoder for all 12 feeders** (hidden 64, 1 layer, dropout 0.1, learning rate 0.003, **42,913** weights), with each feeder ID turned into a learned vector of 8 numbers (the feeder embedding). Training windows start every 6 hours (**21,465** windows). Chosen by validation WAPE: run `lstm_h64_l1_stride6`, saved as `lstm-v1`.

## Why and trade-off
- **Best on validation of 7 runs:** **3.331%**. The GRU scored **3.411%** (holidays **4.17%** vs **3.11%**); hidden 128 (**151,265** weights) and 2 layers (**109,473**) gave no real gain for 3× the size.
- **Test, scored once:** LSTM **3.39%** WAPE (MAE **2.26** kW) vs Ridge **4.56%** (**3.05** kW); better on all 12 feeders and at every hour. The embedding fixed F06: **5.7% → 2.6%**.
- **Rolling origin (6 cut-offs):** LSTM **3.38%** mean (std **0.08**) vs Ridge **4.69%**, ahead at 6 of 6; skill vs Ridge **0.27**.
- **Given up:** training takes **12–20 min** against Ridge's **≤ 10 s**, the model is harder to explain than Ridge, and only one seed (**42**) was used. A Transformer was never measured, so I cannot say how it would compare.

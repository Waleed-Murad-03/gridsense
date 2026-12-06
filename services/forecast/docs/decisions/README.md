# Decision records: forecast service

Short notes on why each forecasting choice was made. Each has four parts: Context, Options, Decision, Why and trade-off. Every number comes from `reports/*.md` or `MODEL_CARD.md`. How the pieces fit together: [../architecture.md](../architecture.md).

| # | Title | Decision in one line |
|---|---|---|
| [0001](0001-history-window-168-hours.md) | Look back 168 hours | The model sees the past week, because load repeats most strongly from week to week. |
| [0002](0002-direct-24-hour-forecast.md) | Direct 24-hour forecast | All 24 hours come out in one pass, so a miss in one hour is never fed into the next. |
| [0003](0003-lstm-encoder-decoder.md) | LSTM encoder-decoder | One LSTM with a feeder embedding for all 12 feeders; it beat GRU, bigger LSTMs and Ridge. |
| [0004](0004-scale-by-rated-kw.md) | Scale by rated_kw | Load ÷ each feeder's rated_kw; temperature scaled with training-period values only. |
| [0005](0005-weather-actual-vs-forecast.md) | Actual vs forecast weather | Trained on measured temperature; the noise test shows the cost of forecast weather, still a known limit. |
| [0006](0006-outage-masking-and-no-zero-fill.md) | Outage masking, no zero fill | Outage hours are kept, flagged and left out of the loss; short gaps interpolated, long gaps left empty. |
| [0007](0007-retraining-rule.md) | Retraining rule | Retrain on a 14-day WAPE trigger or monthly, and only promote a model that passes the quality gate. |

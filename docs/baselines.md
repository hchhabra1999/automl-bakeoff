# Baselines (the bar every contender must clear)

Data: `bakeoff_features` snapshot, cutoff 2026-11-27 (see `docs/data_profile.md`). Reproduce with
`uv run python -m bakeoff.task_a` and `uv run python -m bakeoff.task_b`. Synthetic data: results show method, not real retail behaviour.

## Task A: 28-day category demand (26 series)

Windows: W1 test 2026-08-23..09-19, W2 09-20..10-17, W3 10-18..11-14, STRESS 10-31..11-27 (Black Friday surge).
Baselines: `snaive_7` (repeat last week), `mean_28` (flat mean of last 28 days).
WAPE = pooled sum|error| / sum(actual). Lower is better. Intermittent = more than 30% zero days in training (4 series: Clothing Sets, Jumpsuits & Rompers, Skirts, Suits).

| Window | Model | WAPE all | WAPE dense (22) | WAPE intermittent (4) | Mean MASE | Pooled bias |
|---|---|---|---|---|---|---|
| W1 | mean_28 | 0.261 | 0.250 | 0.709 | 0.89 | -7.3% |
| W1 | snaive_7 | 0.384 | 0.372 | 0.917 | 1.25 | -4.6% |
| W2 | mean_28 | 0.268 | 0.259 | 0.653 | 0.99 | -11.5% |
| W2 | snaive_7 | 0.326 | 0.315 | 0.797 | 1.20 | -8.0% |
| W3 | mean_28 | 0.268 | 0.262 | 0.525 | 1.09 | -14.9% |
| W3 | snaive_7 | 0.331 | 0.319 | 0.838 | 1.37 | -9.8% |
| STRESS | mean_28 | 0.528 | 0.524 | 0.664 | 3.47 | -48.7% |
| STRESS | snaive_7 | 0.546 | 0.540 | 0.788 | 3.65 | -47.2% |

Read-across:
- **Target to beat on regular windows: mean_28, WAPE about 0.26-0.27.** It beats snaive_7 every time, because a single noisy week is a worse predictor than a 4-week mean at this volume (a few units per category per day).
- **Both baselines under-forecast** (bias -5% to -15%) because demand is growing. A trend-aware model should win here.
- **STRESS:** baselines miss about half the surge (bias about -48%). A contender that handles it needs holiday/event features, which none of the baselines have.
- MASE is scaled by in-sample seasonal-naive error over the last 365 days of training (whole-history scaling was inflated by growth).

## Task B: 90-day repeat purchase

Split by first-order date: train 2022-01-01..2026-03-31 (50,801 users, 7.0% positive), test 2026-04-01..2026-08-29 (10,132 users, 17.5% positive). 95% bootstrap intervals, 200 resamples.

| Model | PR-AUC | ROC-AUC | Lift@top10% | Brier | Mean predicted |
|---|---|---|---|---|---|
| Constant (train base rate) | 0.175 (= test base rate) | 0.500 | 1.0x | 0.1556 | 0.070 |
| logreg_raw | 0.329 [0.313, 0.349] | 0.739 [0.727, 0.750] | 2.14x | 0.1477 | 0.075 |
| logreg_log (log1p days_since_signup) | 0.357 [0.339, 0.378] | 0.752 [0.740, 0.762] | 2.38x | 0.1441 | 0.082 |

Read-across:
- **Almost all the signal is one feature, `days_since_signup`.** First order within 68 days of signup: 39% repeat; more than 3 years after signup: 3%. Every other feature has univariate ROC-AUC near 0.50.
- **Strong drift:** the base rate rises from about 5% (2023) to 21% (2026 Q3). Models trained on the past under-predict the level (mean predicted 0.08 vs actual 0.175), so ranking metrics (PR-AUC, ROC-AUC) are the fair comparison, and calibration should be reported honestly.
- **Target to beat: logreg_log, PR-AUC 0.357.** The raw-feature gap (0.329 vs 0.357) is the value of one log transform, which is what AutoML should find unaided.

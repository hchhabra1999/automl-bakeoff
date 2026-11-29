# Which ML approach should you use? A practitioner's guide from a four-way benchmark

Real NYC taxi data. Four approaches: **Vertex AI AutoML**, **BigQuery ML**, **AutoGluon** and a **hand-built scikit-learn workflow**, on three tasks (forecasting, regression, classification) at sizes from 10k to 10M rows. Every conclusion below is conditional ("prefer X when...") and links to evidence in `results/study/`. The plan and hypotheses were written before any result existed (`study_plan.md`).

## The short answer

| Your situation | Prefer | Why (strength of evidence) |
|---|---|---|
| Tabular, **up to ~100k rows**, little time to tune | **AutoGluon** | Beat the hand-built model by 4.6% (regression) and 16.9% (classification) at 10k rows, and 2.4% / 5.1% at 100k. All four differences are real under our rule. Costs minutes and no cloud bill. Vertex AI matches it at these sizes (and beat it by 2.5% on 10k classification) but costs $21.75 a run. *Strong, one dataset.* |
| Tabular, **1M rows or more** | **Hand-built gradient boosting** if you care about time, memory or maintainability. **AutoGluon** if the last 1% matters. | At 1M rows AutoGluon's lead is 1.6% (regression) and 0.9% (classification), below our 2% threshold, so we call it a tie. It takes 944 s against 62 s at 1M rows, and about 16.6 GB against 2.6 GB at 10M rows. *Strong for the gap, one dataset.* |
| **Many daily time series** with strong seasonality | **AutoGluon** time series | Best at every size. At 95 series it beat the hand-built model by 14.8%, BigQuery ML by 21.2% and a seasonal-naive forecast by 39.5%. *Strong, but daily data and 95 series only.* |
| Data lives in BigQuery, SQL-only team | **BigQuery ML** (accept lower accuracy) | Cheap and flat in cost ($2 to $6 per run from 10k to 10M rows, at list price), but behind the hand-built model by 15.7% (100k), 22.1% (1M) and 23.7% (10M) on regression and by 6.5% (1M) and 8.8% (10M) on classification (a tie at 100k). Its accuracy stalled at 30 iterations: MAE 3.92 at both 100k and 10M. ARIMA_PLUS forecasting costs about $0.02. *Moderate.* |
| You need managed endpoints, registry, pipelines | **Vertex AI AutoML** for the platform, not for accuracy | It is strong on small tabular data and fades with size. It beat the hand-built model on both tasks at 10k rows (16.5% classification, 3.5% regression) and at 100k (4.7%, 2.4%), and matched AutoGluon there (ties, plus one 2.5% win on 10k classification). At 1M it tied the hand-built model on classification and was 3.7% worse on regression, and AutoGluon beat it by 5.3% on regression. Each run cost about $21.75 (planning figure) and took 2 to 2.3 hours. Its forecaster was the weakest of the four learned forecasters at the 1-node-hour budget (see caveat). *Moderate, one budget.* |

Always run a trivial baseline first. Predicting the mean gave MAE 8.9 against 3.2 for the best model, and a seasonal-naive forecast beat Vertex's forecaster.

## How the comparison was kept fair

Same train samples (nested, chosen by a stable hash), same features, one fixed test set per task (200,030 and 199,890 rows, verified identical row by row), the same scorer, and for forecasting the same series and the same three 28-day windows for every contender. Differences are judged with a **paired bootstrap on the same resampled rows or zones**: a gain is "real" only if the 95% interval excludes zero **and** the gain is at least 2%. Otherwise it is a tie (`results/study/paired_tests.csv`, 80 pair tests).

**Differences we could not remove, so read the results with them in mind:**
1. **Vertex fits on 80% of the rows supplied.** It splits its training table 80/10/10 itself. At "1M rows" it fits on about 800k. The others fit on 100%.
2. **Budgets differ by design.** Vertex: 1 node-hour. AutoGluon: 900 s (medium) or 1,200 s (best quality). BigQuery ML: 30 boosting iterations. Hand-built: 6-config random search. Read accuracy next to time and cost, never alone.
3. **Loss functions differ.** Vertex and AutoGluon optimise MAE and PR-AUC directly. BigQuery ML and the hand-built regression train on squared error and are scored on MAE.
4. **Vertex's forecaster is trained once** (data to 2019-08-07), then given recent history at prediction time. The other three refit on history up to each window's start. That handicaps Vertex. It was also the worst of the four learned forecasters on the first window, the one closest to its cutoff (WAPE 0.177 against 0.076 to 0.114), so staleness alone does not explain the gap.
5. **Coverage is not identical everywhere.** Vertex ran at 10k, 100k and 1M rows (both tabular tasks) and at 10, 30 and 95 series (forecasting), never at 10M rows. BigQuery ML ran at all four sizes (10k to 10M) at a fixed 30 iterations, so its flat accuracy may reflect that budget rather than the data (more iterations were not tested). Pair tests exist only where both contenders ran. The 1M cell is the only size with all four on both tabular tasks.

## Evidence by task

### Regression: trip duration, MAE in minutes (lower is better)

| Contender | 10k | 100k | 1M | 10M |
|---|---|---|---|---|
| AutoGluon (medium) | 3.687 | 3.304 | **3.162** | **3.120** |
| Hand-built scikit-learn | 3.864 | 3.387 | 3.213 | 3.166 |
| Vertex AI AutoML | 3.733 | 3.309 | 3.338 | n/a |
| BigQuery ML | 4.102 | 3.919 | 3.925 | 3.917 |
| Baseline: mean | 8.930 | 8.912 | 8.910 | 8.910 |

At 10k rows Vertex ties AutoGluon (1.2%, under the 2% rule) and beats the hand-built model by 3.5% and BigQuery ML by 9.9%. At 1M rows (paired tests): AutoGluon beats Vertex by 5.3% and BigQuery ML by 19.4%. AutoGluon vs hand-built is a tie (1.6%). Hand-built beats Vertex by 3.7% and BigQuery ML by 22.1%. At 100k, AutoGluon and Vertex tie, and Vertex beats hand-built by 2.4%.

### Classification: tip below 20% of fare, PR-AUC (higher is better)

| Contender | 10k | 100k | 1M | 10M |
|---|---|---|---|---|
| AutoGluon (medium) | 0.292 | 0.311 | **0.327** | **0.337** |
| Hand-built scikit-learn | 0.250 | 0.296 | 0.324 | 0.334 |
| Vertex AI AutoML | 0.300 | 0.311 | 0.323 | n/a |
| BigQuery ML | 0.285 | 0.300 | 0.303 | 0.304 |
| Baseline: base rate | 0.207 | 0.207 | 0.207 | 0.207 |

At 10k rows Vertex (0.2996) beats AutoGluon by 2.5%, BigQuery ML by 4.7% and the hand-built model by 16.5%, all real. At 100k rows Vertex (0.3108) ties AutoGluon (0.3112) and beats the hand-built model by 4.7% and BigQuery ML by 3.4%. At 1M rows, AutoGluon, hand-built and Vertex are all ties (gaps of 0.3% to 1.2%). BigQuery ML trails by about 6% to 8%. At 10k rows BigQuery ML beat the hand-built model by 14.1%, which shows how weak a lightly tuned hand-built model is on very small data.

### Forecasting: daily pickups, 95 zones, three 28-day windows (WAPE, lower is better)

| Contender | 10 series | 30 series | 95 series |
|---|---|---|---|
| AutoGluon | **0.086** | **0.077** | **0.076** |
| Hand-built scikit-learn | 0.118 | 0.094 | 0.090 |
| BigQuery ML (ARIMA_PLUS) | 0.109 | 0.102 | 0.097 |
| Vertex AI AutoML | 0.193 | 0.150 | 0.143 |
| Seasonal naive | 0.143 | 0.128 | 0.126 |
| 28-day mean | 0.205 | 0.169 | 0.163 |

At 95 series: AutoGluon beats every other contender (vs hand-built 14.8%, vs Vertex 46.5%). Hand-built beats BigQuery ML by 8.1% and Vertex by 37.2%. Seasonal naive beats Vertex by 11.6%. At 10 series Vertex (0.193) loses to AutoGluon by 55.2%, BigQuery ML by 43.5%, the hand-built model by 39.0% and seasonal naive by 26.0%, and ties the 28-day mean. At 30 series the picture is the same: Vertex (0.150) loses to AutoGluon by 48.3%, to hand-built by 37.2%, to BigQuery ML by 32.0% and to seasonal naive by 14.6%, and beats only the 28-day mean. BigQuery ML and hand-built tie at 10 and 30 series.

## What happened to the hypotheses

| | Hypothesis (fixed in advance) | Outcome |
|---|---|---|
| H1 | At 100k rows or fewer, hand-built vs AutoML differences lie within noise | **Not supported.** AutoGluon beat hand-built by a real margin at 10k and 100k, on both tasks and in forecasting at 10 and 30 series. Caveat: the hand-built model got only a 6-config search. |
| H2 | From 1M rows up, AutoGluon best_quality gains 1% to 5% over a tuned boosted model | **Not supported.** The gain shrinks as data grows (regression 4.6% → 2.4% → 1.6% → 1.5%; classification 16.9% → 5.1% → 0.9% → 1.0% from 10k to 10M), and best_quality was no better than medium. All gaps at 1M and above are ties under the 2% rule. |
| H3 | On real seasonal data, AutoML forecasters beat the 28-day mean and the hand-built model | **Partly supported.** AutoGluon yes (by 53% and 14.8%). Vertex beat the 28-day mean by 14.5% at 95 series (a tie at 10) but lost to the hand-built model and to seasonal naive at every size. |
| H4 | BigQuery ML cost grows about linearly and passes the other tools by 1M | **Not supported.** Regression billed $4.11 at 10k, $4.18 at 1M and $5.44 at 10M (classification $2.31, $2.42, $6.07), at list price. Cost stayed flat across 1,000 times more data. The billing console showed no BigQuery line at all in an earlier check (before the 10M runs), consistent with BigQuery's free 1 TB monthly tier, so these list-price figures probably overstate what was actually billed. |
| H5 | The hand-built workflow runs out of 16 GB memory between 10M rows and 260+ series | **Not reached.** It peaked at 3.3 GB at 10M rows and 2.7 GB at 95 series. AutoGluon at 10M rows needed 14.8 to 16.6 GB, which would not fit this laptop. It ran on a 64 GB VM. |

## Cost, time and memory (per run)

Each cell shows regression / classification. Figures come from `results/study/scaling_tabular.csv`.

| | Time at 1M rows | Time at 10M rows | Peak memory at 10M rows | Cost at 1M rows | Cost at 10M rows |
|---|---|---|---|---|---|
| Hand-built scikit-learn | 62 s / 45 s | 2.5 / 2.3 min | 2.6 / 3.3 GB | $0 (local) | $0 (local) |
| AutoGluon | 16 / 15 min (its time limit) | 30 / 31 min | 16.6 / 14.8 GB | VM only | VM only (the whole 15-cell run was booked at $2.78) |
| BigQuery ML | 5.2 / 4.1 min | 5.9 / 6.2 min | managed | $4.18 / $2.42 | $5.44 / $6.07 (list price) |
| Vertex AI AutoML | 2.3 / 2.3 hours wall (billed training capped at 1 node-hour) | not run | not run | about $21.75 (planning figure) | not run |

Cost notes: Vertex billed about 14% above the planning figure in practice (roughly INR 2,150 a run, inferred from the credit balance). BigQuery ML is at list price, and BigQuery's free monthly tier probably covered it. These are estimates, not invoices.

## What this study cannot tell you

- **One real dataset.** NYC taxi trips for scaling (plus a small synthetic dataset in phase 1). Tabular results may differ on other data.
- **One run per cell.** Intervals capture test-sample noise only, not run-to-run variation in training.
- **Modest AutoML budgets**, and the hand-built model was lightly tuned. A larger search would likely shrink AutoGluon's small-data lead. Not tested.
- **Vertex ran at 1 node-hour only**, and never at 10M rows. A bigger budget could change its ranking. Its forecaster result carries the stale-weights caveat above.
- **Forecasting scope:** daily data, 95 zones, three windows before Thanksgiving 2019, no holiday handling.
- **Costs are ledger estimates, not invoices.** The Vertex and AutoGluon figures are planning numbers. The billing console is the source of truth, and it lags by hours.
- The Black Friday 2026 surge in the phase-1 data is excluded on purpose (see `data_profile.md`).

## Reproduce

```
uv run python -m study.aggregate   # scaling tables (identical-cell rule built in)
uv run python -m study.paired      # paired bootstrap tests -> results/study/paired_tests.csv
uv run python -m study.report      # charts and docs/scaling_results.md
```

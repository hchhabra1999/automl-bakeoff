# Study plan, phase 2: which model should you prefer, and when?

Written **before** any phase-2 results exist, so the hypotheses and decision rules cannot be bent to fit the outcome.

## Aim
Give practitioners an evidence-backed guide: for **forecasting, regression and classification**, which approach (Vertex AI AutoML, BigQuery ML, AutoGluon, or a hand-built scikit-learn workflow) is the better choice, **as a function of data size, cost and effort**. The guide's conclusions are conditional ("prefer X when ..."), never "X is best".

Phase 1 (synthetic `thelook_ecommerce`, tiny data) is one small-data point on that curve. Phase 2 adds real, larger data.

## Budget
- Cap for this phase: **INR 10,000 (about $115)** of the remaining ~INR 24,000 credit; the rest is a buffer for billing lag and the credit's expiry.
- Alerts: `study-phase2-guard` (INR 15,000 total, Nov 2026 to Feb 2027, alerts at 7,500 / 12,000 / 15,000) plus the existing guards.
- Rule: every expensive run gets a dry-run cost estimate first, and is skipped if it would push the phase past the cap.

## Data
| Use | Source | Size |
|---|---|---|
| Small-data points (existing) | `thelook_ecommerce` (synthetic) | 37k demand values; 70k customers |
| Forecasting at scale | NYC TLC yellow trips 2017-2019, daily pickups per zone | 95 busy zones x 3 years (about 2,900 trips per zone-day, far less noisy than the synthetic data) |
| Regression at scale | NYC TLC yellow trips 2022: predict trip duration (minutes) | sampled 10k / 100k / 1M / 10M rows |
| Classification at scale | same trips: will the tip be BELOW 20% of the fare (card trips only; about 21% positive) | same sizes |

Real public data in BigQuery (7.5 GB for 2022, 36M rows); column-pruned scans fit inside the 1 TB/month free tier. Splits are by time (train on earlier months, test on later), with a fixed test set for every size.

**Size axis.** Regression and classification: number of training rows. Forecasting: number of series x history length (rows alone are misleading). Memory and time are recorded for every cell.

## Contenders per cell
Hand-built scikit-learn (local or VM), AutoGluon (medium and best_quality presets, VM), BigQuery ML, Vertex AI AutoML, plus simple baselines (mean, linear model, naive forecast).

**Known cost limits, decided in advance**
- BigQuery ML boosted trees billed about 4,700x the table size in phase 1 (43 GB for a 9 MB table). It runs only at 10k and 100k rows, with fewer iterations. Above that it is reported as "not run: cost", with the estimate. That scaling is itself a finding.
- Vertex AutoML is about $21 per node-hour. It runs at the 1-node-hour minimum in 4 cells only (forecasting large, regression 100k and 1M, classification 1M), and **not** at 10M rows. At that budget it is under-resourced for big data, and the guide will say so.

## Estimated cost (USD, upper-bound planning figures)
| Item | Estimate |
|---|---|
| Vertex AutoML, 4 cells at 1 node-hour + batch predictions | 85 to 90 |
| BigQuery ML (10k and 100k, reduced iterations, 2 tasks) | 5 to 8 |
| AutoGluon and scikit-learn on a larger VM, a few hours | 5 to 8 |
| BigQuery scans, pipelines, misc | 2 to 5 |
| **Total** | **about 100 to 110 (INR 8,700 to 9,600)** |

That nearly uses the cap, so execution is **staged**. Cheap cells (scikit-learn, AutoGluon, baselines, BigQuery ML) run first. Vertex cells run last, and only if the earlier results justify them and enough budget remains.

## Hypotheses (fixed now)
- **H1 (small data).** At <= 100k rows or <= 50 series, differences between hand-built and AutoML approaches lie within the bootstrap intervals.
- **H2 (growing data).** From 1M rows upward, an AutoML ensemble (AutoGluon best_quality) gains on a single tuned gradient-boosting model. Prediction: a gap of 1% to 5% in its favour.
- **H3 (real seasonality).** On real, low-noise forecasting data with strong weekly and yearly seasonality and a trend, the AutoML forecasters beat the 28-day mean and the hand-built model, unlike on the synthetic data. (Backtest windows avoid public holidays, which not every tool handles natively; stated as a limit.)
- **H4 (cost scaling).** BigQuery ML cost grows roughly linearly with data size and passes the cost of the other tools by 1M rows.
- **H5 (local limits).** The hand-built workflow exceeds this 16 GB machine's memory somewhere between 10M rows and 260+ series at hourly resolution; we record where.

## Decision rules
- A difference counts as real only if the **paired bootstrap interval excludes zero** and the relative gain is **at least 2%**. Otherwise it is reported as a tie.
- Every cell reports accuracy with intervals, wall-clock time, peak memory and cost. Failed or skipped cells are listed, never dropped.
- A hypothesis that the data does not support is reported as unsupported.

## What the final guide will contain
A decision table ("if your data looks like X and you care about Y, prefer Z") where each row links to the evidence and states its strength (how many datasets and sizes, whether intervals overlapped), plus a cost model and the list of what this study cannot tell you.

## Limits we state up front
Two data sources (NYC taxi, thelook), one run per cell (no seed repeats, because of cost), AutoML tools run at modest budgets, and US-centric tabular data. The guide will say which conclusions rest on how little.


## Errata (found while running)
- **BigQuery ML cost model was wrong at small sizes.** I assumed cost grows linearly with rows x iterations (4.3 KB per row per iteration, from phase 1). The measured bills were: 10k-row regression $4.11 (estimated $0.40), 10k-row classification $2.31, 100k-row regression $2.26 (estimated $4.03). A fixed per-step overhead dominates at small sizes, so **H4 (linear growth) is not supported at 10k to 100k**, and my earlier "$81 at 1M, $800 at 10M" extrapolation was unreliable. Cost at 1M+ rows is unmeasured; the guard now uses a $5 floor per cell.
- Series count is 95 (not about 260) because zones inactive for long stretches were filtered out.

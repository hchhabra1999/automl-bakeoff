# AutoML Bake-off: when is AutoML actually worth it?

![Python](https://img.shields.io/badge/python-3.12-blue) ![Google Cloud](https://img.shields.io/badge/Google%20Cloud-Vertex%20AI%20%7C%20BigQuery-4285F4) ![Data](https://img.shields.io/badge/data-NYC%20taxi%20(real)-success) ![Method](https://img.shields.io/badge/method-paired%20bootstrap%20%7C%202%25%20rule-informational)

A reproducible benchmark of **Vertex AI AutoML**, **BigQuery ML**, **AutoGluon** and a **hand-built scikit-learn workflow** on three tasks (forecasting, regression, classification), from **10 thousand to 10 million rows of real NYC taxi data**, followed by an MLOps layer on Google Cloud (pipelines, registry, drift monitoring, Terraform).

| **4** | **3** | **10 → 10M** | **42** | **103** | **5** |
|:-:|:-:|:-:|:-:|:-:|:-:|
| contenders | tasks | training rows | contender-cells scored | paired tests | pre-registered hypotheses |

<p align="center">
  <a href="#the-problem"><img alt="The problem" src="https://img.shields.io/badge/-The%20problem-0969da?style=flat-square"></a>
  <a href="#key-findings"><img alt="Key findings" src="https://img.shields.io/badge/-Key%20findings-0969da?style=flat-square"></a>
  <a href="#results"><img alt="Results" src="https://img.shields.io/badge/-Results-0969da?style=flat-square"></a>
  <a href="#decision-guide"><img alt="Decision guide" src="https://img.shields.io/badge/-Decision%20guide-0969da?style=flat-square"></a>
  <a href="#hypotheses-fixed-before-any-result"><img alt="Hypotheses" src="https://img.shields.io/badge/-Hypotheses-0969da?style=flat-square"></a>
  <a href="#gaps-and-limits"><img alt="Gaps and limits" src="https://img.shields.io/badge/-Gaps%20and%20limits-6e7781?style=flat-square"></a>
  <a href="#reproduce"><img alt="Reproduce" src="https://img.shields.io/badge/-Reproduce-1a7f37?style=flat-square"></a>
</p>

> [!TIP]
> **The one-line answer.** On small tabular data and on forecasting, **AutoGluon** gives the best accuracy for almost no money. As data grows to 1M rows and beyond, a **hand-built gradient-boosting model** is within about 1.5% of it at a fraction of the time and memory. **Vertex AI AutoML** is strong on small data but fades with size, and it never justified its roughly $22 and two hours per run on accuracy alone. **BigQuery ML** is cheap and flat in cost, and also flat (and lowest) in accuracy.

## TL;DR

- **AutoGluon wins small data and forecasting.** At 10k rows it beats the hand-built model by 4.6% (regression) and 16.9% (classification). At 95 series its forecast error is 14.8% lower.
- **AutoML's edge shrinks as data grows.** From 1M rows up, the gap to a tuned hand-built model is 0.9% to 1.6%, below our 2% "real difference" threshold.
- **Paying for managed AutoML did not buy accuracy.** Vertex AI beat the hand-built model at 10k and 100k rows but tied or trailed it from 1M, and its forecaster was the weakest of four at every size.
- **Cost is not proportional to data.** BigQuery ML billed $2 to $6 per run from 10k to 10M rows (list price).
- **Fairness matters.** Every contender used the same training samples, the same fixed test set and the same scorer. Differences were judged by a paired bootstrap with a pre-registered 2% rule.

<sub>[↑ back to top](#automl-bake-off-when-is-automl-actually-worth-it)</sub>

## The problem

When you need a model on Google Cloud there are four realistic routes: pay for **managed AutoML** (Vertex AI, about $21 per node-hour), use **SQL-native ML** (BigQuery ML), run an **open-source AutoML library** (AutoGluon), or **build a gradient-boosting workflow by hand**. The usual advice says AutoML saves effort and matches hand-tuned models. This project asks for evidence instead:

> **Does paying for, or waiting on, AutoML actually buy accuracy, and how does the answer change as the data grows?**

The project also exists to build hands-on, reproducible depth in classical ML, Google Cloud services and MLOps, and to turn the result into a decision guide that other practitioners can use.

| Phase | Data | What it did |
|---|---|---|
| **Phase 1** | Small synthetic data (`thelook_ecommerce`) | Benchmark of the four approaches on two tasks, then the winner shipped through an automated Vertex AI pipeline with registry, serving and drift monitoring |
| **Phase 2** (the main result here) | **Real NYC taxi data**, 10k to 10M rows | A scaling study on three tasks, with a decision rule and hypotheses fixed **before** any result existed |

<sub>[↑ back to top](#automl-bake-off-when-is-automl-actually-worth-it)</sub>

## What was compared

**Contenders**

| | Contender | How it runs | Tuning budget |
|---|---|---|---|
| 🔵 | **AutoGluon** | Open-source AutoML on a throwaway Compute Engine VM | 2 to 30 min depending on size (medium preset; best-quality preset at 100k and 1M) |
| 🟠 | **Hand-built ML** | scikit-learn gradient boosting with hand-made features, local CPU | A deliberately small 6-configuration random search |
| 🟢 | **Vertex AI AutoML** | Fully managed | 1 node-hour per run (the minimum) |
| 🟡 | **BigQuery ML** | Boosted trees and ARIMA_PLUS inside BigQuery | 30 boosting iterations |

**Tasks (NYC yellow taxi trips)**

| Task | Target | Metric | Size axis |
|---|---|---|---|
| Regression | Trip duration (minutes) | MAE, lower is better | 10k, 100k, 1M, 10M training rows |
| Classification | Tip below 20% of fare (card trips) | PR-AUC, higher is better | 10k, 100k, 1M, 10M training rows |
| Forecasting | Daily pickups per taxi zone, 28-day horizon, three backtest windows | WAPE, lower is better | 10, 30, 95 series |

**Which cells each contender ran** (Vertex AI was **not** run at 10M rows: it would have been very costly):

| Contender | Regression (training rows) | Classification (training rows) | Forecasting (series) |
|---|---|---|---|
| AutoGluon | 10k, 100k, 1M, 10M | 10k, 100k, 1M, 10M | 10, 30, 95 |
| Hand-built ML | 10k, 100k, 1M, 10M | 10k, 100k, 1M, 10M | 10, 30, 95 |
| Vertex AI AutoML | 10k, 100k, 1M | 10k, 100k, 1M | 10, 30, 95 |
| BigQuery ML | 10k, 100k, 1M, 10M | 10k, 100k, 1M, 10M | 10, 30, 95 |

<details>
<summary><b>How the comparison was kept fair</b> (click to expand)</summary>

- **Same inputs:** nested training samples chosen by a stable hash, identical features, and one fixed test set per task (200,030 regression rows and 199,890 classification rows, verified identical row by row for every contender).
- **Same scorer:** one function scores every contender. Forecasting uses the same series and the same three 28-day windows for everyone.
- **Paired bootstrap:** the same resampled test rows (or zones) are used for both contenders in a pair, so the interval is on the *difference*.
- **Pre-registered rule:** a difference counts as real only if the 95% interval excludes zero **and** the gain is at least **2%**. Everything else is a tie.
- **Identical-cell guard:** the aggregation only compares contenders on cells and windows they all have.
- **Known asymmetries we could not remove** (also listed under [Gaps and limits](#gaps-and-limits)): Vertex fits on 80% of the rows it is given; budgets differ by design; Vertex's forecaster is trained once while the others refit per window; losses differ (Vertex and AutoGluon optimise MAE and PR-AUC directly).

</details>

<sub>[↑ back to top](#automl-bake-off-when-is-automl-actually-worth-it)</sub>

## Key findings

<details open>
<summary><b>1. AutoGluon is the best choice on small tabular data and on forecasting</b></summary>

At 10k rows it beats the hand-built model by **4.6%** on regression and **16.9%** on classification; at 100k, by **2.4%** and **5.1%**. All four are real under the 2% rule. For forecasting at 95 series its WAPE is **0.076 against 0.090** for the hand-built model (14.8% lower) and 0.126 for a seasonal-naive forecast (39% lower). It costs minutes and no cloud bill beyond a small VM.

</details>

<details open>
<summary><b>2. AutoML's edge shrinks as data grows</b></summary>

AutoGluon's lead over the hand-built model, by training size:

| Training rows | Regression: AutoGluon's lead | Real? | Classification: AutoGluon's lead | Real? |
|---|---|---|---|---|
| 10k | 4.6% | **yes** | 16.9% | **yes** |
| 100k | 2.4% | **yes** | 5.1% | **yes** |
| 1M | 1.6% | tie | 0.9% | tie |
| 10M | 1.5% | tie | 1.0% | tie |

From 1M rows up, every gap is below the 2% threshold, so we call it a tie.

</details>

<details>
<summary><b>3. Vertex AI AutoML is strong on small data, then fades, and its forecaster was the weakest</b></summary>

- It beat the hand-built model on both tasks at **10k** (classification +16.5%, regression +3.5%) and at **100k** (+4.7%, +2.4%).
- At **1M** it tied the hand-built model on classification and was 3.7% worse on regression, and AutoGluon beat it by 5.3% on regression.
- Against AutoGluon it won **once** (10k classification, +2.5%); otherwise it tied or lost.
- Its **forecaster was the weakest of the four at every size**: WAPE 0.193 / 0.150 / 0.143 at 10 / 30 / 95 series, against AutoGluon's 0.086 / 0.077 / 0.076, and worse than a seasonal-naive forecast at every size.
- Each run took 2 to 2.3 hours and cost about $22 at the planning figure (about 14% more in practice).

</details>

<details>
<summary><b>4. At scale the hand-built model is much cheaper to run for nearly the same accuracy</b></summary>

At 1M rows it needs 62 s (regression) and 45 s (classification) against 944 s and 899 s for AutoGluon, which is **15 to 20 times faster**. At 10M rows it peaks at 2.6 to 3.3 GB of memory against 14.8 to 16.6 GB for AutoGluon, whose peak would not fit a 16 GB laptop. The accuracy gap is about 1.5%.

</details>

<details>
<summary><b>5. BigQuery ML's cost is flat, and so is its accuracy</b></summary>

Regression billed $4.11 at 10k, $4.18 at 1M and $5.44 at 10M (classification $2.31, $2.42, $6.07; list price, probably inside BigQuery's free monthly tier). Accuracy stalled too: MAE 3.92 at 100k and 3.92 at 10M. At 10M it is **23.7%** behind the hand-built model on regression and **8.8%** on classification. The fixed 30-iteration budget is a likely cause; more iterations were not tested.

</details>

<details>
<summary><b>6. Always beat a baseline first</b></summary>

Predicting the mean gives MAE 8.9 against 3.2 for the best model, and a plain seasonal-naive forecast beat Vertex's forecaster at every size. Baselines are in every table below.

</details>

<sub>[↑ back to top](#automl-bake-off-when-is-automl-actually-worth-it)</sub>

## Results

> The same numbers, with hover tooltips, a legend and a table view for every chart, are in the **interactive report: [`docs/scaling_report.html`](docs/scaling_report.html)**. See [Viewing the interactive report](#viewing-the-interactive-report).

### Who wins where, at a glance

| Contender | R 10k | R 100k | R 1M | R 10M | C 10k | C 100k | C 1M | C 10M | F 10 | F 30 | F 95 |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| AutoGluon | 🥇 | 🥇 | 🥇 | 🥇 | 🟨 2.5% | 🥇 | 🥇 | 🥇 | 🥇 | 🥇 | 🥇 |
| Hand-built ML | 🟨 4.8% | 🟨 2.5% | 🟩 1.6% | 🟩 1.5% | 🟥 17% | 🟨 4.8% | 🟩 0.9% | 🟩 1.0% | 🟥 36% | 🟥 22% | 🟥 17% |
| Vertex AI AutoML | 🟩 1.2% | 🟩 0.1% | 🟨 5.6% | ⬜ | 🥇 | 🟩 0.1% | 🟩 1.2% | ⬜ | 🟥 123% | 🟥 93% | 🟥 87% |
| BigQuery ML | 🟥 11% | 🟥 19% | 🟥 24% | 🟥 26% | 🟨 4.7% | 🟨 3.5% | 🟨 7.4% | 🟨 9.7% | 🟥 26% | 🟥 32% | 🟥 27% |

`R` regression (training rows) · `C` classification (training rows) · `F` forecasting (series).  
🥇 best · 🟩 statistically tied with the best (under the 2% rule) · 🟨 real gap under 10% · 🟥 real gap of 10% or more · ⬜ not run.  
The number is the gap to the best result, as a percentage of that result.

### Charts

**Does AutoML's edge survive as data grows?**

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/gap_dark.svg"><img alt="AutoGluon's lead over the hand-built model shrinks as data grows, regression and classification" src="docs/img/gap_light.svg" width="640"></picture>
</p>

**Accuracy as data grows** (open an SVG directly and hover a point for its value and interval)

<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/scaling_reg_dark.svg"><img alt="Regression MAE by training rows" src="docs/img/scaling_reg_light.svg" width="49%"></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/scaling_clf_dark.svg"><img alt="Classification PR-AUC by training rows" src="docs/img/scaling_clf_light.svg" width="49%"></picture>
</p>
<p align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/scaling_fc_dark.svg"><img alt="Forecasting WAPE by number of series" src="docs/img/scaling_fc_light.svg" width="49%"></picture>
</p>

### Head-to-head at 1M training rows

The one size where all four contenders ran on both tabular tasks. "Real gap vs best?" is the paired test against the top row (`tie` means under the 2% rule or an interval that includes zero). The bar is the gap to the best result as a percentage of that best result, so it differs slightly from the "lead" percentages quoted in the findings, which are measured against the slower contender (for example 17.4% here is the same gap as a 14.8% lead).

**Regression: trip-duration error** (lower is better)

| # | Contender | MAE (min) (95% interval) | Gap to best | Real gap vs best? | Time | Cost |
|---|---|---|---|---|---|---|
| 1 | AutoGluon | **3.162** (3.143 to 3.178) | `·`  | best | 16 min | VM only |
| 2 | Hand-built ML | 3.213 (3.194 to 3.227) | `█` +1.6% | tie | 62 s | $0 |
| 3 | AutoGluon (best quality) | 3.273 (3.253 to 3.288) | `██` +3.5% | yes | 23 min | VM only |
| 4 | Vertex AI AutoML | 3.338 (3.315 to 3.353) | `███` +5.6% | yes | 2.3 h | $21.75 |
| 5 | BigQuery ML | 3.925 (3.901 to 3.943) | `██████████████` +24.1% | yes | 5.2 min | $4.18 |

**Classification: low-tip detection** (higher is better)

| # | Contender | PR-AUC (95% interval) | Gap to best | Real gap vs best? | Time | Cost |
|---|---|---|---|---|---|---|
| 1 | AutoGluon (best quality) | **0.3275** (0.3236 to 0.3317) | `·`  | best | 21 min | VM only |
| 2 | AutoGluon | 0.3271 (0.3227 to 0.3316) | `·` +0.1% | tie | 15 min | VM only |
| 3 | Hand-built ML | 0.3241 (0.3208 to 0.3285) | `██` +1.0% | tie | 45 s | $0 |
| 4 | Vertex AI AutoML | 0.3233 (0.3196 to 0.3276) | `██` +1.3% | tie | 2.3 h | $21.75 |
| 5 | BigQuery ML | 0.3030 (0.2995 to 0.3073) | `██████████████` +7.5% | yes | 4.1 min | $2.42 |

**Forecasting at 95 series** (lower is better; baselines included)

| # | Contender | WAPE (95% interval) | Gap to best | Real gap vs best? |
|---|---|---|---|---|
| 1 | AutoGluon | **0.0763** (0.0719 to 0.0811) | `·`  | best |
| 2 | Hand-built ML | 0.0896 (0.0830 to 0.0966) | `██` +17.4% | yes |
| 3 | BigQuery ML | 0.0969 (0.0908 to 0.1042) | `███` +26.9% | yes |
| 4 | Baseline: seasonal naive | 0.1261 (0.1170 to 0.1340) | `████████` +65.2% | yes |
| 5 | Vertex AI AutoML | 0.1427 (0.1321 to 0.1556) | `███████████` +86.9% | yes |
| 6 | Baseline: 28-day mean | 0.1634 (0.1462 to 0.1807) | `██████████████` +114.0% | yes |

### How accuracy scales with data

<details>
<summary><b>Regression: MAE in minutes, by training rows</b> (best of the four contenders in bold)</summary>

| Contender | 10k | 100k | 1M | 10M |
|---|---|---|---|---|
| AutoGluon | **3.687** | **3.304** | **3.162** | **3.120** |
| Hand-built ML | 3.864 | 3.387 | 3.213 | 3.166 |
| Vertex AI AutoML | 3.733 | 3.309 | 3.338 | n/a |
| BigQuery ML | 4.102 | 3.919 | 3.925 | 3.917 |
| AutoGluon (best quality) | n/a | 3.263 | 3.273 | n/a |
| Baseline: mean / base rate | 8.930 | 8.912 | 8.910 | 8.910 |
| Baseline: linear / logistic | 5.377 | 5.367 | 5.362 | 5.361 |

</details>

<details>
<summary><b>Classification: PR-AUC, by training rows</b> (best of the four contenders in bold)</summary>

| Contender | 10k | 100k | 1M | 10M |
|---|---|---|---|---|
| AutoGluon | 0.292 | **0.311** | **0.327** | **0.337** |
| Hand-built ML | 0.250 | 0.296 | 0.324 | 0.334 |
| Vertex AI AutoML | **0.300** | 0.311 | 0.323 | n/a |
| BigQuery ML | 0.285 | 0.300 | 0.303 | 0.304 |
| AutoGluon (best quality) | n/a | 0.313 | 0.328 | n/a |
| Baseline: mean / base rate | 0.206 | 0.206 | 0.206 | 0.206 |
| Baseline: linear / logistic | 0.264 | 0.266 | 0.265 | 0.266 |

</details>

<details>
<summary><b>Forecasting: WAPE, by number of series</b> (best of the four contenders in bold)</summary>

| Contender | 10 series | 30 series | 95 series |
|---|---|---|---|
| AutoGluon | **0.086** | **0.077** | **0.076** |
| Hand-built ML | 0.118 | 0.094 | 0.090 |
| Vertex AI AutoML | 0.193 | 0.149 | 0.143 |
| BigQuery ML | 0.109 | 0.102 | 0.097 |
| Baseline: seasonal naive | 0.143 | 0.128 | 0.126 |
| Baseline: 28-day mean | 0.205 | 0.169 | 0.163 |

</details>

### What it costs to run

Each cell is regression / classification. Costs are estimates, not invoices: Vertex AI is shown at the $21.75 planning figure (it billed about 14% higher in practice), and BigQuery ML at list price.

| Contender | 1M rows: time | 1M rows: cost | 10M rows: time | 10M rows: peak memory | 10M rows: cost |
|---|---|---|---|---|---|
| AutoGluon | 16 min / 15 min | VM only / VM only | 30 min / 31 min | 16.6 / 14.8 GB | VM only / VM only |
| Hand-built ML | 62 s / 45 s | $0 / $0 | 2.5 min / 2.3 min | 2.6 / 3.3 GB | $0 / $0 |
| Vertex AI AutoML | 2.3 h / 2.3 h | $21.75 / $21.75 | not run / not run | not run | not run / not run |
| BigQuery ML | 5.2 min / 4.1 min | $4.18 / $2.42 | 5.9 min / 6.2 min | managed | $5.44 / $6.07 |

The whole 15-cell AutoGluon VM run was booked at about $2.78. Total cost of the project was about ₹24,000 (roughly $275) of Google Cloud trial credit across both phases, mostly Vertex AI training runs.

<sub>[↑ back to top](#automl-bake-off-when-is-automl-actually-worth-it)</sub>

## Decision guide

| Your situation | Prefer | Why |
|---|---|---|
| Tabular data, up to about 100k rows, little time to tune | **AutoGluon** | Real wins over the hand-built model at 10k and 100k rows on both tasks. No cloud bill. |
| Tabular data, 1M rows or more | **Hand-built boosting**, or **AutoGluon** for the last 1% | Gaps are ties under the 2% rule, but the hand-built model needs a fraction of the time and memory. |
| Many daily time series with strong seasonality | **AutoGluon time series** | Best at 10, 30 and 95 series. Hand-built is second; BigQuery ML ARIMA_PLUS is a cheap third (about $0.02). |
| Data already in BigQuery, SQL-only team | **BigQuery ML** | Flat low cost, lowest tabular accuracy. Accept the trade. |
| You need managed endpoints, a registry and pipelines | **Vertex AI**, for the platform | Not for accuracy: it matched AutoGluon on small tabular data but trailed it at 1M and on forecasting. |

**Or follow the flowchart:**

```mermaid
flowchart TD
    START(["What do you need to predict?"]) --> Q1{"Many daily time series?"}
    Q1 -- "Yes" --> FC["AutoGluon time series<br/>best at 10, 30 and 95 series"]
    FC --> FC2{"SQL-only team, data already in BigQuery?"}
    FC2 -- "Yes" --> FC3["BigQuery ML ARIMA_PLUS<br/>cheap, about 2 cents"]
    Q1 -- "No, tabular" --> Q2{"How many training rows?"}
    Q2 -- "Up to about 100k" --> T1["AutoGluon<br/>real wins, minutes, no cloud bill"]
    Q2 -- "1M or more" --> T2["Hand-built boosting<br/>within about 1.5 percent, 15 to 20 times faster"]
    T2 --> T3{"Need the last 1 percent?"}
    T3 -- "Yes" --> T4["AutoGluon"]
    START --> Q3{"Need managed endpoints, registry and pipelines?"}
    Q3 -- "Yes" --> V["Vertex AI, for the platform<br/>not for accuracy"]
    START --> Q4{"Everything must stay in BigQuery SQL?"}
    Q4 -- "Yes" --> BQ["BigQuery ML<br/>flat cost, lowest tabular accuracy"]
    classDef ag fill:#257de0,stroke:#257de0,color:#ffffff
    classDef hb fill:#f47230,stroke:#f47230,color:#ffffff
    classDef vx fill:#00b894,stroke:#00b894,color:#ffffff
    classDef bq fill:#f2a600,stroke:#f2a600,color:#000000
    class FC,T1,T4 ag
    class T2 hb
    class V vx
    class BQ,FC3 bq
```


<sub>[↑ back to top](#automl-bake-off-when-is-automl-actually-worth-it)</sub>

## Hypotheses (fixed before any result)

| | Hypothesis | Outcome |
|---|---|---|
| H1 | At 100k rows or fewer, hand-built vs AutoML differences lie within noise | **Not supported.** AutoGluon beat hand-built by a real margin at 10k and 100k on both tasks, and in forecasting at 10 and 30 series. |
| H2 | From 1M rows up, AutoGluon best-quality gains 1% to 5% over a tuned boosted model | **Not supported.** The gain shrinks with data and is a tie by 1M. Best-quality was no better than medium. |
| H3 | On real seasonal data, AutoML forecasters beat the 28-day mean and the hand-built model | **Partly supported.** AutoGluon yes; Vertex lost to the hand-built model and to seasonal naive. |
| H4 | BigQuery ML cost grows about linearly and passes the others by 1M rows | **Not supported.** Cost stayed flat from 10k to 10M rows. |
| H5 | The hand-built workflow runs out of 16 GB between 10M rows and 260+ series | **Not reached.** It peaked at 3.3 GB at 10M rows. AutoGluon needed 14.8 to 16.6 GB at 10M. |

<sub>[↑ back to top](#automl-bake-off-when-is-automl-actually-worth-it)</sub>

## Viewing the interactive report

GitHub shows `.html` files as source, not as a page. Two easy ways to see it rendered:

1. **GitHub Pages:** in the repository go to *Settings → Pages*, choose the `main` branch and the `/docs` folder, and open `…/scaling_report.html` on the Pages URL.
2. **Locally:** open `docs/scaling_report.html` in any browser (it is one self-contained file with no network dependencies).

It contains the problem statement, the key findings, the decision table, and charts for the shrinking-edge result, the 1M head-to-head, the scaling curves and the cost table, each with a table view.

<sub>[↑ back to top](#automl-bake-off-when-is-automl-actually-worth-it)</sub>

## Gaps and limits

Read these before trusting any number.

- **One real dataset.** NYC taxi trips for scaling (plus small synthetic data in phase 1). Tabular results may differ on other data.
- **One run per cell.** Intervals capture test-sample noise, not run-to-run variation in training. No seed repeats, because of cost.
- **Vertex AI was run at 1 node-hour only, and never at 10M rows.** A larger budget could change its ranking.
- **Vertex fits on 80% of the rows supplied** (its own 80/10/10 split), and its forecaster is trained once on data to 2019-08-07 and rolled forward, while the others refit per window. Both handicap Vertex.
- **The hand-built model was lightly tuned** (6 configurations). A bigger search could shrink AutoGluon's small-data lead. Not tested.
- **BigQuery ML ran at a fixed 30 iterations**, so its flat accuracy may reflect that budget, not the data.
- **Budgets and losses differ by design.** Read accuracy together with time and cost. BigQuery ML and the hand-built regression train on squared error; Vertex and AutoGluon optimise MAE and PR-AUC directly.
- **Forecasting scope:** daily data, 95 zones, three windows before Thanksgiving 2019, no holiday handling.
- **Effort was not measured.** The original plan also called for lines of code and feature-engineering effort per contender; phase 2 compares accuracy, time, memory and cost only.
- **Costs are estimates.** Vertex and AutoGluon figures are planning numbers, and BigQuery ML is at list price. The billing console is the source of truth.
- **Not re-run in phase 2:** calibration, lift, explainability and error slices (phase 1 has them for its two tasks).

<sub>[↑ back to top](#automl-bake-off-when-is-automl-actually-worth-it)</sub>

## Phase 1 and the MLOps layer

<details>
<summary><b>Phase 1: small synthetic benchmark (thelook_ecommerce)</b></summary>

Two tasks on the public synthetic `bigquery-public-data.thelook_ecommerce` dataset: **A**, 28-day demand forecasting for 26 product categories, and **B**, 90-day repeat-purchase prediction. The data is synthetic, so results demonstrate method and tooling, not real retail behaviour. Headline: nothing separated the tools much, and cost did not buy accuracy.

| Task A: model | WAPE (lower is better) | 95% interval |
|---|---|---|
| Traditional ML (scikit-learn) | 0.262 | 0.242 to 0.287 |
| AutoGluon | 0.263 | 0.242 to 0.289 |
| Baseline: 28-day mean | 0.266 | 0.246 to 0.290 |
| Vertex AI AutoML | 0.282 | 0.265 to 0.301 |
| BigQuery ML | 0.299 | 0.278 to 0.326 |

| Task B: model | PR-AUC (higher is better) | 95% interval |
|---|---|---|
| Registered pipeline champion | 0.369 | 0.350 to 0.391 |
| Vertex AI AutoML | 0.362 | 0.342 to 0.383 |
| Traditional ML (scikit-learn) | 0.355 | 0.336 to 0.380 |
| BigQuery ML | 0.352 | 0.335 to 0.369 |
| AutoGluon | 0.342 | 0.323 to 0.364 |

Estimated cost: about $0 for the hand-built model, $0.09 for AutoGluon, $13.6 for BigQuery ML boosted trees (43 GB billed for a 50,000-row table) and about $44 for the two Vertex AI jobs. Full tables, the multi-metric scorecard and the write-up are in [`docs/results.md`](docs/results.md), [`docs/findings.md`](docs/findings.md) and [`docs/writeup.md`](docs/writeup.md).

</details>

<details>
<summary><b>Architecture</b></summary>

```mermaid
flowchart LR
  subgraph P1[Phase 1: small synthetic data]
    PUB[(thelook_ecommerce)] --> SQL[sql/ snapshot] --> FEAT[(bakeoff_features)]
    FEAT --> PIPE[Vertex Pipeline<br/>validate, train, gate, register]
    PIPE --> REG[(Model Registry<br/>champion / challenger)]
    REG --> BATCH[batch prediction]
    REG --> EP[online endpoint<br/>short-lived demo]
    FEAT --> MON[PSI drift monitor]
  end
  subgraph P2[Phase 2: NYC taxi scaling study]
    TAXI[(NYC taxi trips<br/>public BigQuery)] --> CLEAN[taxi_clean / taxi_daily] --> SAMP[nested samples<br/>fixed test sets]
    SAMP --> C1[Vertex AI AutoML]
    SAMP --> C2[BigQuery ML]
    SAMP --> C3[AutoGluon on a VM]
    SAMP --> C4[Hand-built scikit-learn]
    C1 & C2 & C3 & C4 --> AGG[study/aggregate<br/>identical-cell guard]
    AGG --> PAIR[study/paired<br/>paired bootstrap, 2% rule]
    PAIR --> REP[interactive report + this README]
  end
```

</details>

<details>
<summary><b>MLOps layer</b></summary>

- **Vertex AI Pipelines** (`pipelines/`): validate data contract, train, evaluate, champion/challenger gate, register.
- **Model Registry** with `champion` / `challenger` aliases and metrics stored on each version.
- **Serving:** batch prediction by default; a custom container for a short-lived online endpoint.
- **Drift monitoring** (`pipelines/monitor.py`): population stability index per feature against the training period.
- **Infrastructure as code** (`infra/`): Terraform for the bucket, datasets, registry, service account and IAM (least privilege, no keys).
- **CI/CD** (`.github/workflows/`, [`docs/CICD.md`](docs/CICD.md)): lint, tests, pipeline compile and `terraform validate` on pull requests, and a manually triggered retrain using Workload Identity Federation (the weekly schedule is switched off until the one-time cloud setup is done). Written and validated locally, **never run against a real cloud setup**.
- **AutoML-ops agent** (`agent/`): tools to read results, check drift and start cheap runs behind a cost guardrail.

</details>

<sub>[↑ back to top](#automl-bake-off-when-is-automl-actually-worth-it)</sub>

## Repository map

```
bakeoff/        phase-1 harness: windows, baselines, one scorer, cost ledger, budget guard
contenders/     phase-1 adapters: Vertex AutoML, BigQuery ML, AutoGluon (VM), hand-built ML
study/          phase-2 scaling study: samples, contenders, aggregation, paired tests, report
pipelines/      Vertex AI pipeline, drift monitor, serving image
serving/        online prediction container
agent/          AutoML-ops agent
infra/          Terraform (bucket, datasets, registry, IAM, optional WIF)
sql/            feature queries and data profiling (sql/study for the taxi data)
scripts/        README builder, idle-resource check, helpers
tests/          unit tests
docs/           guide, results, study plan, teardown, CI/CD, interactive report and its data
results/        generated outputs (git-ignored; regenerate with the commands below)
```

Start with [`docs/guide.md`](docs/guide.md) for the full practitioner guide, and [`docs/study_plan.md`](docs/study_plan.md) for the hypotheses and decision rules written before the results.

<sub>[↑ back to top](#automl-bake-off-when-is-automl-actually-worth-it)</sub>

## Reproduce

> [!WARNING]
> Vertex AI AutoML costs roughly **$22 per run** and takes about two hours. Several cells together cost real money. Set a budget alert first, and run `scripts/check_idle.sh` to confirm nothing is billing by the hour. [`docs/TEARDOWN.md`](docs/TEARDOWN.md) removes everything.

```bash
export GCP_PROJECT=<your-gcp-project-id>        # the code reads the project from this variable
uv sync --group mlops --group agent             # Python 3.12 is pinned by .python-version
gcloud auth application-default login
(cd infra && cp terraform.tfvars.example terraform.tfvars && terraform init && terraform apply)

# phase 2: build the data, then run each contender
uv run python -m study.build_samples
uv run python -m study.run_local_all                         # baselines + hand-built model, local, $0
uv run python -m study.bqml tab --sizes 10k,100k,1m,10m      # BigQuery ML (cost is flat, about $2 to $6 per cell)
uv run python -m study.bqml ts                               # ARIMA_PLUS forecasting
uv run python -m study.ag_vm run && uv run python -m study.ag_vm collect   # AutoGluon on a throwaway VM
uv run python -m study.vertex train --cell reg_1m            # about $22 each; see study/vertex.py for all cells
uv run python -m study.vertex predict --cell reg_1m

# analyse and publish
uv run python -m study.aggregate                             # tables, identical-cell guard
uv run python -m study.paired                                # paired bootstrap tests
uv run python -m study.report                                # interactive HTML report
uv run python scripts/build_readme.py                        # regenerate this README from the results

uv run pytest
```

Phase 1 is reproduced with the `bakeoff.*` and `contenders.*` modules (see [`docs/CICD.md`](docs/CICD.md) and the module docstrings).

<sub>[↑ back to top](#automl-bake-off-when-is-automl-actually-worth-it)</sub>

## License

MIT. See [`LICENSE`](LICENSE).

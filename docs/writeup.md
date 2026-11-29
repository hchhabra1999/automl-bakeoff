# What four ML approaches actually cost and score on the same data

I compared Vertex AI AutoML, BigQuery ML, AutoGluon and a hand-built scikit-learn workflow on two tasks, using the public synthetic `thelook_ecommerce` dataset. Every approach was scored by the same code on the same time-ordered splits, with simple baselines and bootstrap intervals. **Because the data is synthetic, treat this as a lesson in method, not a statement about real retail.**

## The setup
- **Task A:** forecast daily demand for 26 product categories, 28 days ahead, over three rolling backtest windows (the last two weeks of the data are excluded: they hold a one-off surge with no precedent in the history).
- **Task B:** predict whether a first-time buyer orders again within 90 days.
- **Baselines:** a 28-day mean and seasonal-naive forecast for A; logistic regression for B.

## What I found
- **Forecasting (Task A): a hand-built scikit-learn model was best, and the gap is small.** Traditional ML scored WAPE 0.262, against 0.266 for a plain 28-day mean (difference -0.004, 95% interval -0.007 to -0.001: clear but only about 1.5%). AutoGluon (0.263) is statistically tied with the mean. **Vertex AI AutoML (0.282) and BigQuery ML (0.299) were significantly worse than the plain mean.**
- **Repeat purchase (Task B): nothing separates the models.** PR-AUC lies between 0.33 and 0.37 for every approach and all intervals overlap. Vertex AutoML has the best ROC-AUC (0.758) and Brier score (0.136); the registered pipeline champion has the best PR-AUC (0.369). Almost all signal is one feature, `days_since_signup`, which permutation importance puts 10 times above any other.
- **Different metrics crown different winners, which is why one number is not enough.** Traditional ML wins every Task A error measure (WAPE, MAE, RMSE, MASE, bias); AutoGluon has the best-calibrated intervals (78% coverage for a nominal 80%) and the steadiest scores across windows; Vertex AutoML is best on Task B ranking and probability quality (ROC-AUC 0.758, KS, log loss, Brier, calibration error); BigQuery ML flags the most true repeaters when only the top 10% are contacted (recall 0.248). Most of these gaps lie inside the bootstrap intervals, so none is a decisive win.
- **Cost did not buy accuracy.** Estimated spend was about $0 for traditional ML, $0.09 for AutoGluon, $13.6 for BigQuery ML boosted trees (43 GB billed for a 50,000-row table) and about $44 for the two Vertex AutoML jobs (charged at the 1-node-hour cap; the real figure may be lower).
- **Uncertainty is where tools differ.** AutoGluon's 80% intervals covered 78% of outcomes; BigQuery ML's covered only 38%, so they are badly overconfident.
- **Most of the engineering effort went into finding bugs, not choosing models.** Testing caught a data-type problem that silently crippled AutoGluon (PR-AUC 0.18 until fixed), two serving-container bugs (request format, and training/serving dtype skew) that would have failed every prediction, and a false drift alarm caused by comparing different calendar months.
- **Disclosure:** the traditional-ML Task B model was revised once after its first test result (0.334) to also tune the number of boosting rounds (now 0.355). Task A was not changed.

## What I would do differently
- Retrain Vertex's forecaster per window so it is not slightly handicapped by being fit once.
- Set the cost guardrails (budget alerts, no idle endpoints) before running anything, not after the first surprise bill line.
- Test the serving path on real rows before running any batch job; that single habit would have saved two failed jobs.

## Reproduce
See the README. The repository contains the SQL, the contenders, the evaluation harness, the pipeline and the Terraform.

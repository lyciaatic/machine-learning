# Member 3 — next-day demand forecasting (retrospective run)

This package contains actual results from the supplied Member 2 feature tables, not synthetic data. The sample is exactly the previously fixed 500 store–product pairs (41,500 rows). The cached CSVs contain 45 fields extracted from the Parquet files. In the current execution environment PyArrow was unavailable; a restricted local decoder extracted the scalar Snappy/Parquet columns, and panel/label/lag checks were performed. The usual PyArrow input path is provided for local use but was not executed in this environment.

## Reproduce
From this folder in a Python 3.12-compatible environment:
```
python -m pip install -r requirements.txt
python run_member3.py --cached
python postprocess.py
```
Or open `Member3_Modeling.ipynb`. To read the original Parquet files instead, put both Parquet files and the matching feature_sets.json in a separate directory and run `python run_member3.py --member2 /path/to/member2`. The supplied cache is for the exact original exports only; regenerate the cache/subgroup inputs if upstream outputs change. Do not mix versions.

## Protocol
- Train: Apr 11–Jun 4; selection: Jun 5–18; calibration: Jun 19–25; test: Jun 26–Jul 2 (2024). This intentionally preserves the prior M3 protocol and differs from the M2 report's internal split. Align in final group report.
- A: Same in-stock training rows, sales target, nested F1/F2/F3. Two expanding-window CV folds tune all models on F1. Select on selection MAE only. Three raw-sales baselines, eight ML combinations. Test evaluated after selection.
- B: RF/F3, same full training rows and parameters, sales vs estimated demand target. Assess both against observed sales on eligible test days; on censored days assess observable lower-bound violations. Do not choose policy based on test results.
- All features from M2; no same-day outcomes or optional context in X. Day-by-day rolling forecasts, no refitting during test.
- `eligible` means stockout_hours == 0 (06:00–22:00 definition), not verified all-24-hour availability. Sales are daily normalized units; out-of-window sales not independently audited here.
- The full official train period was used by M2 to fit its correction/profile. F3 and corrected training labels are retrospective within train/selection/calibration. Internal validation and calibration are NOT strictly as-of. Final test is held out from model fitting as described by M2, but F3 has an upstream temporal limitation; not a fully leakage-free pipeline. Before a confirmatory run, request a correction version fitted only on early history (or fold-wise) and consistent sales window. Do not treat these results as independent confirmation after revising the method on the basis of test results.
- F3 includes cross-store and cross-product lagged aggregates, so incremental gains are for the entire feature block, not correction alone.
- All censored-day accuracy using demand estimates would be proxy agreement, not ground-truth performance. Offshelf is kept for evaluation/annotation only, not as X. All metrics are sample-specific; stockout-day lower-bound violations are not actual stockout probabilities.

## Downstream handoff
`outputs_exploratory/selected_calibration_predictions.csv` and `selected_test_predictions.csv` are RF/F3 fitted on in-stock days (Experiment A), selected by selection MAE. `corrected_target_calibration_predictions.csv` and `corrected_target_test_predictions.csv` are the RF/F3 model trained on M2's demand estimates (Experiment B). Use paired files for the SAME model; do not mix residuals. `y` is observed sales; `residual` is sales-pred only on eligible days. `demand` is M2's estimated demand, not ground truth for stockout days. All 3,500 rows in each period are supplied. Use sample_series.csv to align across team. Confirm whether Member 4 is doing inventory optimization or stockout classification as the latest M2 report differs from the original plan.

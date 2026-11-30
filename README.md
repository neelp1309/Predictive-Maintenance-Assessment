# Predictive Maintenance — Machine Failure Risk & Inspection Strategy

**Assessment 1 | Neel Patel**

## Purpose
Predict rare machine failures for previously unseen machines and turn scores into inspection decisions under an **explicitly hypothetical** cost matrix. The synthetic dataset has no timestamps, so no claim of prospective failure lead time or real-world generalization is made.

## Quick start
Python 3.10+ is recommended. From this directory:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.train --root .
python -m pytest -q tests
jupyter notebook notebooks/Predictive_Maintenance_Analysis.ipynb
```

The notebook executes the training workflow itself and presents the full audit, EDA, model comparison, threshold tuning, calibration, explanations, robustness scenarios, and final findings. Re-run it from top to bottom to reproduce the outputs (training may take a few minutes depending on hardware).

## Structure
- `data/01_predictive_maintenance.csv`: original supplied dataset (no changes).
- `src/pipeline.py`: row-wise features, validation, safe batch prediction.
- `src/train.py`: duplicates, group/random splits, grouped CV, model selection, training-only threshold choice, final holdout evaluation, model persistence, local/global diagnostics.
- `notebooks/Predictive_Maintenance_Analysis.ipynb`: complete, executed analysis and plots.
- `models/failure_risk_pipeline.joblib`: full trained preprocessing + model pipeline.
- `outputs/`: audit, hypothesis tests, feature-leakage table, grouped model comparison, thresholds, holdout predictions/errors, calibration, explanations, evaluation report, monitoring plan, robustness scenarios and executive summary.
- `tests/`: seven automated tests.

## Reusable inference API
```python
import pandas as pd
from src.pipeline import predict_batch
sample = pd.read_csv('data/01_predictive_maintenance.csv').head(3)
result = predict_batch(sample, 'models/failure_risk_pipeline.joblib', threshold=0.27)
print(result)
```
Replace `0.27` with `selected_threshold_on_group_cv` in `outputs/evaluation_summary.json`; threshold is **not a general default**. `predict_batch()` returns `machine_id` if supplied, `failure_probability` (uncalibrated model score), `failure_prediction`, `recommended_action` and `input_flags`. It validates required column names and handles unknown categories/missing sensors. For critical cases, **manual review is safer** than simply trusting an imputed score.

## Design and assumptions
- Prediction target: supplied `failure` label. Machine failure horizon and label provenance are **unknown**; target is not invented or redefined.
- Duplicate records are dropped before all splits; raw source remains unmodified.
- All sensor values are assumed available **before** the operational decision, but there is no timestamp to prove it. See `outputs/feature_availability_table.csv`.
- `machine_id` is only used for group-splitting and display; `failure` is never an input predictor.
- Primary test: 12 held-out machines in GroupShuffleSplit. Training CV: four machine-separated folds. Random stratified comparison is only a secondary diagnostic.
- Dummy, Logistic Regression, Random Forest with and without class weights, Histogram Gradient Boosting and LightGBM are compared using **group-CV average precision**. Fixed reasonable parameters avoid expensive opportunistic tuning. Model selection never uses test labels.
- `class_weight='balanced'` on Logistic Regression and balanced subsamples on Random Forest address imbalance **during training only**. The weighted model may be miscalibrated.
- Cost matrix: false negative INR 5,000; false positive INR 250. These values are **illustrative user-adjustable assumptions**, not company-approved economics or realized savings. Threshold searched on training OOF probabilities only, across 0.05–0.95.
- Features include thermal gap, torque-speed proxy, vibration-speed interaction, wear-per-hour, torque-vibration, temperature-load, and two fixed sensor level indicators. They are descriptive engineering choices, not scientifically validated failure physics.

## Model results and what they mean
See `outputs/group_cv_model_comparison.csv`, `outputs/evaluation_summary.json`, `outputs/evaluation_report.md`, and one-page `outputs/executive_summary.md` for exact empirical values. Absolute PR-AUC can be low even if a model provides useful ranking with rare events; compare to the prevalence baseline and consider inspection capacity. Scores are not guaranteed calibrated failure probabilities.

## Input validation / safety
Schema failures raise clear exceptions. Unknown `machine_type` is mapped to `UNKNOWN` and encoded using `handle_unknown='ignore'`; missing/negative sensor values become missing, are flagged, and are imputed by training medians. Physically extreme out-of-range values are also set missing by conservative bounds. A model score with missing critical sensors is not safety clearance; adopt an explicit abstention/manual-review policy before deployment.

## Monitoring and limitations
- Daily schema, sensor-null rates, out-of-range flags, input score distributions.
- Weekly inspection alert volumes, score shifts and machine-type segments.
- With matured failure labels: PR-AUC, recall, precision, Brier calibration, FN/FP costs and subgroup fairness/coverage.
- Investigate sustained alert-rate doubling or significant drift; retrain only with sufficient, verified new labels and machine/time-aware evaluation.
- Limitations: synthetic dataset; no timestamps; no actual maintenance outcomes or failure horizon; 60 machines; potentially biased, uncalibrated probabilities; hand-assumed cost matrix; no independent prospective validation.

**Important:** Assessors permit open resources, but all implementation and limitations must be explainable, reproducible, and defensible in a live follow-up.

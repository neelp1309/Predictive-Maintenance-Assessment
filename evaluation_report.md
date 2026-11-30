# Predictive Maintenance — Evaluation and Decision Report

## Objective and data boundary
Predict failure for machines not observed during training, and recommend inspection based on expected costs. This **synthetic** dataset has no event timestamps or timestamps for sensor observations; thus temporal forecast validity cannot be demonstrated. Repeated `machine_id` values are only used as grouping identifiers and excluded from input features. Exactly 100 duplicate rows are removed before splitting.

## Data audit
- Input records: 12,100; post-deduplication: 12,000.
- Machines: 60 unique; failure prevalence: 8.53% after deduplication.
- Missing values (raw): machine_type: 48, torque_Nm: 147, vibration_mm_s: 96.
- Nonnegative physical measures have no negative records in the raw data. Flags and conservative plausibility checks are applied at inference.
- `machine_id` is dangerous as a predictive identifier: it can cause memorization and optimistic scores for unseen machines.

## Tested descriptive hypotheses — observational, not causal
| hypothesis                                                        |   high_n |   high_failure_rate |   lower_n |   lower_failure_rate |   rate_difference_pp |
|:------------------------------------------------------------------|---------:|--------------------:|----------:|---------------------:|---------------------:|
| Higher vibration (>=3.5 mm/s) associates with higher failure rate |     1516 |               0.156 |     10484 |                0.075 |                8.061 |
| Higher tool wear (>=200 min) associates with higher failure rate  |     2427 |               0.19  |      9573 |                0.059 |               13.176 |
| Higher torque (>=50 Nm) associates with higher failure rate       |     2440 |               0.132 |      9560 |                0.073 |                5.916 |
| Higher thermal gap (>=12 C) associates with higher failure rate   |     1879 |               0.08  |     10121 |                0.086 |               -0.58  |

The high/low thresholds were chosen as simple descriptive thresholds, not learned on outcome labels. All associations are vulnerable to confounding and synthetic-data effects.

## Leakage-safe validation
- **Primary:** 80/20 GroupShuffleSplit by machine; 48 training machines and 12 unseen holdout machines. Inside training, 4-fold GroupKFold produces out-of-fold probabilities for comparison and threshold selection. Holdout is not used to choose a model or threshold.
- **Comparator:** 80/20 stratified random split; this can place the same machine in train and test and is not a valid claim of unseen-machine performance.
- The dataset lacks timestamps. Neither strategy proves real forward-in-time failure prediction.
- Numeric median imputation, scaling and categorical encoding are fitted **inside** the pipeline, independently for each CV training fold.

## Model comparison (out-of-fold training estimates at threshold 0.5)
| model                      |   pr_auc |   roc_auc |    f1 |   brier |
|:---------------------------|---------:|----------:|------:|--------:|
| Logistic Regression        |    0.238 |     0.769 | 0.277 |   0.198 |
| LightGBM                   |    0.224 |     0.753 | 0.035 |   0.072 |
| Histogram GB               |    0.222 |     0.753 | 0.033 |   0.072 |
| Random Forest (unweighted) |    0.217 |     0.744 | 0.01  |   0.072 |
| Random Forest              |    0.213 |     0.749 | 0.274 |   0.101 |
| Dummy (prior)              |    0.084 |     0.493 | 0     |   0.078 |

Selection criterion: highest group-CV **average precision (PR-AUC)** among non-dummy candidates. Random Forest is compared with and without `class_weight='balanced_subsample'`; Logistic Regression also uses class weights. Class weights can change probability calibration and require care in operational scoring.

## Final holdout evaluation
Selected model: **Logistic Regression**; threshold **0.38** (chosen on grouped training out-of-fold predictions).

| Metric | Grouped holdout |
|---|---:|
| Average precision (PR-AUC) | 0.257 |
| ROC-AUC | 0.782 |
| Precision | 0.148 |
| Recall | 0.857 |
| F1 | 0.252 |
| Accuracy (not main metric) | 0.559 |
| Brier score | 0.194 |
| TN / FP / FN / TP | 1177 / 1040 / 30 / 180 |

Observed final holdout rate: 8.65%. A dummy all-negative model could achieve high accuracy without detecting any failure. Therefore accuracy is insufficient; PR-AUC and missed-failure costs are more meaningful.

## Decision threshold and costs
Illustrative costs (NOT supplied by assessment): False positive / unnecessary inspection = **INR 250**; false negative / missed failure = **INR 5,000**. A false positive may trigger unnecessary inspection; false negative may mean unplanned failure. Total estimated cost = 250×FP + 5000×FN. No causal or actual financial saving is claimed.

Threshold chosen by minimizing these costs across 0.05–0.95 on training out-of-fold predictions. Example sensitivity values:

|   threshold |        cost |   precision |   recall |   inspection_rate |
|------------:|------------:|------------:|---------:|------------------:|
|        0.1  | 2.02875e+06 |       0.092 |    0.993 |             0.919 |
|        0.25 | 1.68475e+06 |       0.118 |    0.937 |             0.677 |
|        0.4  | 1.66275e+06 |       0.148 |    0.83  |             0.477 |
|        0.55 | 1.89525e+06 |       0.191 |    0.678 |             0.302 |
|        0.75 | 3.0245e+06  |       0.285 |    0.293 |             0.087 |
|        0.9  | 4.01125e+06 |       0.324 |    0.015 |             0.004 |

Held-out cost at selected threshold: **INR 410,000** vs **INR 418,750** at 0.5. Grouped holdout comparison is descriptive, not an unbiased cost-optimization estimate for all possible cost scenarios.

**Calibration caveat:** Brier=0.194; see `calibration_bins.csv`. Class weighting can degrade calibration. These are model scores, and their numeric values should **not** be interpreted as certified failure probabilities without proper independent calibration checks. Better calibration would need group-safe calibration on a training-only validation segment and enough positive events; this is future work.

## Error analysis
- False negatives: 30 missed failures. Investigate sensor overlap between failed and healthy machines and borderline scores; more complete failure histories, operating context and timestamped vibration spectra could help.
- False positives: 1040 extra inspection flags. Investigate elevated loads/vibration in healthy records; inspection capacity could be strained.
- Individual row details and high-risk examples: `holdout_errors.csv`. This is observational, not a causal diagnosis.

## Explainability
`global_permutation_importance.csv` gives held-out PR-AUC decrease when one input is permuted. `local_explanations.json` gives two local **what-if sensitivity** explanations (low and high predicted risk) by substituting a feature with a training reference value. These are **not SHAP**, not causal attribution, and can produce unrealistic combinations for correlated sensor features. Correlated inputs can share attribution, depressing permutation importance.

## Robustness and inference
`predict_batch()` performs named-field/schema checks, median imputation and unknown machine type handling. `robustness_results.csv` records behavior for missing sensor, new category, high-but-plausible sensor levels and negative measurements; invalid negatives are flagged and treated as missing, not silently trusted. Out-of-range numeric sensor values are imputed using conservative plausibility checks. In a production safety-critical system, invalid sensor signals may warrant a manual review rather than a normal-risk prediction.

## Monitoring plan
1. Daily: schema failures, missing sensor proportions, unknown machine types, min/max and quantile shifts, input_flags counts.
2. Weekly: predicted-risk score distribution, percentage flagged for inspection, operational capacity and alert-volume deviations; trigger review if alert rate doubles relative to a stable rolling baseline.
3. After labels mature: monitor PR-AUC, recall of actual failures, precision, Brier/calibration, false negatives, and subgroup results per machine type and new vs existing machine populations.
4. Investigate PSI > 0.2 (heuristic, not a universal threshold), substantial recall decline, or sustained operational cost deterioration; retrain only after root-cause review, adequate labeled data, and a new grouped/time-aware validation.

## Limitations
Synthetic measurements, absent timestamps, limited unique machines, possible sensor measurement at/after failure (not verifiable), assumed costs, uncalibrated scores, no real physical failure lead time, and small unseen-machine holdout. Do not claim production readiness without additional data and safety review.

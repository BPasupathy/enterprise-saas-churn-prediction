# Enterprise SaaS Churn Risk — Capstone Project 24.1

**Author:** Pasupathy Balagurunathan  
**Assignment:** Required Capstone Project 24.1 — Final Report

[Open the interactive dashboard](https://enterprise-saas-churn-prediction-bpasupathy.vercel.app)

## Executive summary

This project demonstrates a complete churn-analysis workflow using 3,000 **synthetic** SaaS accounts. It covers exploratory analysis, feature preparation, model comparison, statistical analysis and a capacity-based account-review policy.

**Critical interpretation:** the target is not independently observed customer churn. The generator creates a probability using a known logistic formula and then samples the binary label from that probability. Logistic Regression is therefore structurally aligned with the label-generation process and is expected to perform strongly. The project is best understood as recovering a deliberately programmed pattern—not proving that these relationships predict real customer behaviour.

## Business problem and research question

Churn and downgrade can reduce recurring revenue and customer lifetime value. Customer Success teams need a repeatable way to prioritize proactive account reviews.

**Research question:** Can account profile, product adoption, engagement and value-realization indicators rank simulated churn outcomes, and how might that ranking be translated into a review policy constrained by Customer Success capacity?

## Data design and synthetic target

The dataset contains 3,000 generated accounts with account tier, ARR, tenure, license utilization, DAU/MAU, module usage, API activity, QBR attendance, CSAT, KPI milestone achievement, workflows, support cases and days to renewal.

In `scripts/generate_synthetic_dataset.py`, the target probability is generated from this logistic score:

```python
logit = (
    -0.5
    + 5.0 * (0.5 - utilization)
    + 2.5 * (0.35 - dau_mau)
    + 0.8 * (3 - csat)
    + 0.4 * (2 - qbr_attendance)
    + 1.5 * (0.35 - kpi_achievement)
    + 0.025 * support_cases
    - 0.006 * days_to_renewal
    + 0.5 * (customer_tier == "SMB")
    + 0.25 * (tenure_months < 12)
)
probability = 1 / (1 + np.exp(-logit))
churned = rng.binomial(1, probability)
```

The probability is transformed through a logistic function and a Bernoulli draw introduces randomness. The same broad indicators are subsequently supplied to the classifiers. Consequently:

- Logistic Regression is close to the mathematical form used to create the target.
- The large permutation importance of utilization and CSAT is consistent with the coefficients in the generator.
- The results do not demonstrate causal effects or generalization to real SaaS portfolios.
- Missing values are injected into selected fields after label generation; preprocessing imputes them within the model pipeline.

A stronger future simulation could add nonlinear interactions, latent/unobserved customer factors, time-dependent behaviour, measurement noise and a temporal renewal process. The current capstone retains the existing synthetic dataset for reproducibility and transparent method evaluation.

## Exploratory analysis

### Target distribution and customer tier

![Churn distribution and tier analysis](images/eda_target_and_tier.png)

The generated sample contains 458 churn-positive accounts and 2,542 retained accounts (15.3% simulated churn). The class imbalance makes accuracy alone inadequate; Average Precision, recall and precision are more informative for ranking and intervention planning. Tier-level differences are part of the simulated data and should not be treated as industry benchmarks.

### Numeric distributions

![Numeric feature distributions](images/eda_numeric_distributions.png)

The distributions show variation in adoption, engagement, customer experience and commercial scale. They are useful for detecting skew, outliers and feature ranges before modeling. They describe this generated sample only.

### Correlation structure

![Correlation heatmap](images/eda_correlation_heatmap.png)

Adoption measures are related by construction (for example, utilization influences DAU/MAU and module usage). Correlated inputs can share or mask permutation importance; importance values should not be read as independent causal effects.

## Modeling approach

The original notebook workflow uses a stratified train/holdout split, pipeline-based imputation and encoding, stratified 3-fold cross-validation, GridSearchCV and Average Precision for model selection. The holdout set is reserved for final evaluation.

### Cross-validation results (existing notebook run)

| Model | Mean CV Average Precision |
|---|---:|
| Logistic Regression | **0.642** |
| Hist Gradient Boosting | 0.596 |
| Random Forest | 0.587 |
| Decision Tree | 0.523 |

### Holdout results (source of truth: `data/processed/holdout_model_metrics.csv`)

| Model | Precision | Recall | F1 | Average Precision | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.438 | **0.837** | 0.575 | **0.650** | **0.898** |
| Hist Gradient Boosting | **0.656** | 0.457 | 0.538 | 0.618 | 0.886 |
| Random Forest | 0.497 | 0.815 | **0.617** | 0.603 | 0.884 |
| Decision Tree | 0.361 | 0.663 | 0.467 | 0.463 | 0.816 |

The Logistic Regression model ranks first by cross-validation Average Precision and has the strongest holdout recall and Average Precision. Random Forest has the highest F1; Hist Gradient Boosting has the highest precision. At a 0.50 threshold, Logistic Regression's recall of 0.837 means it identifies many simulated churners, while precision of 0.438 means more than half of the flagged accounts are not churn-positive. This trade-off motivates a capacity-based review policy rather than blindly applying a universal probability threshold.

![Holdout model comparison](images/model_comparison.png)

The chart compares precision, recall, F1, Average Precision and ROC-AUC across the four models. It highlights why no single threshold metric should be interpreted in isolation.

![Confusion matrix and precision-recall curve](images/model_confusion_and_pr_curve.png)

The confusion matrix makes false positives and false negatives explicit at the default threshold. The precision-recall curve shows the precision/recall trade-off as the threshold changes; operational selection should reflect review capacity and the relative cost of missed churn.

### Model interpretation

![Permutation importance](images/feature_importance.png)

Top permutation-importance drivers in the existing run:

1. License utilization (0.186)
2. CSAT (0.158)
3. QBR attendance (0.038)
4. Days to renewal (0.019)
5. Customer tier (0.019)

The top two signals dominate the selected model's holdout Average Precision. This is consistent with the synthetic target formula, which assigns substantial coefficients to utilization and CSAT. Permutation importance measures predictive reliance in this particular model and sample; it does not establish causality.

## Baseline and capacity-based evaluation

To make the evaluation more decision-oriented, the supplementary script `scripts/capstone_business_evaluation.py` adds:

- A naive `DummyClassifier(strategy="most_frequent")` reference.
- Wider hyperparameter grids for Logistic Regression, Decision Tree, Random Forest and HistGradientBoosting.
- Training-only stratified cross-validation with Average Precision model selection.
- A fixed top-10% review-capacity policy applied once to the holdout ranking.
- Account-level risk bands and output files for churner capture and ARR exposure.
- Illustrative 10%, 20% and 30% intervention-success scenarios, explicitly labelled assumptions.

Run it from the repository root:

```bash
python -m pip install -r requirements.txt
python scripts/capstone_business_evaluation.py
```

It writes:
- `data/processed/capacity_model_metrics.csv`
- `data/processed/holdout_account_risk_ranking.csv`
- `data/processed/capacity_review_summary.csv` and `.json`
- `data/processed/retention_value_scenarios.csv`
- `images/capacity_arr_capture.png`

### Executed results

The supplementary script was executed successfully against the retained 3,000-row synthetic dataset (80/20 stratified split; 600 holdout accounts). Model selection used 3-fold stratified CV on the training partition only. The top-10% policy was then applied to the holdout ranking.

| Model | CV Average Precision | Holdout Precision | Holdout Recall | Holdout F1 | Holdout Average Precision |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | **0.642** | 0.455 | **0.880** | 0.600 | **0.648** |
| Hist Gradient Boosting | 0.622 | **0.683** | 0.446 | 0.539 | 0.648 |
| Random Forest | 0.599 | 0.537 | 0.707 | **0.610** | 0.605 |
| Decision Tree | 0.526 | 0.361 | 0.663 | 0.467 | 0.463 |
| Dummy (most frequent) | — | 0.000 | 0.000 | 0.000 | 0.153 |

At 10% review capacity, the model ranked 60 of 600 holdout accounts for CSM review. Of 92 actual simulated churners, 41 were in the top-ranked group: **68.3% precision and 44.6% churner capture**. Those 41 accounts represented **$17.42M of the $50.19M total holdout churn ARR exposure**, or **34.7% of churn ARR exposure**.

| Assumed intervention success | Illustrative potential retained ARR |
|---:|---:|
| 10% | $1.74M |
| 20% | $3.48M |
| 30% | $5.23M |

These intervention values are sensitivity scenarios only. They are not measured retention outcomes, and no claim is made that the flagged ARR would actually be saved. The 10% rule is a fixed capacity policy; the final holdout was not used to tune a probability threshold. Full outputs are committed in `data/processed/capacity_*.csv`, `capacity_review_summary.json` and `retention_value_scenarios.csv`.

The top-10% policy is a fixed operating-capacity rule, not a probability threshold tuned on the holdout. It reports (a) the number and percentage of holdout churners captured, (b) ARR belonging to captured churn-positive accounts, and (c) the share of all holdout churn ARR identified. **Identified churn ARR is exposure, not retained revenue.** The scenario table multiplies identified churn ARR by assumed intervention success rates; these are sensitivity scenarios, not observed lift, realized savings or causal estimates. Net value requires separately measured intervention cost.

### Proposed Customer Success review policy

| Risk rank / capacity | Suggested motion | Required evidence / action |
|---|---|---|
| Top 10% | Named CSM-led review; executive sponsor for material ARR; retention plan | Validate adoption blockers, sponsor health, unresolved support, value gaps and renewal plan |
| Next 20% | Targeted adoption and value-realization intervention | Review utilization, QBR participation, KPI milestones and service trends |
| Remaining 70% | Standard engagement and automated monitoring | Re-score on a defined cadence and escalate on material signal changes |

Within each band, prioritize by ARR at risk, renewal proximity and strategic importance. The risk score is a triage aid; CSMs must validate the account context before intervention.

## Inferential analysis

Notebook 04 uses chi-square tests for categorical associations and Mann–Whitney U tests for selected numeric comparisons. Customer tier is statistically associated with the generated label (p approximately 0.0056), but Cramér's V is small (approximately 0.059). Industry and region are not statistically significant in the current run. Selected numeric signals differ between generated classes. These are exploratory, unadjusted tests on synthetic data and should not be interpreted as evidence of real customer behaviour.

## Five reviewer observations — response

1. **Synthetic design and model alignment:** explicitly documented the logistic target-generation formula, the coefficient alignment and the interpretation as recovery of a known simulation pattern. Dataset retained as requested.
2. **Metric consistency:** README holdout metrics now match `holdout_model_metrics.csv` to three decimals. The CSV is the source of truth. The dashboard's holdout values should use the same values.
3. **Charts and interpretation:** existing EDA and model charts are embedded above with a short explanation of what each shows and what it does—and does not—mean.
4. **Modeling depth and capacity:** added a supplementary reproducible evaluation script with a naive baseline, wider grids, training-only CV selection and top-10% holdout review analysis.
5. **Business-specific application:** added a tiered CS review policy, captured churner and ARR exposure measures, and clearly labelled intervention-success estimates as hypothetical scenarios.

## Limitations and next steps

- Synthetic labels and features limit external validity; no production claim is made.
- The current random split does not represent forecasting into a future renewal period.
- A real deployment requires historical account snapshots, observation windows, outcome windows, leakage controls and temporal backtesting.
- Evaluate calibration and stability by tier, region, industry and ARR segment.
- Run a controlled pilot with a comparison group to estimate incremental retention lift, intervention cost and net retained ARR.
- Consider richer simulation with interactions, latent factors and time dependence if the capstone is extended beyond this controlled exercise.

## Repository structure

```text
enterprise-saas-churn-prediction/
├── README.md
├── app/                         # Next.js dashboard
├── data/
│   ├── raw/                     # Generated synthetic account data
│   └── processed/               # Metrics and analytical outputs
├── images/                      # Charts embedded in this report
├── notebooks/
│   ├── 01_business_understanding_and_eda.ipynb
│   ├── 02_feature_preparation.ipynb
│   ├── 03_model_training_and_evaluation.ipynb
│   └── 04_inferential_analysis.ipynb
└── scripts/
    ├── generate_synthetic_dataset.py
    └── capstone_business_evaluation.py
```

## Notebooks

- [01 — Business understanding and EDA](notebooks/01_business_understanding_and_eda.ipynb)
- [02 — Feature preparation](notebooks/02_feature_preparation.ipynb)
- [03 — Model training and evaluation](notebooks/03_model_training_and_evaluation.ipynb)
- [04 — Inferential analysis](notebooks/04_inferential_analysis.ipynb)


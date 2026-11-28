"""Capacity-based churn evaluation on the synthetic SaaS dataset.

Run from repository root:
    python scripts/capstone_business_evaluation.py

The holdout set is untouched during model selection. The top-10% review
capacity is applied only after selecting the model on training CV results.
"""
from pathlib import Path
import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, f1_score, precision_score, recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/enterprise_saas_churn_synthetic.csv"
OUT = ROOT / "data/processed"
IMG = ROOT / "images"
OUT.mkdir(parents=True, exist_ok=True)
IMG.mkdir(parents=True, exist_ok=True)
if not DATA.exists():
    raise FileNotFoundError(
        f"{DATA} not found. Run: python scripts/generate_synthetic_dataset.py"
    )

df = pd.read_csv(DATA)
target = "churned"
arr_col = "annual_recurring_revenue_usd"
X = df.drop(columns=[target, "account_id"])
y = df[target].astype(int)
num = X.select_dtypes(exclude="object").columns.tolist()
cat = X.select_dtypes(include="object").columns.tolist()
prep = ColumnTransformer([
    ("num", Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]), num),
    ("cat", Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]), cat),
])
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, df.index, test_size=0.20, stratify=y, random_state=42
)
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

# A naive most-frequent classifier provides a minimum reference point.
baseline = Pipeline([
    ("preprocess", prep),
    ("model", DummyClassifier(strategy="most_frequent")),
])
baseline.fit(X_train, y_train)
base_prob = baseline.predict_proba(X_test)[:, 1]
base_pred = baseline.predict(X_test)
rows = [{
    "model": "Dummy (most frequent)",
    "cv_average_precision": np.nan,
    "precision": precision_score(y_test, base_pred, zero_division=0),
    "recall": recall_score(y_test, base_pred, zero_division=0),
    "f1": f1_score(y_test, base_pred, zero_division=0),
    "average_precision": average_precision_score(y_test, base_prob),
    "roc_auc": np.nan,
    "best_params": "strategy=most_frequent",
}]

models = {
    "Logistic Regression": (
        LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42),
        {"model__C": [0.01, 0.1, 1.0, 10.0],
         "model__solver": ["lbfgs"]},
    ),
    "Decision Tree": (
        DecisionTreeClassifier(class_weight="balanced", random_state=42),
        {"model__max_depth": [3, 5, 8, None],
         "model__min_samples_leaf": [5, 10, 25],
         "model__criterion": ["gini", "entropy"]},
    ),
    "Random Forest": (
        RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=1),
        {"model__n_estimators": [100, 200],
         "model__max_depth": [6, 12, None],
         "model__min_samples_leaf": [5, 10],
         "model__max_features": ["sqrt", 0.8]},
    ),
    "Hist Gradient Boosting": (
        HistGradientBoostingClassifier(random_state=42),
        {"model__learning_rate": [0.03, 0.05, 0.1],
         "model__max_iter": [80, 150],
         "model__max_leaf_nodes": [7, 15, 31],
         "model__l2_regularization": [0.0, 1.0]},
    ),
}
searches = {}
for name, (estimator, grid) in models.items():
    pipe = Pipeline([("preprocess", prep), ("model", estimator)])
    search = GridSearchCV(
        pipe, grid, scoring="average_precision", cv=cv,
        n_jobs=-1, refit=True, return_train_score=False,
    )
    search.fit(X_train, y_train)
    searches[name] = search
    model = search.best_estimator_
    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.50).astype(int)
    rows.append({
        "model": name,
        "cv_average_precision": search.best_score_,
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "average_precision": average_precision_score(y_test, prob),
        "roc_auc": roc_auc_score(y_test, prob),
        "best_params": json.dumps(search.best_params_, sort_keys=True),
    })

metrics = pd.DataFrame(rows).sort_values(
    "cv_average_precision", ascending=False, na_position="last"
)
metrics.to_csv(OUT / "capacity_model_metrics.csv", index=False)

# Select by training-only cross-validation; evaluate the top-decile policy once.
best_name = max(searches, key=lambda name: searches[name].best_score_)
best_model = searches[best_name].best_estimator_
test_prob = best_model.predict_proba(X_test)[:, 1]
holdout = df.loc[idx_test, ["account_id", arr_col, target]].copy()
holdout["predicted_churn_probability"] = test_prob
holdout = holdout.sort_values("predicted_churn_probability", ascending=False).reset_index(drop=True)
holdout["risk_rank"] = np.arange(1, len(holdout) + 1)
n_review = max(1, int(np.ceil(0.10 * len(holdout))))
holdout["review_band"] = np.select(
    [holdout["risk_rank"] <= n_review,
     holdout["risk_rank"] <= int(np.ceil(0.30 * len(holdout)))],
    ["High: top 10%", "Medium: next 20%"],
    default="Standard: remaining 70%",
)
holdout["selected_for_top10_review"] = holdout["risk_rank"] <= n_review
holdout.to_csv(OUT / "holdout_account_risk_ranking.csv", index=False)

selected = holdout[holdout["selected_for_top10_review"]]
actual_churners = holdout[holdout[target] == 1]
captured_churners = selected[selected[target] == 1]
total_churn_arr = actual_churners[arr_col].sum()
captured_churn_arr = captured_churners[arr_col].sum()
summary = {
    "selected_model": best_name,
    "selection_metric": "3-fold training CV Average Precision",
    "holdout_accounts": int(len(holdout)),
    "review_capacity_pct": 10.0,
    "accounts_reviewed": int(len(selected)),
    "actual_churners_in_holdout": int(len(actual_churners)),
    "churners_captured_in_top10": int(len(captured_churners)),
    "top10_precision": float(captured_churners.shape[0] / len(selected)),
    "churner_capture_rate": float(captured_churners.shape[0] / len(actual_churners)) if len(actual_churners) else 0.0,
    "total_holdout_churn_arr_usd": float(total_churn_arr),
    "top10_captured_churn_arr_usd": float(captured_churn_arr),
    "churn_arr_capture_rate": float(captured_churn_arr / total_churn_arr) if total_churn_arr else 0.0,
    "assumption_note": "Captured churn ARR is exposure identified, not retained ARR or causal impact.",
}
(OUT / "capacity_review_summary.json").write_text(json.dumps(summary, indent=2))
pd.DataFrame([summary]).to_csv(OUT / "capacity_review_summary.csv", index=False)

# Illustrative intervention scenarios are assumptions, not model outputs.
scenario_rows = []
for success_rate in (0.10, 0.20, 0.30):
    scenario_rows.append({
        "assumed_intervention_success_rate": success_rate,
        "identified_churn_arr_usd": captured_churn_arr,
        "illustrative_potential_retained_arr_usd": captured_churn_arr * success_rate,
        "note": "Scenario only; validate intervention lift in a controlled pilot.",
    })
pd.DataFrame(scenario_rows).to_csv(OUT / "retention_value_scenarios.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(["All holdout churn ARR", "Top-10 captured churn ARR"],
       [total_churn_arr, captured_churn_arr])
ax.set_ylabel("ARR exposure (USD)")
ax.set_title("Churn ARR exposure identified by a 10% review-capacity policy")
ax.ticklabel_format(axis="y", style="plain")
fig.tight_layout()
fig.savefig(IMG / "capacity_arr_capture.png", dpi=160)
plt.close(fig)

print("Selected model:", best_name)
print(metrics.to_string(index=False))
print("\nTop-10% review policy:")
for key, value in summary.items():
    print(f"{key}: {value}")
print("\nWrote capacity metrics, account ranking, value scenarios and chart.")

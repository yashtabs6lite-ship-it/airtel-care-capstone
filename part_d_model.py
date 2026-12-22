import pandas as pd
import numpy as np
import json

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score

Path("outputs").mkdir(exist_ok=True)

# Load subscriber features
df = pd.read_csv("outputs/subscriber_features.csv")

# Candidate features
numeric_candidates = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb"
]

categorical_candidates = ["line", "contract"]

candidates = numeric_candidates + categorical_candidates

# Fill missing ticket counts with zero
df["tickets_90d"] = df["tickets_90d"].fillna(0)
df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

# Target
y = df["churned"].astype(int)

# Encode categorical columns
X = pd.get_dummies(
    df[candidates],
    columns=["line", "contract"],
    drop_first=True
).astype(float)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Lazy baseline: predict no churn for everyone
lazy_predictions = np.zeros(len(y_test), dtype=int)

lazy_accuracy = accuracy_score(y_test, lazy_predictions)
lazy_recall = recall_score(
    y_test,
    lazy_predictions,
    zero_division=0
)

# Save results
baseline = {
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "train_churners": int(y_train.sum()),
    "test_churners": int(y_test.sum()),
    "lazy_accuracy": round(float(lazy_accuracy), 4),
    "lazy_recall": float(lazy_recall)
}

with open("outputs/split_and_baseline.json", "w") as file:
    json.dump(baseline, file, indent=4)

print("\nSPLIT AND BASELINE RESULTS")
print(json.dumps(baseline, indent=4))

print("\nEncoded feature count:", X.shape[1])
print("\nTask D1 completed successfully!")

# ==============================
# PART D2: LEAKAGE DETECTION
# ==============================

from sklearn.metrics import roc_auc_score

leakage_df = pd.read_csv("outputs/subscriber_features.csv")
leakage_df["tickets_90d"] = leakage_df["tickets_90d"].fillna(0)

leakage_df["high_priority_tickets"] = (
    leakage_df["high_priority_tickets"].fillna(0)
)

leakage_df["avg_resolution_hours"] = (
    leakage_df["avg_resolution_hours"].fillna(
        leakage_df["avg_resolution_hours"].median()
    )
)

leakage_features = numeric_candidates + [
    "retention_offer_declined",
    "cancellation_reason"
]

leakage_results = []

for feature in leakage_features:

    values = leakage_df[feature]

    if feature == "cancellation_reason":
        values = values.notna().astype(int)

    auc = roc_auc_score(
        leakage_df["churned"],
        values
    )

    auc = max(auc, 1 - auc)

    leakage_results.append({
        "feature": feature,
        "single_feature_auc": round(float(auc), 4),
        "flagged": bool(auc >= 0.90)
    })

leakage_output = pd.DataFrame(leakage_results)

leakage_output = leakage_output.sort_values(
    "single_feature_auc",
    ascending=False
)

leakage_output.to_csv(
    "outputs/leakage_scan.csv",
    index=False
)

print("\nLEAKAGE DETECTION RESULTS")
print(leakage_output.to_string(index=False))

print("\nTask D2 completed successfully!")

# ==============================
# PART D3: LEAKAGE MODEL COMPARISON
# ==============================

from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# Clean model (without leakage features)
clean_model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

clean_model.fit(X_train, y_train)

clean_probabilities = clean_model.predict_proba(X_test)[:, 1]

clean_auc = roc_auc_score(y_test, clean_probabilities)

# Leaky model (includes leakage features)
leaky_df = pd.read_csv("outputs/subscriber_features.csv")

leaky_df["tickets_90d"] = leaky_df["tickets_90d"].fillna(0)
leaky_df["high_priority_tickets"] = leaky_df["high_priority_tickets"].fillna(0)

leaky_df["avg_resolution_hours"] = (
    leaky_df["avg_resolution_hours"].fillna(
        leaky_df["avg_resolution_hours"].median()
    )
)

leaky_X = pd.get_dummies(
    leaky_df[candidates],
    columns=["line", "contract"],
    drop_first=True
).astype(float)

leaky_X["retention_offer_declined"] = (
    leaky_df["retention_offer_declined"].fillna(0)
)

leaky_X["cancellation_reason"] = (
    leaky_df["cancellation_reason"].notna().astype(int)
)

leaky_X_train, leaky_X_test, _, _ = train_test_split(
    leaky_X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

leaky_model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

leaky_model.fit(leaky_X_train, y_train)

leaky_probabilities = leaky_model.predict_proba(leaky_X_test)[:, 1]

leaky_auc = roc_auc_score(y_test, leaky_probabilities)

# Coefficient comparison
clean_coefficients = clean_model.named_steps["logisticregression"].coef_[0]
leaky_coefficients = leaky_model.named_steps["logisticregression"].coef_[0]

clean_max = np.max(np.abs(clean_coefficients))
clean_median = np.median(np.abs(clean_coefficients))

leaky_max = np.max(np.abs(leaky_coefficients))
leaky_median = np.median(np.abs(leaky_coefficients))

comparison = pd.DataFrame([
    {
        "variant": "clean",
        "test_auc": round(float(clean_auc), 4),
        "largest_abs_coefficient": round(float(clean_max), 4),
        "median_abs_other_coefficients": round(float(clean_median), 4)
    },
    {
        "variant": "with_leaks",
        "test_auc": round(float(leaky_auc), 4),
        "largest_abs_coefficient": round(float(leaky_max), 4),
        "median_abs_other_coefficients": round(float(leaky_median), 4)
    }
])

comparison.to_csv(
    "outputs/leakage_model_comparison.csv",
    index=False
)

print("\nLEAKAGE MODEL COMPARISON")
print(comparison.to_string(index=False))

print("\nTask D3 completed successfully!")

# ==============================
# PART D4: COMPARE 16 ML MODELS
# ==============================

import time

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# Five-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Define all 16 models
models = {
    "lr": LogisticRegression(max_iter=1000, random_state=42),

    "knn_k3": KNeighborsClassifier(n_neighbors=3),
    "knn_k5": KNeighborsClassifier(n_neighbors=5),
    "knn_k7": KNeighborsClassifier(n_neighbors=7),
    "knn_k9": KNeighborsClassifier(n_neighbors=9),
    "knn_k11": KNeighborsClassifier(n_neighbors=11),
    "knn_k7_manhattan": KNeighborsClassifier(n_neighbors=7, p=1),

    "dt_entropy": DecisionTreeClassifier(
        criterion="entropy", random_state=42
    ),
    "dt_gini": DecisionTreeClassifier(
        criterion="gini", random_state=42
    ),
    "dt_entropy_d4": DecisionTreeClassifier(
        criterion="entropy", max_depth=4, random_state=42
    ),

    "rf_10": RandomForestClassifier(
        n_estimators=10, random_state=42
    ),
    "rf_20": RandomForestClassifier(
        n_estimators=20, random_state=42
    ),
    "rf_50": RandomForestClassifier(
        n_estimators=50, random_state=42
    ),
    "rf_100": RandomForestClassifier(
        n_estimators=100, random_state=42
    ),

    "gb_lr0.1": GradientBoostingClassifier(
        learning_rate=0.1, max_depth=3,
        n_estimators=100, random_state=42
    ),
    "gb_lr0.5": GradientBoostingClassifier(
        learning_rate=0.5, max_depth=3,
        n_estimators=100, random_state=42
    )
}

model_results = []

scoring = {
    "f1": "f1",
    "auc": "roc_auc",
    "accuracy": "accuracy"
}

print("\nSTARTING 16 MODEL COMPARISON...")
print("This may take a few minutes.")

for model_name, model in models.items():

    pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        model
    )

    start_time = time.perf_counter()

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        n_jobs=1
    )

    fit_seconds = time.perf_counter() - start_time

    auc_mean = scores["test_auc"].mean()
    auc_std = scores["test_auc"].std(ddof=1)

    model_results.append({
        "model": model_name,
        "cv_f1_mean": scores["test_f1"].mean(),
        "cv_f1_std": scores["test_f1"].std(ddof=1),
        "cv_auc_mean": auc_mean,
        "cv_auc_std": auc_std,
        "cv_auc_low": auc_mean - 2 * auc_std,
        "cv_auc_high": auc_mean + 2 * auc_std,
        "cv_accuracy_mean": scores["test_accuracy"].mean(),
               "train_accuracy_mean": scores["train_accuracy"].mean(),
        "fit_seconds_mean": fit_seconds / 5
    })

    print(
        f"{model_name}: "
        f"AUC={auc_mean:.4f}, "
        f"F1={scores['test_f1'].mean():.4f}"
    )

# Create results table
model_comparison = pd.DataFrame(model_results)

numeric_columns = model_comparison.select_dtypes(
    include="number"
).columns

model_comparison[numeric_columns] = (
    model_comparison[numeric_columns].round(4)
)

model_comparison.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

print("\nMODEL COMPARISON RESULTS")
print(
    model_comparison.sort_values(
        "cv_auc_mean",
        ascending=False
    ).to_string(index=False)
)

print("\nBest model by CV AUC:")
print(
    model_comparison.loc[
        model_comparison["cv_auc_mean"].idxmax(),
        ["model", "cv_auc_mean"]
    ]
)

print("\nTask D4 completed successfully!")

# ==============================
# PART D5: CLASS IMBALANCE
# ==============================

from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# 1. No correction
model_none = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

model_none.fit(X_train, y_train)

prob_none = model_none.predict_proba(X_test)[:, 1]
pred_none = (prob_none >= 0.5).astype(int)


# 2. Class weight balanced
model_balanced = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )
)

model_balanced.fit(X_train, y_train)

prob_balanced = model_balanced.predict_proba(X_test)[:, 1]
pred_balanced = (prob_balanced >= 0.5).astype(int)


# 3. SMOTE oversampling
imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()

X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)

X_train_scaled = scaler.fit_transform(X_train_imputed)
X_test_scaled = scaler.transform(X_test_imputed)

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train_scaled,
    y_train
)

model_smote = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model_smote.fit(X_train_smote, y_train_smote)

prob_smote = model_smote.predict_proba(X_test_scaled)[:, 1]
pred_smote = (prob_smote >= 0.5).astype(int)


# Calculate metrics
strategies = {
    "none": (y_test, pred_none, prob_none),
    "class_weight_balanced": (
        y_test, pred_balanced, prob_balanced
    ),
    "smote": (y_test, pred_smote, prob_smote)
}

imbalance_results = []

for strategy, (actual, predicted, probabilities) in strategies.items():

    imbalance_results.append({
        "strategy": strategy,
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "f1": f1_score(
            actual, predicted, zero_division=0
        ),
        "roc_auc": roc_auc_score(actual, probabilities)
    })


imbalance_comparison = pd.DataFrame(imbalance_results)

imbalance_comparison = imbalance_comparison.round(4)

imbalance_comparison.to_csv(
    "outputs/imbalance_comparison.csv",
    index=False
)


# Update baseline JSON with SMOTE training counts
with open("outputs/split_and_baseline.json", "r") as file:
    baseline = json.load(file)

baseline["smote_train_rows"] = int(len(y_train_smote))
baseline["smote_train_churners"] = int(y_train_smote.sum())

with open("outputs/split_and_baseline.json", "w") as file:
    json.dump(baseline, file, indent=4)


print("\nIMBALANCE COMPARISON")
print(imbalance_comparison.to_string(index=False))

print("\nSMOTE TRAINING COUNTS")
print("Training rows:", len(y_train_smote))
print("Training churners:", int(y_train_smote.sum()))

print("\nTask D5 completed successfully!")

# ==============================
# PART D6: BUSINESS THRESHOLD
# ==============================

from sklearn.metrics import confusion_matrix

# Train Logistic Regression
threshold_model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

threshold_model.fit(X_train, y_train)

# Predict churn probabilities
probabilities = threshold_model.predict_proba(X_test)[:, 1]

thresholds = np.arange(0.10, 0.71, 0.05)

results = []

for threshold in thresholds:

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    net_value = tp * 0.35 * 4800 - (tp + fp) * 500

    results.append({
        "threshold": round(float(threshold), 2),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "net_value_inr": net_value
    })

threshold_table = pd.DataFrame(results)

threshold_table.to_csv(
    "outputs/threshold_table.csv",
    index=False
)

# Best net-value threshold
best_net = threshold_table.loc[
    threshold_table["net_value_inr"].idxmax()
]

# Best F1 threshold (lower threshold wins ties)
best_f1 = threshold_table.loc[
    threshold_table["f1"].idxmax()
]

chosen = {
    "threshold": float(best_net["threshold"]),
    "net_value_inr": float(best_net["net_value_inr"]),
    "f1_optimal_threshold": float(best_f1["threshold"]),
    "net_value_at_f1_optimal_inr": float(
        best_f1["net_value_inr"]
    )
}

with open("outputs/chosen_threshold.json", "w") as file:
    json.dump(chosen, file, indent=4)

# Double contact cost to ₹1000
threshold_table["net_value_cost_1000"] = (
    threshold_table["tp"] * 0.35 * 4800
    - (threshold_table["tp"] + threshold_table["fp"]) * 1000
)

threshold_table.to_csv(
    "outputs/threshold_table.csv",
    index=False
)

print("\nTHRESHOLD RESULTS")
print(threshold_table.to_string(index=False))

print("\nCHOSEN THRESHOLD")
print(json.dumps(chosen, indent=4))

print("\nBEST NET VALUE WITH ₹1000 CONTACT COST")
print(
    threshold_table.loc[
        threshold_table["net_value_cost_1000"].idxmax()
    ].to_string()
)

print("\nTask D6 completed successfully!")

# ==============================
# PART D7: FINAL CHURN SCORES
# ==============================

from sklearn.model_selection import cross_val_predict

# Fit Logistic Regression on training data
final_model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

final_model.fit(X_train, y_train)

# Save Logistic Regression coefficients
lr = final_model.named_steps["logisticregression"]

coefficients = pd.DataFrame({
    "feature": X.columns,
    "coefficient": lr.coef_[0]
})

coefficients.to_csv(
    "outputs/lr_coefficients.csv",
    index=False
)

# Generate out-of-fold probabilities for all subscribers
final_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

oof_probabilities = cross_val_predict(
    final_model,
    X,
    y,
    cv=final_cv,
    method="predict_proba"
)[:, 1]

# Use the chosen threshold from D6
with open("outputs/chosen_threshold.json", "r") as file:
    chosen = json.load(file)

threshold = chosen["threshold"]

# Assign risk bands
risk_bands = np.where(
    oof_probabilities >= threshold,
    "High",
    np.where(
        oof_probabilities >= threshold / 2,
        "Medium",
        "Low"
    )
)

# Save subscriber churn scores
churn_scores = pd.DataFrame({
    "subscriber_id": df["subscriber_id"],
    "churn_probability": np.round(oof_probabilities, 4),
    "risk_band": risk_bands
})

churn_scores.to_csv(
    "outputs/churn_scores.csv",
    index=False
)

# Calculate summary
summary = {
    "oof_roc_auc": float(
        roc_auc_score(y, oof_probabilities)
    ),
    "threshold": float(threshold),
    "rows_per_band": {},
    "churn_rate_per_band": {}
}

for band in ["High", "Medium", "Low"]:

    mask = risk_bands == band

    summary["rows_per_band"][band] = int(mask.sum())

    summary["churn_rate_per_band"][band] = float(
        y[mask].mean()
    )

with open(
    "outputs/churn_scores_summary.json", "w"
) as file:
    json.dump(summary, file, indent=4)

print("\nLOGISTIC REGRESSION COEFFICIENTS")
print(coefficients.to_string(index=False))

print("\nCHURN SCORE SUMMARY")
print(json.dumps(summary, indent=4))

print("\nTask D7 completed successfully!")
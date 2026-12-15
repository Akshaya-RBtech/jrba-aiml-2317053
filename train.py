"""Task 2 - train, compare and check the churn models."""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import prep

NUMERIC = ["tenure_months", "monthly_fee", "avg_speed_mbps",
           "outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"]
CATEGORICAL = ["plan", "payment_mode"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"
CALL_COST = 50      # Rs for one retention call
MISS_COST = 8388    # Rs lost when a customer leaves (699 x 12)
# Not used as features: customer_id (an id), area / area_type (MFN policy: offers must
# not depend on where a customer lives), final_bill_raised (data leakage - see main()).


def split_data(df, features=FEATURES):
    """Stratified 75 / 25 split with a fixed random_state."""
    return train_test_split(df[features], df[TARGET], test_size=0.25,
                            stratify=df[TARGET], random_state=42)


def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    """Imputer + scaler + one-hot encoder + model in ONE pipeline,
    so .fit(X_train, y_train) learns everything from training rows only."""
    numeric_steps = Pipeline([("imputer", SimpleImputer(strategy="median")),
                              ("scaler", StandardScaler())])
    prepare = ColumnTransformer([
        ("num", numeric_steps, list(numeric)),
        ("cat", OneHotEncoder(handle_unknown="ignore"), list(categorical)),
    ])
    return Pipeline([("prepare", prepare), ("model", model)])


def evaluate(pipe, X_test, y_test):
    """Accuracy, precision, recall, F1 (class 1) and the confusion matrix."""
    pred = pipe.predict(X_test)
    return {
        "accuracy": round(float(accuracy_score(y_test, pred)), 3),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 3),
        "recall": round(float(recall_score(y_test, pred, zero_division=0)), 3),
        "f1": round(float(f1_score(y_test, pred, zero_division=0)), 3),
        "confusion": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
    }


def group_report(y_true, y_pred, groups):
    """One row per group: size, actual churn %, predicted churn %, recall."""
    frame = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_pred),
                          "g": np.asarray(groups)})
    rows = {}
    for name, part in frame.groupby("g"):
        churners = part[part["y"] == 1]
        recall = float((churners["p"] == 1).mean()) if len(churners) else 0.0
        rows[name] = {
            "customers": len(part),
            "actual_churn_pct": round(float(part["y"].mean() * 100), 1),
            "predicted_churn_pct": round(float(part["p"].mean() * 100), 1),
            "recall": round(recall, 3),
        }
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


def make_models():
    return {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    }


def print_line(name, m):
    print(f"{name:<18} acc={m['accuracy']:.3f} prec={m['precision']:.3f} "
          f"recall={m['recall']:.3f} f1={m['f1']:.3f} confusion={m['confusion']}")


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    path = args[0] if args else prep.DEFAULT_PATH
    df = prep.clean_customers(prep.load_raw(path))
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"Train rows: {len(X_train)}  Test rows: {len(X_test)}  "
          f"Test churners: {int(y_test.sum())}")

    results, fitted = {}, {}
    for name, model in make_models().items():
        pipe = build_pipeline(model).fit(X_train, y_train)
        fitted[name] = pipe
        results[name] = evaluate(pipe, X_test, y_test)
        print_line(name, results[name])

    # 5-fold cross-validation on the TRAINING rows only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(
        build_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced")),
        X_train, y_train, cv=cv, scoring="f1")
    print(f"CV F1 (logistic_balanced, 5-fold, training rows): "
          f"{scores.mean():.3f} +/- {scores.std():.3f}")

    # Leakage experiment: final_bill_raised is raised AFTER the customer leaves
    leak_features = FEATURES + ["final_bill_raised"]
    Xl_train, Xl_test, yl_train, yl_test = split_data(df, leak_features)
    leak_pipe = build_pipeline(LogisticRegression(max_iter=1000),
                               categorical=CATEGORICAL + ["final_bill_raised"])
    leak_pipe.fit(Xl_train, yl_train)
    results["leakage"] = evaluate(leak_pipe, Xl_test, yl_test)
    print_line("leakage (+final_bill)", results["leakage"])

    # Fairness check: rural vs urban, logistic_balanced on the test set
    pred = fitted["logistic_balanced"].predict(X_test)
    groups = df.loc[X_test.index, "area_type"]
    print("\nFairness check (logistic_balanced, test set, by area_type):")
    print(group_report(y_test, pred, groups).to_string())

    # Simple business cost on the test rows: a missed churner loses MISS_COST,
    # every call (true or false alarm) costs CALL_COST.
    print(f"\nEstimated cost on test rows (Rs): missed churner {MISS_COST}, call {CALL_COST}")
    for name in ["baseline", "logistic", "logistic_balanced", "tree"]:
        (tn, fp), (fn, tp) = results[name]["confusion"]
        print(f"{name:<18} missed={fn:<3} calls={tp + fp:<3} total={fn * MISS_COST + (tp + fp) * CALL_COST}")

    os.makedirs(prep.OUT_DIR, exist_ok=True)
    with open(os.path.join(prep.OUT_DIR, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())

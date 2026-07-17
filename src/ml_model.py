"""
ML comparison model: a classifier trained on the historical Spain vs
Argentina head-to-head sequence (14 meetings, 1952-2018), using only
information that would have been available BEFORE each match (no leakage).

Honesty note: 14 matches is a genuinely small training set. This module
exists to demonstrate a proper ML pipeline (leakage-safe features, model
comparison, leave-one-out cross-validation given the tiny N) rather than
to claim high predictive precision on its own -- see the README for how
this is combined with the Poisson tournament-form baseline.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

from data_prep import h2h_rolling_features

FEATURE_COLS = [
    "n_prior_meetings",
    "prior_spain_win_rate",
    "prior_draw_rate",
    "prior_avg_margin",
    "days_since_last_meeting",
    "is_world_cup",
]


def build_dataset():
    feat_df, next_features = h2h_rolling_features()
    feat_df["days_since_last_meeting"] = feat_df["days_since_last_meeting"].fillna(
        feat_df["days_since_last_meeting"].median()
    )
    X = feat_df[FEATURE_COLS].values
    y = feat_df["outcome"].values
    return X, y, feat_df, next_features


def loo_evaluate(model_fn):
    """Leave-one-out cross-validation -- the appropriate choice for N=14."""
    X, y, _, _ = build_dataset()
    loo = LeaveOneOut()
    preds, truth = [], []
    for train_idx, test_idx in loo.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        scaler = StandardScaler().fit(X_train)
        model = model_fn()
        model.fit(scaler.transform(X_train), y_train)
        pred = model.predict(scaler.transform(X_test))[0]
        preds.append(pred)
        truth.append(y_test[0])
    return accuracy_score(truth, preds), preds, truth


def predict_final():
    X, y, feat_df, next_features = build_dataset()
    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=3, random_state=42),
    }

    results = {}
    for name, model in models.items():
        acc, preds, truth = loo_evaluate(lambda m=model: m.__class__(**m.get_params()))
        model.fit(X_scaled, y)
        x_next = np.array([[next_features[c] for c in FEATURE_COLS]])
        x_next_scaled = scaler.transform(x_next)
        proba = model.predict_proba(x_next_scaled)[0]
        class_order = model.classes_
        proba_dict = dict(zip(class_order, proba))
        results[name] = {"loo_accuracy": acc, "proba": proba_dict}

    return results


if __name__ == "__main__":
    results = predict_final()
    for name, r in results.items():
        print(f"\n{name}")
        print(f"  Leave-one-out accuracy on 14 historical meetings: {r['loo_accuracy']:.1%}")
        for cls, p in sorted(r["proba"].items()):
            print(f"  P({cls}) = {p:.1%}")

"""
Train the classifier on the processed features from S3, save it with joblib (.pkl) and upload it.
Models compared on the training split with 5-fold stratified cross-validation:
majority-class baseline, logistic regression, random forest. The best mean macro F1 is refit
on the full training split and scored once on the held-out test split.
"""
import io
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 8530
FEATURES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g",
            "island_Biscoe", "island_Dream", "island_Torgersen", "sex_FEMALE", "sex_MALE", "sex_UNKNOWN"]


def candidates():
    return {
        "majority_baseline": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED)),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
    }


def train(df: pd.DataFrame):
    tr, te = df[df.split == "train"], df[df.split == "test"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = {}
    for name, m in candidates().items():  # each model is scored independently on the same training split and folds
        t0 = time.perf_counter()
        s = cross_val_score(m, tr[FEATURES].to_numpy(), tr.species, cv=cv, scoring="f1_macro")
        cv_scores[name] = {"mean_f1_macro": round(float(s.mean()), 4), "sd": round(float(s.std()), 4),
                           "cv_seconds": round(time.perf_counter() - t0, 3)}
    best = max((k for k in cv_scores if k != "majority_baseline"), key=lambda k: cv_scores[k]["mean_f1_macro"])
    model = candidates()[best]
    t = time.perf_counter()
    model.fit(tr[FEATURES].to_numpy(), tr.species)
    fit_s = time.perf_counter() - t
    pred = model.predict(te[FEATURES].to_numpy())
    labels = sorted(df.species.unique())
    metrics = {
        "rows": int(len(df)), "train_rows": int(len(tr)), "test_rows": int(len(te)), "features": FEATURES,
        "cv_f1_macro": cv_scores, "selected_model": best, "fit_seconds": round(fit_s, 3),
        "test_accuracy": round(float(accuracy_score(te.species, pred)), 4),
        "test_f1_macro": round(float(f1_score(te.species, pred, average="macro")), 4),
        "labels": labels, "confusion_matrix": confusion_matrix(te.species, pred, labels=labels).tolist(),
        "classification_report": classification_report(te.species, pred, output_dict=True, zero_division=0),
        "class_counts": df.species.value_counts().to_dict(),
    }
    model.feature_names_ = FEATURES
    buf = io.BytesIO()
    t = time.perf_counter()
    for _ in range(100):
        model.predict(te[FEATURES].to_numpy())
    metrics["offline_predict_ms_per_batch"] = round((time.perf_counter() - t) * 10, 3)
    return model, metrics


def main():
    import boto3
    from pipeline.config import FEATURES_KEY, METRICS_KEY, MODEL_KEY, names
    acct = boto3.client("sts").get_caller_identity()["Account"]
    b = names(acct)["processed_bucket"]
    s3 = boto3.client("s3")
    df = pd.read_csv(io.BytesIO(s3.get_object(Bucket=b, Key=FEATURES_KEY)["Body"].read()))
    model, metrics = train(df)
    buf = io.BytesIO()
    joblib.dump(model, buf)
    metrics["model_bytes"] = buf.tell()
    s3.put_object(Bucket=b, Key=MODEL_KEY, Body=buf.getvalue())
    s3.put_object(Bucket=b, Key=METRICS_KEY, Body=json.dumps(metrics, indent=2).encode())
    joblib.dump(model, "results/penguin_classifier.pkl")
    with open("results/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps({k: metrics[k] for k in ("selected_model", "cv_f1_macro", "test_accuracy", "test_f1_macro")}, indent=2))


if __name__ == "__main__":
    np.random.seed(SEED)
    main()


from pathlib import Path
from datetime import datetime, timezone
import json
import hashlib
import platform
import sys

import pandas as pd
import sklearn

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. EXPERIMENT CONFIGURATION
# ==========================================

EXPERIMENT_NAME = "TFIDF_Logistic_Regression_Error_Analysis"
RANDOM_STATE = 42

ROOT = Path(__file__).resolve().parent

TRAIN_PATH = ROOT / "datasets/splits/train.csv"
VAL_PATH = ROOT / "datasets/splits/validation.csv"

LOG_DIR = ROOT / "experiments/logs"
METRIC_DIR = ROOT / "experiments/metrics"
REPORT_DIR = ROOT / "experiments/reports"
PREDICTION_DIR = ROOT / "experiments/predictions"

for folder in [LOG_DIR, METRIC_DIR, REPORT_DIR, PREDICTION_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_UTC")
run_id = f"EXP001_{timestamp}"

# ==========================================
# 2. DATASET INFORMATION
# ==========================================

train = pd.read_csv(TRAIN_PATH)
val = pd.read_csv(VAL_PATH)

def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()

dataset_hash = file_hash(
    ROOT / "datasets/clean_dataset.csv"
)

# ==========================================
# 3. MODEL
# ==========================================

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_features=100000
    )),
    ("classifier", LogisticRegression(
        max_iter=2000,
        random_state=RANDOM_STATE
    ))
])

# ==========================================
# 4. TRAINING
# ==========================================

start_time = datetime.now(timezone.utc)

model.fit(train["sentence"], train["label"])

training_end = datetime.now(timezone.utc)

# ==========================================
# 5. VALIDATION
# ==========================================

predictions = model.predict(val["sentence"])
probabilities = model.predict_proba(val["sentence"])

labels = ["NEG", "NTL", "POS"]

accuracy = accuracy_score(val["label"], predictions)

macro_f1 = f1_score(
    val["label"],
    predictions,
    average="macro"
)

weighted_f1 = f1_score(
    val["label"],
    predictions,
    average="weighted"
)

report = classification_report(
    val["label"],
    predictions,
    labels=labels,
    output_dict=True,
    zero_division=0
)

matrix = confusion_matrix(
    val["label"],
    predictions,
    labels=labels
)

# ==========================================
# 6. PREDICTION ANALYSIS
# ==========================================

results = val.copy()

results["predicted"] = predictions
results["confidence"] = probabilities.max(axis=1)
results["correct"] = results["label"] == predictions

errors = results[~results["correct"]].copy()

# ==========================================
# 7. SAVE ALL EXPERIMENT OUTPUTS
# ==========================================

metrics = {
    "run_id": run_id,
    "experiment_name": EXPERIMENT_NAME,
    "timestamp_utc": timestamp,
    "accuracy": accuracy,
    "macro_f1": macro_f1,
    "weighted_f1": weighted_f1,
    "training_samples": len(train),
    "validation_samples": len(val),
    "correct_predictions": int(results["correct"].sum()),
    "incorrect_predictions": len(errors),
    "python_version": sys.version,
    "platform": platform.platform(),
    "scikit_learn_version": sklearn.__version__,
    "dataset_sha256": dataset_hash,
    "random_state": RANDOM_STATE,
    "model": "TF-IDF + Logistic Regression",
    "tfidf": {
        "ngram_range": [1, 2],
        "min_df": 2,
        "max_features": 100000,
        "lowercase": True
    },
    "classifier": {
        "max_iter": 2000,
        "random_state": RANDOM_STATE
    }
}

with open(METRIC_DIR / f"{run_id}_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

pd.DataFrame(report).transpose().to_csv(
    REPORT_DIR / f"{run_id}_classification_report.csv"
)

with open(REPORT_DIR / f"{run_id}_classification_report.txt", "w") as f:
    f.write(classification_report(
        val["label"],
        predictions,
        labels=labels,
        zero_division=0
    ))

pd.DataFrame(
    matrix,
    index=labels,
    columns=labels
).to_csv(REPORT_DIR / f"{run_id}_confusion_matrix.csv")

errors.to_csv(
    PREDICTION_DIR / f"{run_id}_errors.csv",
    index=False,
    encoding="utf-8-sig"
)

results.to_csv(
    PREDICTION_DIR / f"{run_id}_all_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 8. READABLE RESEARCH REPORT
# ==========================================

summary = f"""
# Experiment Report: {EXPERIMENT_NAME}

## Experiment information

- Run ID: {run_id}
- Timestamp (UTC): {timestamp}
- Dataset SHA-256: {dataset_hash}
- Python: {sys.version.split()[0]}
- Scikit-learn: {sklearn.__version__}

## Dataset

- Training samples: {len(train)}
- Validation samples: {len(val)}

## Model

TF-IDF + Logistic Regression

- N-gram range: (1, 2)
- Minimum document frequency: 2
- Maximum features: 100000
- Maximum iterations: 2000
- Random state: {RANDOM_STATE}

## Validation results

- Accuracy: {accuracy:.4f}
- Macro-F1: {macro_f1:.4f}
- Weighted-F1: {weighted_f1:.4f}

## Prediction analysis

- Correct predictions: {int(results["correct"].sum())}
- Incorrect predictions: {len(errors)}

## Classification report

{classification_report(val["label"], predictions, labels=labels)}

## Confusion matrix

Rows = Actual labels
Columns = Predicted labels

{pd.DataFrame(matrix, index=labels, columns=labels).to_string()}

## Important note

This is a validation experiment.
The held-out test set has not been used.
"""

with open(REPORT_DIR / f"{run_id}_summary.md", "w", encoding="utf-8") as f:
    f.write(summary)

# ==========================================
# 9. TERMINAL OUTPUT
# ==========================================

print("\nEXPERIMENT COMPLETED")
print("====================")

print("Run ID:", run_id)
print("Accuracy:", round(accuracy, 4))
print("Macro-F1:", round(macro_f1, 4))
print("Weighted-F1:", round(weighted_f1, 4))
print("Incorrect predictions:", len(errors))

print("\nAll research logs saved in:")
print((ROOT / "experiments").resolve())

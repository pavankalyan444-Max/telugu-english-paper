
from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Load clean dataset
file_path = Path("datasets/clean_dataset.csv")

df = pd.read_csv(file_path)

print("Dataset size:", len(df))

# First split: 70% training, 30% temporary
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df["label"]
)

# Second split: 15% validation, 15% test
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["label"]
)

print("\nDataset splits:")
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))

# Save splits for reproducibility
split_dir = Path("datasets/splits")
split_dir.mkdir(parents=True, exist_ok=True)

train_df.to_csv(split_dir / "train.csv", index=False)
val_df.to_csv(split_dir / "validation.csv", index=False)
test_df.to_csv(split_dir / "test.csv", index=False)

# Build baseline model
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_features=100000
    )),
    ("classifier", LogisticRegression(
        max_iter=2000,
        random_state=42
    ))
])

# Train only on training data
model.fit(train_df["sentence"], train_df["label"])

# Evaluate on validation data
predictions = model.predict(val_df["sentence"])

print("\nVALIDATION RESULTS")
print("------------------")

print("Accuracy:", round(
    accuracy_score(val_df["label"], predictions), 4
))

print("Macro F1:", round(
    f1_score(val_df["label"], predictions, average="macro"), 4
))

print("\nClassification Report:")
print(classification_report(
    val_df["label"],
    predictions,
    labels=["NEG", "NTL", "POS"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(
    val_df["label"],
    predictions,
    labels=["NEG", "NTL", "POS"]
))

print("\nSaved dataset splits in:", split_dir.resolve())

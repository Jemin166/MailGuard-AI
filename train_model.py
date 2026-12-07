

import pandas as pd
import joblib
import os
import json

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# 1. Load dataset
df = pd.read_csv("dataset/processed/emails.csv")

# Remove missing values
df = df.dropna(subset=["text", "label"])

X = df["text"]
y = df["label"]

print("Total emails:", len(df))

# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training emails:", len(X_train))
print("Testing emails:", len(X_test))

# 3. Create ML pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=30000,
            min_df=2
        )
    ),
    (
        "classifier",
        MultinomialNB()
    )
])

# 4. Train model
print("\nTraining model...")
model.fit(X_train, y_train)

# 5. Make predictions
y_pred = model.predict(X_test)

# 6. Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, pos_label=1, zero_division=0
)

recall = recall_score(
    y_test, y_pred, pos_label=1, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, pos_label=1, zero_division=0
)

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Not Spam", "Spam"],
    output_dict=True,
    zero_division=0
)

matrix = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

# 7. Display evaluation results
print("\n========== MODEL EVALUATION ==========")

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1-Score:  {f1 * 100:.2f}%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Not Spam", "Spam"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(matrix)

# 8. Save trained model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/spam_classifier.pkl")

# 9. Save evaluation metrics as JSON
metrics = {
    "accuracy": round(float(accuracy) * 100, 2),
    "precision": round(float(precision) * 100, 2),
    "recall": round(float(recall) * 100, 2),
    "f1_score": round(float(f1) * 100, 2),
    "training_emails": int(len(X_train)),
    "testing_emails": int(len(X_test)),
    "total_emails": int(len(df)),
    "confusion_matrix": matrix.tolist(),
    "classification_report": report
}

with open("models/model_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("\nModel saved successfully!")
print("Model: models/spam_classifier.pkl")
print("Metrics: models/model_metrics.json")

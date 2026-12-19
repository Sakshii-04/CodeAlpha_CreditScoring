
"""
Train and evaluate four credit scoring models
using separate training and testing datasets.
"""

import pandas as pd
import joblib

from pathlib import Path

from src.advanced_credit import train_and_evaluate


# Project directories
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "splits"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)


# Load separate datasets
TRAIN_FILE = DATA_DIR / "train_data.csv"
TEST_FILE = DATA_DIR / "test_data.csv"

if not TRAIN_FILE.exists():
    raise FileNotFoundError(
        f"Training dataset not found: {TRAIN_FILE}"
    )

if not TEST_FILE.exists():
    raise FileNotFoundError(
        f"Testing dataset not found: {TEST_FILE}"
    )

print("=" * 60)
print("ADVANCED CREDIT SCORING MODEL TRAINING")
print("=" * 60)

train_data = pd.read_csv(TRAIN_FILE)
test_data = pd.read_csv(TEST_FILE)

print("\nTraining records:", len(train_data))
print("Testing records:", len(test_data))

# Train models and evaluate on independent test data
bundle = train_and_evaluate(
    train_data,
    test_data
)

# Save all four trained models
for name, trained_model in bundle["models"].items():

    filename = (
        name.lower()
        .replace(" ", "_")
        + ".joblib"
    )

    model_path = MODEL_DIR / filename

    joblib.dump(trained_model, model_path)

    print(f"Saved model: {model_path.name}")


# Save best model separately
best_name = bundle["best_model"]

best_model = bundle["models"][best_name]

joblib.dump(
    best_model,
    MODEL_DIR / "best_model.joblib"
)


# Save evaluation metrics
metrics_path = REPORT_DIR / "model_comparison.csv"

bundle["metrics"].to_csv(
    metrics_path,
    index=False
)


# Save feature importance
importance_path = (
    REPORT_DIR / "feature_importance.csv"
)

bundle["importance"].to_csv(
    importance_path,
    index=False
)


# Display results
print("\nMODEL PERFORMANCE COMPARISON")

print(
    bundle["metrics"].to_string(index=False)
)

print("\nBest Model:", best_name)

print("\nTraining completed successfully!")

print("\nSaved files:")
print("- models/best_model.joblib")
print("- models/logistic_regression.joblib")
print("- models/decision_tree.joblib")
print("- models/random_forest.joblib")
print("- models/gradient_boosting.joblib")
print("- reports/model_comparison.csv")
print("- reports/feature_importance.csv")

print(
    "\nEducational demonstration only. "
    "Not for real credit decisions."
)

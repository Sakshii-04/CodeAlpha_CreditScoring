
from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


FEATURES = [
    "monthly_income",
    "existing_debt",
    "credit_utilization",
    "late_payments_12m",
    "missed_payments_12m",
    "credit_history_years",
    "loan_amount",
    "employment_years",
    "savings_balance",
    "num_credit_accounts",
    "inquiries_6m"
]

TARGET = "DEFAULT"


# --------------------------------------------------
# 1. GENERATE DEMO DATASET
# --------------------------------------------------

def make_demo_data(n=2500, random_state=42):

    rng = np.random.default_rng(random_state)

    income = rng.lognormal(np.log(48000), 0.45, n).clip(8000, 300000)

    debt = (income * rng.uniform(0.05, 0.65, n)).clip(0, 200000)

    util = rng.beta(2.2, 3.0, n) * 100

    late = rng.poisson(1.0, n).clip(0, 12)

    missed = rng.binomial(3, 0.10, n) + (late > 4).astype(int)

    history = rng.gamma(2.2, 3.0, n).clip(0, 35)

    loan = rng.lognormal(np.log(130000), 0.65, n).clip(5000, 1500000)

    employment = rng.gamma(2.0, 3.0, n).clip(0, 40)

    savings = rng.lognormal(np.log(55000), 0.9, n).clip(0, 1000000)

    accounts = rng.poisson(3, n).clip(0, 20)

    inquiries = rng.poisson(1.0, n).clip(0, 12)

    dti = debt / np.maximum(income, 1)

    logit = (
        -3.2
        + 2.0 * dti
        + 0.025 * util
        + 0.30 * late
        + 0.75 * missed
        - 0.045 * history
        - 0.025 * employment
        + 0.65 * (loan / np.maximum(income * 12, 1))
        - 0.000004 * savings
        + 0.16 * inquiries
    )

    probability = 1 / (1 + np.exp(-logit))

    default = rng.binomial(1, probability)

    return pd.DataFrame({
        "monthly_income": income,
        "existing_debt": debt,
        "credit_utilization": util,
        "late_payments_12m": late,
        "missed_payments_12m": missed,
        "credit_history_years": history,
        "loan_amount": loan,
        "employment_years": employment,
        "savings_balance": savings,
        "num_credit_accounts": accounts,
        "inquiries_6m": inquiries,
        TARGET: default
    })


# --------------------------------------------------
# 2. DATA VALIDATION
# --------------------------------------------------

def validate_dataset(df, require_target=True):

    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("The CSV is empty or invalid.")

    required = FEATURES + ([TARGET] if require_target else [])

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(
            "Missing required columns: " + ", ".join(missing)
        )

    df = df.copy()

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if df[FEATURES].isna().all(axis=None):
        raise ValueError(
            "Input feature columns contain no usable numeric values."
        )

    if require_target:

        df = df.dropna(subset=[TARGET]).copy()

        if not set(df[TARGET].unique()).issubset({0, 1}):
            raise ValueError(
                "DEFAULT must contain only 0 or 1."
            )

        if df[TARGET].nunique() != 2:
            raise ValueError(
                "Training data must contain both DEFAULT classes: 0 and 1."
            )

        if len(df) < 50:
            raise ValueError(
                "Please provide at least 50 valid training records."
            )

    return df


# --------------------------------------------------
# 3. FEATURE ENGINEERING
# --------------------------------------------------

def engineer_features(df):

    x = df[FEATURES].copy()

    x["debt_to_income"] = (
        x["existing_debt"] /
        x["monthly_income"].replace(0, np.nan)
    )

    x["savings_to_loan"] = (
        x["savings_balance"] /
        x["loan_amount"].replace(0, np.nan)
    )

    x["payment_reliability"] = (
        1.0 -
        (
            x["late_payments_12m"]
            + 2 * x["missed_payments_12m"]
        ) / 36.0
    )

    x["loan_to_annual_income"] = (
        x["loan_amount"] /
        (12 * x["monthly_income"]).replace(0, np.nan)
    )

    return x.replace([np.inf, -np.inf], np.nan)


# --------------------------------------------------
# 4. MACHINE LEARNING PIPELINE
# --------------------------------------------------

def _pipeline(estimator, scale=False):

    steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale:
        steps.append(("scaler", StandardScaler()))

    steps.append(("model", estimator))

    return Pipeline(steps)


# --------------------------------------------------
# 5. TRAIN AND EVALUATE MODELS
# --------------------------------------------------


def train_and_evaluate(data, test_data=None):

    # Validate training dataset
    train_df = validate_dataset(data.copy(), True)

    # Use separate test data when supplied
    if test_data is not None:

        test_df = validate_dataset(
            test_data.copy(), True
        )

        if list(train_df[TARGET].unique()) != list(
            test_df[TARGET].unique()
        ):
            if test_df[TARGET].nunique() != 2:
                raise ValueError(
                    "Testing dataset must contain both classes."
                )

    else:

        train_df, test_df = train_test_split(
            train_df,
            test_size=0.2,
            random_state=42,
            stratify=train_df[TARGET]
        )

    # Prepare features
    X_train = engineer_features(train_df)
    X_test = engineer_features(test_df)

    y_train = train_df[TARGET].astype(int)
    y_test = test_df[TARGET].astype(int)

    models = {

        "Logistic Regression": _pipeline(
            LogisticRegression(
                max_iter=1500,
                class_weight="balanced"
            ),
            True
        ),

        "Decision Tree": _pipeline(
            DecisionTreeClassifier(
                max_depth=5,
                min_samples_leaf=8,
                class_weight="balanced",
                random_state=42
            )
        ),

        "Random Forest": _pipeline(
            RandomForestClassifier(
                n_estimators=180,
                max_depth=9,
                min_samples_leaf=4,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            )
        ),

        "Gradient Boosting": _pipeline(
            GradientBoostingClassifier(
                n_estimators=120,
                learning_rate=0.05,
                max_depth=2,
                random_state=42
            )
        )
    }

    rows = []
    test_results = {}

    # Train and evaluate all models
    for name, model in models.items():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        probabilities = model.predict_proba(X_test)[:, 1]

        rows.append({

            "Model": name,

            "Accuracy": accuracy_score(
                y_test, predictions
            ),

            "Precision": precision_score(
                y_test, predictions,
                zero_division=0
            ),

            "Recall": recall_score(
                y_test, predictions,
                zero_division=0
            ),

            "F1 Score": f1_score(
                y_test, predictions,
                zero_division=0
            ),

            "ROC AUC": roc_auc_score(
                y_test, probabilities
            )
        })

        test_results[name] = {
            "predictions": predictions,
            "probabilities": probabilities
        }

    metrics = pd.DataFrame(rows).sort_values(
        "ROC AUC",
        ascending=False
    ).reset_index(drop=True)

    best_name = metrics.iloc[0]["Model"]
    best_model = models[best_name]

    # Feature importance for selected best model
    estimator = best_model.named_steps["model"]

    feature_names = list(X_train.columns)

    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_

    elif hasattr(estimator, "coef_"):
        values = np.abs(estimator.coef_[0])

    else:
        values = np.zeros(len(feature_names))

    importance = pd.DataFrame({

        "Feature": feature_names,
        "Importance": values

    }).sort_values(
        "Importance",
        ascending=False
    ).reset_index(drop=True)

    return {

        "models": models,
        "metrics": metrics,
        "importance": importance,
        "best_model": best_name,
        "feature_names": feature_names,
        "y_test": y_test,
        "test_results": test_results

    }



# --------------------------------------------------
# 6. CREATE SINGLE INPUT DATAFRAME
# --------------------------------------------------

def make_input_frame(values):

    return pd.DataFrame(
        [values],
        columns=FEATURES
    )


# --------------------------------------------------
# 7. SINGLE PREDICTION
# --------------------------------------------------

def score_one(model, values, threshold=0.5):

    df = make_input_frame(values)

    X = engineer_features(df)

    probability = float(
        model.predict_proba(X)[0, 1]
    )

    prediction = int(
        probability >= threshold
    )

    label = (
        "Default (1)"
        if prediction == 1
        else "No Default (0)"
    )

    return {

        "score": probability,

        "probability": probability,

        "prediction": prediction,

        "predicted_class": prediction,

        "label": label,

        "engineered_features": X.iloc[0].to_dict()

    }


# --------------------------------------------------
# 8. BATCH SCORING
# --------------------------------------------------

def score_batch(model, data, threshold=0.5):

    df = validate_dataset(
        data.copy(),
        require_target=False
    )

    X = engineer_features(df)

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    result = df.copy()

    result["model_score"] = probabilities

    result["Default_Probability"] = probabilities

    result["predicted_class"] = predictions

    result["Predicted_Default"] = predictions

    result["model_flag"] = [
        "Default (1)" if value == 1 else "No Default (0)"
        for value in predictions
    ]

    return result

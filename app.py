
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from sklearn.metrics import precision_score, recall_score, f1_score

from sklearn.metrics import confusion_matrix, roc_curve, auc

from src.advanced_credit import (
    FEATURES,
    TARGET,
    engineer_features,
    score_one,
    score_batch,
    validate_dataset
)


# ==========================================================
# 1. PROJECT PATHS
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
DATA_DIR = BASE_DIR / "data" / "splits"

METRICS_FILE = REPORT_DIR / "model_comparison.csv"
TEST_FILE = DATA_DIR / "test_data.csv"


# ==========================================================
# 2. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Advanced Credit Scoring Model",
    page_icon="📊",
    layout="wide"
)


# ==========================================================
# 3. CUSTOM CSS
# ==========================================================


st.markdown("""
<style>

/* =========================================
   MAIN APPLICATION BACKGROUND
========================================= */

.stApp {
    background-color: #F3F6FC;
    color: #1E293B;
}

[data-testid="stAppViewContainer"] {
    background-color: #F3F6FC;
}


/* =========================================
   HEADINGS
========================================= */

.stApp h1 {
    color: #12345A !important;
    font-weight: 800 !important;
}

.stApp h2 {
    color: #174A7E !important;
    font-weight: 700 !important;
}

.stApp h3 {
    color: #1D4E89 !important;
    font-weight: 650 !important;
}


/* =========================================
   GENERAL TEXT
========================================= */

.stApp p,
.stApp li {
    color: #26364A;
}

[data-testid="stCaptionContainer"] p {
    color: #52647A !important;
}


/* =========================================
   SIDEBAR
========================================= */

[data-testid="stSidebar"] {
    background-color: #142D4E !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] label p,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
    color: #FFFFFF !important;
    opacity: 1 !important;
}

[data-testid="stSidebar"] hr {
    border-color: #54708E !important;
}


/* =========================================
   SIDEBAR INPUTS
========================================= */

[data-testid="stSidebar"] [data-baseweb="select"] {
    background-color: #FFFFFF !important;
    border-radius: 8px;
}

[data-testid="stSidebar"] [data-baseweb="select"] * {
    color: #173B63 !important;
}

[data-testid="stSidebar"] [data-testid="stSlider"] p {
    color: #FFFFFF !important;
}


/* =========================================
   METRIC CARDS
========================================= */

[data-testid="stMetric"] {
    background: linear-gradient(
        135deg,
        #174A7E,
        #2563A6
    ) !important;

    padding: 18px !important;
    border-radius: 14px !important;
    border: 1px solid #3979B9 !important;
    box-shadow: 0 3px 10px rgba(20, 45, 78, 0.12);
}

[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {
    color: #EAF4FF !important;
    font-weight: 600 !important;
}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] div {
    color: #FFFFFF !important;
    font-weight: 800 !important;
}


/* =========================================
   NAVIGATION RADIO BUTTONS
========================================= */

div[role="radiogroup"] {
    background-color: #FFFFFF !important;
    padding: 12px !important;
    border: 1px solid #D6E1EF !important;
    border-radius: 12px !important;
    gap: 12px !important;
}

div[role="radiogroup"] label p {
    color: #173B63 !important;
    font-weight: 600 !important;
    opacity: 1 !important;
}


/* =========================================
   INPUT FIELDS
========================================= */

.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"],
.stTextArea textarea {
    background-color: #FFFFFF !important;
    color: #172B4D !important;
    border-radius: 8px !important;
}

.stSlider p {
    color: #173B63 !important;
    font-weight: 600 !important;
}


/* =========================================
   BUTTONS
========================================= */

.stButton button,
.stFormSubmitButton button {
    background-color: #1769AA !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9px !important;
    padding: 9px 18px !important;
    font-weight: 650 !important;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background-color: #0D4778 !important;
    color: #FFFFFF !important;
}


/* =========================================
   DATA TABLES
========================================= */

[data-testid="stDataFrame"] {
    background-color: #FFFFFF !important;
    border: 1px solid #D8E2EF !important;
    border-radius: 10px !important;
}


/* =========================================
   EXPANDERS
========================================= */

[data-testid="stExpander"] {
    background-color: #FFFFFF !important;
    border: 1px solid #D8E2EF !important;
    border-radius: 10px !important;
}


/* =========================================
   ALERT MESSAGES
   Dark background + white readable text
========================================= */

[data-testid="stAlert"] {
    background-color: #292719 !important;
    border: 2px solid #E5B94D !important;
    border-radius: 12px !important;
}

/* Alert message text */
[data-testid="stAlert"] [data-testid="stMarkdownContainer"],
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] p,
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] span {
    color: #FFFFFF !important;
    opacity: 1 !important;
    font-weight: 600 !important;
}

/* Alert icon */
[data-testid="stAlert"] svg {
    color: #FFD166 !important;
}


/* =========================================
   DOWNLOAD BUTTON
========================================= */

.stDownloadButton button {
    background-color: #16734A !important;
    color: #FFFFFF !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}

.stDownloadButton button:hover {
    background-color: #105C3A !important;
}


/* =========================================
   PROGRESS BAR
========================================= */

.stProgress > div > div > div {
    background-color: #1684D8 !important;
}


/* =========================================
   DIVIDERS
========================================= */

hr {
    border-color: #CBD8E8 !important;
}

</style>
""", unsafe_allow_html=True)



# ==========================================================
# 4. APPLICATION TITLE
# ==========================================================

st.title("📊 Advanced Credit Scoring Model")

st.caption(
    "Machine Learning | Credit Risk Classification | "
    "Prediction | Model Evaluation"
)

st.warning(
    "Educational demonstration only. This application is "
    "not suitable for real credit approval or financial decisions."
)


# ==========================================================
# 5. LOAD SAVED MODELS
# ==========================================================

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
    "Gradient Boosting": "gradient_boosting.joblib"
}


@st.cache_resource
def load_saved_models():

    loaded = {}

    for model_name, filename in MODEL_FILES.items():

        path = MODEL_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Model file not found: {path}"
            )

        loaded[model_name] = joblib.load(path)

    return loaded


@st.cache_data
def load_metrics():

    if not METRICS_FILE.exists():
        raise FileNotFoundError(
            f"Model metrics file not found: {METRICS_FILE}"
        )

    return pd.read_csv(METRICS_FILE)


@st.cache_data
def load_test_dataset():

    if not TEST_FILE.exists():
        raise FileNotFoundError(
            f"Testing dataset not found: {TEST_FILE}"
        )

    df = pd.read_csv(TEST_FILE)

    return validate_dataset(df, require_target=True)


# Load application resources

try:

    models = load_saved_models()
    metrics = load_metrics()
    test_data = load_test_dataset()

except Exception as exc:

    st.error(f"Application loading error: {exc}")

    st.info(
        "Check that the saved models, model_comparison.csv "
        "and data/splits/test_data.csv are available."
    )

    st.stop()


# ==========================================================
# 6. SIDEBAR
# ==========================================================

with st.sidebar:

    st.header("⚙️ Model Settings")

    model_name = st.selectbox(
        "Select Machine Learning Model",
        list(models.keys()),
        index=0
    )

    model = models[model_name]

    threshold = st.slider(
        "Classification Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.01
    )

    st.divider()

    st.subheader("Available Models")

    for name in models:
        st.write("✅", name)

    st.divider()

    st.caption("Models are loaded from the saved JOBLIB files.")

    st.caption(
        "The application does not retrain models when it starts."
    )


# ==========================================================
# 7. MODEL PERFORMANCE DATA
# ==========================================================

metrics_indexed = metrics.set_index("Model")

if model_name not in metrics_indexed.index:

    st.error(
        f"Performance metrics are missing for {model_name}."
    )

    st.stop()

selected_metrics = metrics_indexed.loc[model_name]

y_true = test_data[TARGET].astype(int)

X_test = engineer_features(test_data)

y_prob = model.predict_proba(X_test)[:, 1]

y_pred = (y_prob >= threshold).astype(int)


# ==========================================================
# 8. HELPER FUNCTIONS
# ==========================================================

def get_default_payload():

    return {
        "monthly_income": 45000.0,
        "existing_debt": 12000.0,
        "credit_utilization": 35.0,
        "late_payments_12m": 1,
        "missed_payments_12m": 0,
        "credit_history_years": 5.0,
        "loan_amount": 150000.0,
        "employment_years": 3.0,
        "savings_balance": 50000.0,
        "num_credit_accounts": 3,
        "inquiries_6m": 1
    }


def get_feature_importance(selected_model):

    estimator = selected_model.named_steps["model"]

    feature_names = list(X_test.columns)

    if hasattr(estimator, "feature_importances_"):

        values = estimator.feature_importances_

    elif hasattr(estimator, "coef_"):

        values = np.abs(estimator.coef_[0])

    else:

        values = np.zeros(len(feature_names))

    importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": values
    })

    return importance.sort_values(
        "Importance",
        ascending=False
    ).reset_index(drop=True)


def calculate_prediction(payload):

    return score_one(
        model,
        payload,
        threshold
    )


def save_prediction_history(payload, result):

    record = {
        **payload,
        "Model": model_name,
        "Model Score": result["score"],
        "Predicted Class": result["predicted_class"],
        "Prediction": result["label"]
    }

    st.session_state.prediction_history.append(record)


if "prediction_history" not in st.session_state:

    st.session_state.prediction_history = []


# ==========================================================
# 9. APPLICATION NAVIGATION
# ==========================================================

page = st.radio(
    "Application Navigation",
    [
        "🏠 Overview",
        "🔎 Single Prediction",
        "📦 Batch Scoring",
        "🔄 What-if Simulator",
        "📜 Prediction History",
        "📈 Model Analytics"
    ],
    horizontal=True
)

st.divider()



# ==========================================================
# PAGE 1: OVERVIEW DASHBOARD
# ==========================================================

if page == "🏠 Overview":

    st.header("🏠 Credit Scoring Overview Dashboard")

    st.write(
        "Monitor dataset information, trained models "
        "and machine learning performance."
    )

    # --------------------------------------------------
    # 1. DASHBOARD SUMMARY CARDS
    # --------------------------------------------------

    st.subheader("📊 Project Summary")

    total_records = len(test_data)

    total_models = len(MODEL_FILES)

    best_model_row = metrics.loc[
        metrics["ROC AUC"].idxmax()
    ]

    best_model_name = best_model_row["Model"]

    best_roc_auc = best_model_row["ROC AUC"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Testing Records",
        f"{total_records:,}"
    )

    col2.metric(
        "Available Models",
        f"{total_models}"
    )

    col3.metric(
        "Best Model",
        str(best_model_name)
    )

    col4.metric(
        "Best ROC AUC",
        f"{best_roc_auc:.3f}"
    )

    st.divider()

    # --------------------------------------------------
    # 2. SELECTED MODEL PERFORMANCE
    # --------------------------------------------------

    st.subheader("🎯 Selected Model Performance")

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
        "Accuracy",
        f"{selected_metrics['Accuracy']:.2%}"
    )

    c2.metric(
        "Precision",
        f"{selected_metrics['Precision']:.2%}"
    )

    c3.metric(
        "Recall",
        f"{selected_metrics['Recall']:.2%}"
    )

    c4.metric(
        "F1 Score",
        f"{selected_metrics['F1 Score']:.3f}"
    )

    c5.metric(
        "ROC AUC",
        f"{selected_metrics['ROC AUC']:.3f}"
    )

    st.caption(
        f"Selected Model: {model_name} | "
        f"Testing Records: {total_records:,} | "
        f"Classification Threshold: {threshold:.2f}"
    )

    st.divider()

    # --------------------------------------------------
    # 3. DATASET DISTRIBUTION
    # --------------------------------------------------

    st.subheader("📂 Dataset Analysis")

    left, right = st.columns(2)

    with left:

        st.markdown("#### Default Distribution")

        counts = (
            test_data[TARGET]
            .value_counts()
            .sort_index()
        )

        counts.index = counts.index.map({
            0: "No Default",
            1: "Default"
        })

        st.bar_chart(counts)

        st.caption(
            "Distribution of default and non-default "
            "records in the testing dataset."
        )

    with right:

        st.markdown("#### Model Performance Comparison")

        comparison_columns = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC AUC"
        ]

        st.bar_chart(
            metrics.set_index("Model")[comparison_columns]
        )

        st.caption(
            "Comparison of all trained machine learning models."
        )

    st.divider()

    # --------------------------------------------------
    # 4. TESTING DATASET PREVIEW
    # --------------------------------------------------

    st.subheader("📋 Testing Dataset Preview")

    st.write(
        "Below are the first 10 records from the testing dataset."
    )

    st.dataframe(
        test_data.head(10),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        f"Total testing records: {len(test_data):,}"
    )

    st.divider()

    # --------------------------------------------------
    # 5. MODEL AVAILABILITY
    # --------------------------------------------------

    st.subheader("🤖 Available Model Files")

    model_status = pd.DataFrame({
        "Model": list(MODEL_FILES.keys()),
        "File": list(MODEL_FILES.values()),
        "Status": ["Available"] * len(MODEL_FILES)
    })

    st.dataframe(
        model_status,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # --------------------------------------------------
    # 6. PROJECT INFORMATION
    # --------------------------------------------------

    st.subheader("ℹ️ About This Project")

    st.write(
        """
        This Credit Scoring Model is a machine learning
        application developed to demonstrate how historical
        financial information can be used to estimate
        credit default risk.
        """
    )

    feature1, feature2 = st.columns(2)

    with feature1:

        st.markdown("#### Key Features")

        st.markdown(
            """
            - Single Credit Prediction
            - Batch CSV Scoring
            - What-if Simulator
            - Prediction History
            - Model Performance Analytics
            - Interactive Threshold Analysis
            """
        )

    with feature2:

        st.markdown("#### Technologies Used")

        st.markdown(
            """
            - Python
            - Streamlit
            - Pandas and NumPy
            - Scikit-learn
            - Matplotlib
            - Plotly
            - Joblib
            """
        )

    st.info(
        "This application is an educational machine learning "
        "project. Its predictions are not intended for actual "
        "loan approval or financial decision-making."
    )


# ==========================================================
# PAGE 2: SINGLE PREDICTION
# ==========================================================

elif page == "🔎 Single Prediction":

    st.header("🔎 Single Credit Scoring Prediction")

    st.write(
        "Enter example financial details to calculate "
        "the selected model's output."
    )

    with st.form("single_prediction_form"):

        c1, c2, c3 = st.columns(3)

        with c1:

            income = st.number_input(
                "Monthly Income",
                min_value=0.0,
                value=45000.0,
                step=1000.0
            )

            debt = st.number_input(
                "Existing Monthly Debt",
                min_value=0.0,
                value=12000.0,
                step=500.0
            )

            utilization = st.slider(
                "Credit Utilization (%)",
                0.0, 100.0, 35.0
            )

            late = st.number_input(
                "Late Payments (12 Months)",
                min_value=0,
                max_value=12,
                value=1
            )

        with c2:

            missed = st.number_input(
                "Missed Payments (12 Months)",
                min_value=0,
                max_value=12,
                value=0
            )

            history = st.number_input(
                "Credit History (Years)",
                min_value=0.0,
                max_value=60.0,
                value=5.0
            )

            loan = st.number_input(
                "Requested Loan Amount",
                min_value=0.0,
                value=150000.0,
                step=5000.0
            )

            employment = st.number_input(
                "Employment Duration (Years)",
                min_value=0.0,
                max_value=60.0,
                value=3.0
            )

        with c3:

            savings = st.number_input(
                "Savings Balance",
                min_value=0.0,
                value=50000.0,
                step=1000.0
            )

            accounts = st.number_input(
                "Number of Credit Accounts",
                min_value=0,
                max_value=30,
                value=3
            )

            inquiries = st.number_input(
                "Credit Inquiries (6 Months)",
                min_value=0,
                max_value=30,
                value=1
            )

        submitted = st.form_submit_button(
            "Calculate Prediction",
            type="primary"
        )

    if submitted:

        payload = {
            "monthly_income": income,
            "existing_debt": debt,
            "credit_utilization": utilization,
            "late_payments_12m": late,
            "missed_payments_12m": missed,
            "credit_history_years": history,
            "loan_amount": loan,
            "employment_years": employment,
            "savings_balance": savings,
            "num_credit_accounts": accounts,
            "inquiries_6m": inquiries
        }

        try:

            result = calculate_prediction(payload)

            st.success("Prediction calculated successfully!")

            # ------------------------------------------
            # PREDICTION RESULTS
            # ------------------------------------------

            st.subheader("Prediction Results")

            a, b, c = st.columns(3)

            a.metric(
                "Model Score",
                f"{result['score']:.2%}"
            )

            b.metric(
                "Threshold",
                f"{threshold:.0%}"
            )

            c.metric(
                "Predicted Class",
                result["label"]
            )

            st.caption(
                "This score is a model output and should not "
                "be interpreted as a calibrated probability "
                "or a real credit decision."
            )

            
            # ------------------------------------------
            # INTERACTIVE MODEL SCORE
            # ------------------------------------------

            st.divider()

            st.subheader("Interactive Model Score")

            # Calculate model score
            score_percentage = float(
                np.clip(result["score"], 0.0, 1.0)
            ) * 100

            # Display model score
            st.write(
                f"Model Score: **{score_percentage:.2f}%**"
            )

            # ------------------------------------------
            # HORIZONTAL PROGRESS BAR
            # ------------------------------------------

            st.markdown(
                f"""
                <div style="
                    width: 100%;
                    background-color: #DCE6F1;
                    border-radius: 12px;
                    height: 18px;
                    overflow: hidden;
                    margin-top: 10px;
                    margin-bottom: 10px;
                ">
                    <div style="
                        width: {score_percentage:.2f}%;
                        background: linear-gradient(
                            90deg,
                            #2563EB,
                            #38BDF8
                        );
                        height: 18px;
                        border-radius: 12px;
                    ">
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.caption(
                f"Classification Threshold: {threshold:.0%}"
            )

            
            # ------------------------------------------
            # CIRCULAR MODEL SCORE GAUGE
            # ------------------------------------------

            st.divider()

            st.subheader("📊 Model Score Gauge")

            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=score_percentage,

                    title={
                        "text": "MODEL SCORE",
                        "font": {
                            "size": 22,
                            "color": "#1E293B"
                        }
                    },

                    number={
                        "suffix": "%",
                        "font": {
                            "size": 42,
                            "color": "#1D4ED8"
                        }
                    },

                    gauge={
                        "shape": "angular",

                        "axis": {
                            "range": [0, 100],
                            "tickwidth": 2,
                            "tickcolor": "#475569",
                            "tickfont": {
                                "size": 13,
                                "color": "#334155"
                            }
                        },

                        "bar": {
                            "color": "#2563EB",
                            "thickness": 0.30
                        },

                        "bgcolor": "#E2E8F0",

                        "borderwidth": 2,
                        "bordercolor": "#94A3B8",

                        "steps": [
                            {
                                "range": [0, 100],
                                "color": "#E2E8F0"
                            }
                        ],

                        "threshold": {
                            "line": {
                                "color": "#DC2626",
                                "width": 6
                            },
                            "thickness": 0.85,
                            "value": threshold * 100
                        }
                    }
                )
            )

            fig.update_layout(
                height=350,

                margin=dict(
                    l=45,
                    r=45,
                    t=90,
                    b=45
                ),

                paper_bgcolor="#FFFFFF",

                font={
                    "family": "Arial",
                    "color": "#1E293B",
                    "size": 15
                }
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                config={
                    "displayModeBar": False
                }
            )

            st.caption(
                "Blue: Model Score | "
                "Red marker: Classification Threshold"
            )


            # ------------------------------------------
            # DERIVED FEATURES
            # ------------------------------------------

            st.divider()

            st.subheader("Derived Features")

            st.dataframe(
                pd.DataFrame([
                    result["engineered_features"]
                ]),
                use_container_width=True
            )

            # ------------------------------------------
            # FEATURE IMPORTANCE
            # ------------------------------------------

            st.subheader("Feature Importance")

            importance = get_feature_importance(model)

            st.bar_chart(
                importance.head(10).set_index("Feature")
            )

            # ------------------------------------------
            # SAVE PREDICTION HISTORY
            # ------------------------------------------

            save_prediction_history(payload, result)

            # ------------------------------------------
            # DOWNLOAD RESULT
            # ------------------------------------------

            result_frame = pd.DataFrame([{
                **payload,
                "model_name": model_name,
                "model_score": result["score"],
                "predicted_class": result["predicted_class"],
                "model_flag": result["label"],
                "threshold": threshold
            }])

            st.download_button(
                "⬇️ Download Prediction Result",
                result_frame.to_csv(index=False),
                "credit_scoring_result.csv",
                "text/csv"
            )

        except Exception as exc:

            st.error(f"Prediction error: {exc}")

    else:

        st.info(
            "Enter the input values and click Calculate Prediction."
        )


# ==========================================================
# PAGE 3: BATCH SCORING
# ==========================================================

elif page == "📦 Batch Scoring":

    st.header("📦 Batch Credit Scoring")

    st.write(
        "Upload a CSV file containing the 11 input feature "
        "columns. The DEFAULT target column is not required."
    )

    batch_file = st.file_uploader(
        "Upload Batch CSV File",
        type=["csv"],
        key="batch_upload"
    )

    if batch_file is not None:

        try:

            batch_data = pd.read_csv(batch_file)

            st.subheader("Uploaded Dataset")

            st.dataframe(
                batch_data.head(10),
                use_container_width=True
            )

            if st.button(
                "Calculate Batch Predictions",
                type="primary"
            ):

                scored = score_batch(
                    model,
                    batch_data,
                    threshold=threshold
                )

                st.success(
                    f"Successfully processed {len(scored)} records."
                )

                st.subheader("Batch Prediction Results")

                st.dataframe(
                    scored,
                    use_container_width=True
                )

                st.subheader("Prediction Distribution")

                distribution = (
                    scored["model_flag"]
                    .value_counts()
                )

                st.bar_chart(distribution)

                st.download_button(
                    "⬇️ Download Scored Dataset",
                    scored.to_csv(index=False),
                    "batch_scored_results.csv",
                    "text/csv"
                )

        except Exception as exc:

            st.error(f"Batch scoring error: {exc}")

    else:

        st.info("Upload a CSV file to begin batch scoring.")


# ==========================================================
# PAGE 4: WHAT-IF SIMULATOR
# ==========================================================

elif page == "🔄 What-if Simulator":

    st.header("🔄 What-if Credit Simulator")

    st.write(
        "Change example input values and compare the model "
        "outputs before and after the changes."
    )

    default_values = get_default_payload()

    with st.form("what_if_form"):

        st.subheader("Modify Example Input Values")

        c1, c2, c3 = st.columns(3)

        with c1:

            sim_income = st.number_input(
                "Monthly Income",
                min_value=0.0,
                value=default_values["monthly_income"],
                step=1000.0
            )

            sim_debt = st.number_input(
                "Existing Monthly Debt",
                min_value=0.0,
                value=default_values["existing_debt"],
                step=500.0
            )

            sim_util = st.slider(
                "Credit Utilization (%)",
                0.0, 100.0, 35.0,
                key="sim_util"
            )

            sim_late = st.number_input(
                "Late Payments",
                min_value=0,
                max_value=12,
                value=1,
                key="sim_late"
            )

        with c2:

            sim_missed = st.number_input(
                "Missed Payments",
                min_value=0,
                max_value=12,
                value=0,
                key="sim_missed"
            )

            sim_history = st.number_input(
                "Credit History (Years)",
                min_value=0.0,
                max_value=60.0,
                value=5.0,
                key="sim_history"
            )

            sim_loan = st.number_input(
                "Loan Amount",
                min_value=0.0,
                value=150000.0,
                step=5000.0,
                key="sim_loan"
            )

            sim_employment = st.number_input(
                "Employment Years",
                min_value=0.0,
                max_value=60.0,
                value=3.0,
                key="sim_employment"
            )

        with c3:

            sim_savings = st.number_input(
                "Savings Balance",
                min_value=0.0,
                value=50000.0,
                step=1000.0,
                key="sim_savings"
            )

            sim_accounts = st.number_input(
                "Credit Accounts",
                min_value=0,
                max_value=30,
                value=3,
                key="sim_accounts"
            )

            sim_inquiries = st.number_input(
                "Credit Inquiries",
                min_value=0,
                max_value=30,
                value=1,
                key="sim_inquiries"
            )

        simulate = st.form_submit_button(
            "Run What-if Simulation",
            type="primary"
        )

    if simulate:

        modified_payload = {
            "monthly_income": sim_income,
            "existing_debt": sim_debt,
            "credit_utilization": sim_util,
            "late_payments_12m": sim_late,
            "missed_payments_12m": sim_missed,
            "credit_history_years": sim_history,
            "loan_amount": sim_loan,
            "employment_years": sim_employment,
            "savings_balance": sim_savings,
            "num_credit_accounts": sim_accounts,
            "inquiries_6m": sim_inquiries
        }

        try:

            baseline = calculate_prediction(default_values)

            modified = calculate_prediction(modified_payload)

            st.subheader("Simulation Comparison")

            col1, col2 = st.columns(2)

            with col1:

                st.markdown("### Original Example")

                st.metric(
                    "Model Score",
                    f"{baseline['score']:.2%}"
                )

                st.metric(
                    "Predicted Class",
                    baseline["label"]
                )

            with col2:

                st.markdown("### Modified Example")

                st.metric(
                    "Model Score",
                    f"{modified['score']:.2%}",
                    delta=(
                        f"{(modified['score'] - baseline['score']):+.2%}"
                    )
                )

                st.metric(
                    "Predicted Class",
                    modified["label"]
                )

            comparison = pd.DataFrame({
                "Example": ["Original", "Modified"],
                "Model Score": [
                    baseline["score"],
                    modified["score"]
                ]
            })

            st.bar_chart(
                comparison.set_index("Example")
            )

            st.info(
                "This simulator demonstrates how changing input "
                "values affects model outputs. It does not establish "
                "that changing any financial factor will cause a "
                "real-world credit outcome."
            )

        except Exception as exc:

            st.error(f"Simulation error: {exc}")



# ==========================================================
# PAGE 5: ADVANCED PREDICTION HISTORY
# ==========================================================

elif page == "📜 Prediction History":

    st.header("📜 Prediction History Dashboard")

    st.write(
        "View, search, filter and download your previous "
        "credit scoring predictions."
    )

    history = st.session_state.prediction_history

    if history:

        history_df = pd.DataFrame(history)

        # --------------------------------------------------
        # 1. SUMMARY METRICS
        # --------------------------------------------------

        st.subheader("📊 Prediction Summary")

        total_predictions = len(history_df)

        default_count = (
            history_df["Predicted Class"] == 1
        ).sum()

        non_default_count = (
            history_df["Predicted Class"] == 0
        ).sum()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Predictions",
            total_predictions
        )

        col2.metric(
            "Default Predictions",
            int(default_count)
        )

        col3.metric(
            "Non-Default Predictions",
            int(non_default_count)
        )

        st.divider()

        # --------------------------------------------------
        # 2. PREDICTION DISTRIBUTION
        # --------------------------------------------------

        st.subheader("📈 Prediction Distribution")

        distribution = pd.Series({
            "No Default": int(non_default_count),
            "Default": int(default_count)
        })

        st.bar_chart(distribution)

        st.divider()

        # --------------------------------------------------
        # 3. SEARCH AND FILTER
        # --------------------------------------------------

        st.subheader("🔍 Search and Filter Predictions")

        search_col, filter_col = st.columns(2)

        with search_col:

            search_text = st.text_input(
                "Search Prediction",
                placeholder="Enter model name or prediction..."
            )

        with filter_col:

            filter_option = st.selectbox(
                "Filter by Prediction",
                [
                    "All Predictions",
                    "Default",
                    "No Default"
                ]
            )

        filtered_df = history_df.copy()

        # Search across available text columns

        if search_text:

            text_columns = filtered_df.select_dtypes(
                include=["object", "string"]
            ).columns

            if len(text_columns) > 0:

                search_mask = filtered_df[
                    text_columns
                ].astype(str).apply(
                    lambda column: column.str.contains(
                        search_text,
                        case=False,
                        na=False,
                        regex=False
                    )
                ).any(axis=1)

                filtered_df = filtered_df[search_mask]

        # Apply prediction filter

        if filter_option == "Default":

            filtered_df = filtered_df[
                filtered_df["Predicted Class"] == 1
            ]

        elif filter_option == "No Default":

            filtered_df = filtered_df[
                filtered_df["Predicted Class"] == 0
            ]

        st.caption(
            f"Showing {len(filtered_df)} of "
            f"{total_predictions} predictions."
        )

        # --------------------------------------------------
        # 4. HISTORY TABLE
        # --------------------------------------------------

        st.subheader("📋 Prediction Records")

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True
        )

        # --------------------------------------------------
        # 5. DOWNLOAD HISTORY
        # --------------------------------------------------

        st.divider()

        st.subheader("⬇️ Download Prediction Reports")

        download_col1, download_col2 = st.columns(2)

        with download_col1:

            st.download_button(
                label="Download All History CSV",
                data=history_df.to_csv(
                    index=False
                ).encode("utf-8"),

                file_name="complete_prediction_history.csv",

                mime="text/csv",

                use_container_width=True
            )

        with download_col2:

            st.download_button(
                label="Download Filtered History CSV",
                data=filtered_df.to_csv(
                    index=False
                ).encode("utf-8"),

                file_name="filtered_prediction_history.csv",

                mime="text/csv",

                use_container_width=True
            )

        # --------------------------------------------------
        # 6. CLEAR HISTORY
        # --------------------------------------------------

        st.divider()

        st.subheader("🗑️ Manage Prediction History")

        if st.button(
            "Clear Prediction History",
            type="secondary"
        ):

            st.session_state.prediction_history = []

            st.rerun()

    else:

        st.info(
            "No predictions have been recorded in this session. "
            "Make a prediction from the Single Prediction page."
        )



# ==========================================================
# PAGE 6: MODEL ANALYTICS
# ==========================================================

elif page == "📈 Model Analytics":

    st.header("📈 Model Analytics")

    # --------------------------------------------------
    # 1. MODEL PERFORMANCE COMPARISON
    # --------------------------------------------------

    st.subheader("1. Model Performance Comparison")

    st.dataframe(
        metrics.style.format({
            "Accuracy": "{:.3f}",
            "Precision": "{:.3f}",
            "Recall": "{:.3f}",
            "F1 Score": "{:.3f}",
            "ROC AUC": "{:.3f}"
        }),
        use_container_width=True
    )

    metric_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC AUC"
    ]

    st.bar_chart(
        metrics.set_index("Model")[metric_columns]
    )

    st.divider()

    # --------------------------------------------------
    # 2. CONFUSION MATRIX
    # --------------------------------------------------

    st.subheader("2. Confusion Matrix")

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(4, 3), dpi=100)

    ax.imshow(cm, cmap="Blues")

    ax.set_title(
        f"Confusion Matrix - {model_name}",
        fontsize=11
    )

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["No Default", "Default"])
    ax.set_yticklabels(["No Default", "Default"])

    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="black",
                fontsize=11
            )

    fig.tight_layout()

    st.pyplot(fig, use_container_width=False)

    plt.close(fig)

    tn, fp, fn, tp = cm.ravel()

    a, b, c, d = st.columns(4)

    a.metric("True Negative", int(tn))
    b.metric("False Positive", int(fp))
    c.metric("False Negative", int(fn))
    d.metric("True Positive", int(tp))

    st.divider()

    # --------------------------------------------------
    # 3. ROC CURVE
    # --------------------------------------------------

    st.subheader("3. ROC Curve")

    fpr, tpr, _ = roc_curve(
        y_true,
        y_prob
    )

    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(4, 3), dpi=100)

    ax.plot(
        fpr,
        tpr,
        label=f"AUC = {roc_auc:.3f}",
        linewidth=2
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")

    ax.set_title(f"ROC Curve - {model_name}")

    ax.legend(loc="lower right")
    ax.grid(alpha=0.2)

    fig.tight_layout()

    st.pyplot(fig, use_container_width=False)

    plt.close(fig)

    st.metric(
        "ROC AUC Score",
        f"{roc_auc:.3f}"
    )

    st.divider()

    # --------------------------------------------------
    # 4. FEATURE IMPORTANCE
    # --------------------------------------------------

    st.subheader("4. Feature Importance")

    importance = get_feature_importance(model)

    st.bar_chart(
        importance.head(12).set_index("Feature")
    )

    st.dataframe(
        importance,
        use_container_width=True
    )

    st.caption(
        "Feature importance is calculated from the selected model. "
        "For Logistic Regression, absolute coefficient values are used."
    )

    st.divider()

    # --------------------------------------------------
    # 5. INTERACTIVE CLASSIFICATION THRESHOLD
    # --------------------------------------------------

    st.subheader("5. Interactive Classification Threshold")

    st.write(
        "Move the slider to change the classification threshold "
        "and observe how model performance changes."
    )

    selected_threshold = st.slider(
        "Adjust Classification Threshold",
        min_value=0.0,
        max_value=1.0,
        value=float(threshold),
        step=0.01,
        format="%.2f",
        key="analytics_threshold"
    )

    # Convert probabilities into predicted classes

    threshold_predictions = (
        np.asarray(y_prob) >= selected_threshold
    ).astype(int)

    # Calculate dynamic metrics

    dynamic_accuracy = np.mean(
        np.asarray(y_true) == threshold_predictions
    )

    dynamic_precision = precision_score(
        y_true,
        threshold_predictions,
        zero_division=0
    )

    dynamic_recall = recall_score(
        y_true,
        threshold_predictions,
        zero_division=0
    )

    dynamic_f1 = f1_score(
        y_true,
        threshold_predictions,
        zero_division=0
    )

    # Display dynamic metrics

    st.subheader("Updated Model Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Accuracy",
        f"{dynamic_accuracy:.2%}"
    )

    col2.metric(
        "Precision",
        f"{dynamic_precision:.2%}"
    )

    col3.metric(
        "Recall",
        f"{dynamic_recall:.2%}"
    )

    col4.metric(
        "F1 Score",
        f"{dynamic_f1:.2%}"
    )

    # Updated confusion matrix

    st.subheader("Updated Confusion Matrix")

    dynamic_cm = confusion_matrix(
        y_true,
        threshold_predictions,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(4, 3), dpi=100)

    ax.imshow(dynamic_cm, cmap="Blues")

    ax.set_title(
        f"Threshold = {selected_threshold:.2f}"
    )

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["No Default", "Default"])
    ax.set_yticklabels(["No Default", "Default"])

    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(dynamic_cm[i, j]),
                ha="center",
                va="center",
                color="black",
                fontsize=11
            )

    fig.tight_layout()

    st.pyplot(fig, use_container_width=False)

    plt.close(fig)

    st.info(
        "Increasing the threshold generally makes the model "
        "less likely to predict default. Decreasing it generally "
        "makes the model more likely to predict default. "
        "The actual impact depends on the test data."
    )

    st.caption(
        "All analytics use the held-out testing dataset. "
        "These are educational model outputs, not real credit decisions."
    )



# ==========================================================
# 10. FOOTER
# ==========================================================

st.divider()

st.caption(
    "Advanced Credit Scoring Model | Machine Learning Project | "
    "Educational Demonstration Only"
)

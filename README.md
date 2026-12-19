# CodeAlpha Credit Scoring Model 

## Project Overview

The **Credit Scoring Model** is a machine learning-based application developed using Python and Streamlit. The project predicts the credit risk of customers based on their financial information and historical credit behaviour.

The application uses multiple machine learning algorithms to classify customers into default and non-default categories. It also provides an interactive dashboard where users can enter financial details, upload datasets, compare models, and explore prediction results.

This project was developed as part of the **CodeAlpha Machine Learning Internship – Task 1**.

## Objectives

- Develop a machine learning model for credit risk prediction.
- Analyse customer financial and credit-related information.
- Compare multiple classification algorithms.
- Evaluate model performance using standard metrics.
- Build an interactive and user-friendly Streamlit dashboard.
- Support single and batch credit scoring predictions.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical calculations |
| Scikit-learn | Machine learning algorithms |
| Streamlit | Interactive web application |
| Matplotlib | Data visualization |
| Plotly | Interactive charts and gauges |
| Joblib | Saving and loading trained models |

## Machine Learning Algorithms

The project implements four machine learning algorithms:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. Gradient Boosting Classifier

These algorithms are compared using different evaluation metrics to understand their performance.

## Dataset Information

The project uses a credit scoring dataset containing 2,500 records and 12 columns.

### Input Features

- Monthly Income
- Existing Debt
- Credit Utilization
- Late Payments in Last 12 Months
- Missed Payments in Last 12 Months
- Credit History Years
- Loan Amount
- Employment Years
- Savings Balance
- Number of Credit Accounts
- Credit Inquiries in Last 6 Months

### Target Variable

`DEFAULT`

- 0 – Non-Default
- 1 – Default

## Key Features

### 1. Overview Dashboard
- Displays project summary and dataset information.
- Shows important model performance metrics.
- Provides model comparison charts.
- Displays dataset previews and model information.

### 2. Single Prediction
- Accepts individual customer financial details.
- Predicts the customer's credit risk category.
- Displays the model score using an interactive progress bar and gauge.
- Shows the selected classification threshold.

### 3. Batch Scoring
- Supports CSV file uploads.
- Generates predictions for multiple customer records.
- Allows users to download prediction results.

### 4. What-if Simulator
- Allows users to modify financial input values.
- Helps explore how changes in financial information affect model predictions.

### 5. Prediction History
- Stores predictions during the current application session.
- Displays prediction summary and distribution.
- Provides search and filtering options.
- Allows users to download prediction history as CSV.

### 6. Model Analytics
- Displays model performance comparisons.
- Visualizes confusion matrices.
- Displays ROC curves.
- Shows feature importance where supported.
- Includes an interactive classification threshold analysis.

## Model Evaluation Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC Score

These metrics help analyse the classification performance of the different algorithms.

## Project Structure

```text
CodeAlpha_CreditScoringModel-Advanced/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── sample_credit_data.csv
│
├── models/
│   ├── best_model.joblib
│   ├── logistic_regression.joblib
│   ├── decision_tree.joblib
│   ├── random_forest.joblib
│   └── gradient_boosting.joblib
│
├── reports/
│   ├── model_metrics.csv
│   └── evaluation reports and charts
│
├── screenshots/
│   └── Application screenshots
│
└── src/
    └── advanced_credit.py
```

## Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/CodeAlpha_CreditScoringModel.git
```

### Step 2: Navigate to the Project Folder

```bash
cd CodeAlpha_CreditScoringModel
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your web browser.

## Application Screenshots

### 1. Overview Dashboard
![Overview Dashboard](Screenshots/overview.png)

### 2. Single Prediction
![Single Prediction](Screenshots/single_prediction.png)

### 3. Batch Scoring
![Batch Scoring](Screenshots/batch_scoring.png)

### 4. Prediction History
![Prediction History](Screenshots/prediction_history.png)

### 5. Model Comparison
![Model Comparison](Screenshots/model_comparison.png)

### 6. Confusion Matrix
![Confusion Matrix](Screenshots/confusion_matric.png)

### 7. ROC Curve
![ROC Curve](Screenshots/roc_curve.png)

### 8. Simulator Comparison
![Simulator Comparison](Screenshots/simulator_comparison.png)
## Results and Performance

The project compares four machine learning models using Accuracy, Precision, Recall, F1 Score, and ROC-AUC.

The best-performing model can be identified using the evaluation results. The application also provides visual comparisons to make model performance easier to understand.

## Future Enhancements

- Integrate a larger real-world credit dataset.
- Improve prediction performance through hyperparameter tuning.
- Add explainable AI techniques.
- Implement customer risk categorization.
- Add database integration for persistent prediction history.
- Improve model monitoring and reporting features.

## Disclaimer

This project is developed for educational and demonstration purposes as part of a machine learning internship assignment. The predictions are generated by trained machine learning models and should not be used as the sole basis for real-world financial or credit approval decisions.

## Author

**Developed as part of the CodeAlpha Machine Learning Internship.**

## Acknowledgement

I would like to thank CodeAlpha for providing the opportunity to work on this machine learning project and improve my practical knowledge of Python, machine learning, data analysis, and application development.

---


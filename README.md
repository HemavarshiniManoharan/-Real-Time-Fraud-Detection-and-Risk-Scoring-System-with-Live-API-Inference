# 🛡️ Real-Time Fraud & Risk Scoring System

### 1. Project Title

🛡️ **Real-Time Fraud & Risk Scoring System Using Machine Learning**

A machine learning-based financial transaction fraud detection project developed using Python, XGBoost, Random Forest, and Logistic Regression to identify potentially fraudulent transactions, estimate fraud probability, and classify transaction risk levels. The project also integrates SHAP for model explainability, Streamlit for interactive fraud monitoring, and FastAPI for prediction services.

---

### 2. Short Description

The Real-Time Fraud & Risk Scoring System is an end-to-end machine learning project designed to detect potentially fraudulent financial transactions using historical transaction data.

The project involves dataset exploration, data cleaning, feature engineering, preprocessing, model development, chronological validation, and performance evaluation.

Three machine learning algorithms — Logistic Regression, Random Forest, and XGBoost — are developed and evaluated. XGBoost is selected based on its validation performance and used for final chronological testing.

The system also includes SHAP-based model explainability, an interactive Streamlit dashboard for transaction monitoring, and FastAPI integration for generating fraud predictions.

The dashboard demonstrates simulated transaction monitoring using historical IEEE-CIS dataset records.

---

### 3. Tech Stack

- 🐍 **Python** – Used for data processing, machine learning, and application development.
- 🐼 **Pandas** – Used for dataset loading, manipulation, and analysis.
- 🔢 **NumPy** – Used for numerical operations and data transformations.
- 📊 **Matplotlib** – Used for exploratory data analysis and visualizations.
- 🤖 **Scikit-learn** – Used for preprocessing, classification, model evaluation, and machine learning pipelines.
- 🚀 **XGBoost** – Used for gradient boosting-based fraud classification.
- 🌳 **Random Forest** – Used for ensemble-based fraud detection.
- 📈 **Logistic Regression** – Used as a baseline classification model.
- 🔍 **SHAP** – Used for explaining model predictions and feature contributions.
- 📦 **SciPy** – Used for sparse matrix operations and processed data storage.
- 📊 **Streamlit** – Used to develop the interactive fraud monitoring dashboard.
- ⚡ **FastAPI** – Used to build REST API endpoints for fraud prediction.
- 🔗 **Uvicorn** – Used to run the FastAPI application.
- 💾 **Joblib** – Used to save and load trained machine learning models and preprocessing objects.
- 💻 **Visual Studio Code** – Used for project development.

---

### 4. Data Source

The project uses the **IEEE-CIS Fraud Detection Dataset**, available through Kaggle.

Dataset link:

https://www.kaggle.com/competitions/ieee-fraud-detection

The dataset contains anonymized financial transaction information and identity-related features for identifying fraudulent transactions.

The original transaction dataset contains:

- Total Transactions: 590,540
- Legitimate Transactions: 569,877
- Fraudulent Transactions: 20,663
- Fraud Percentage: Approximately 3.50%

A representative subset of 200,784 transactions was selected for this project to support manageable data processing and model development.

The selected dataset contains:

- Legitimate Transactions: 193,760
- Fraudulent Transactions: 7,024
- Fraud Percentage: Approximately 3.50%

The dataset includes transaction amounts, transaction time, card-related features, product categories, email-domain information, and anonymized identity-related features.

---

### 5. Features

- 📂 Dataset Loading and Inspection
- 🔍 Dataset Quality Checks
- 📊 Exploratory Data Analysis
- ⚖️ Fraud and Legitimate Transaction Distribution Analysis
- 📉 Missing Value Analysis
- 🔗 Transaction and Identity Dataset Merging
- 🧹 Data Cleaning
- ⚙️ Feature Engineering
- 🕒 Transaction Day and Hour Extraction
- 💰 Transaction Amount Log Transformation
- 🏷️ Categorical Feature Encoding
- 🔢 Numerical Feature Scaling
- 🧩 Missing Value Imputation
- ✂️ Chronological Train, Validation, and Test Splitting
- 🤖 Logistic Regression Model Development
- 🌳 Random Forest Model Development
- 🚀 XGBoost Model Development
- 📊 Model Performance Comparison
- 🎯 Classification Threshold Optimization
- 📈 Fraud Probability Prediction
- 📋 Confusion Matrix and Classification Report
- 🔍 Feature Importance Analysis
- 🧠 SHAP-Based Model Explainability
- 📊 Interactive Streamlit Monitoring Dashboard
- ⚡ FastAPI Prediction Integration
- 🚨 Fraud Risk Classification
- 📤 Transaction CSV Export

---

### Business Problem

Financial fraud is a major challenge in digital payments and financial transactions. Identifying suspicious transactions accurately is important because fraudulent activities can result in financial losses.

Traditional transaction monitoring may require extensive manual analysis, particularly when transaction volumes are high and fraudulent transactions represent only a small percentage of total activity.

This project explores how machine learning can help analyse transaction patterns, estimate fraud probabilities, and identify potentially suspicious transactions.

### Goal of the Project

The goal is to develop an experimental machine learning-based fraud detection workflow that:

- Classifies transactions as potentially fraudulent or legitimate.
- Calculates the probability of fraud.
- Assigns transaction risk levels.
- Evaluates multiple machine learning algorithms.
- Explains model predictions using SHAP.
- Provides an interactive transaction monitoring dashboard.
- Exposes prediction functionality through FastAPI.

### Key Analysis Areas

- Fraud Dataset Exploration
- Class Imbalance Analysis
- Missing Value Analysis
- Transaction Feature Analysis
- Feature Engineering
- Data Preprocessing
- Chronological Data Splitting
- Logistic Regression Classification
- Random Forest Classification
- XGBoost Classification
- Validation-Based Threshold Selection
- Model Performance Comparison
- Final Chronological Test Evaluation
- Feature Importance Analysis
- SHAP Explainability
- Fraud Probability Analysis
- Risk-Level Classification
- Interactive Dashboard Development
- REST API Integration

---

### 6. Machine Learning Models

Three classification algorithms were implemented and evaluated.

**1. Logistic Regression**

Used as a baseline classification model to estimate the probability of a transaction being fraudulent.

**2. Random Forest**

An ensemble learning algorithm that combines multiple decision trees to identify transaction patterns and classify potentially fraudulent activity.

**3. XGBoost**

A gradient boosting algorithm that builds decision trees sequentially to improve predictive performance.

XGBoost was selected as the final candidate based on its chronological validation performance.

### 7. Chronological Model Validation

To evaluate the model using a time-aware approach, the dataset was sorted using the TransactionDT feature and divided chronologically.

| Dataset | Percentage | Records |
|---|---:|---:|
| Training | 70% | 140,548 |
| Validation | 15% | 30,118 |
| Testing | 15% | 30,118 |

The preprocessing pipeline was fitted only on training data and then applied to validation and test datasets to avoid preprocessing data leakage.

The classification threshold was selected using validation data.

**Selected XGBoost Threshold: 0.75**

---

### 8. Final XGBoost Model Performance

The selected XGBoost model was evaluated on the final chronological test dataset containing 30,118 transactions.

| Evaluation Metric | Final Result |
|---|---:|
| Accuracy | 94.52% |
| Precision | 27.04% |
| Recall | 33.33% |
| F1-Score | 29.86% |
| ROC-AUC | 0.7885 |
| PR-AUC | 0.2340 |
| False Positive Rate | 3.26% |

**Classification Threshold:** 0.75

### Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 28,118 | 947 |
| Actual Fraud | 702 | 351 |

The model correctly identified 351 fraudulent transactions and 28,118 legitimate transactions in the final test dataset.

These results demonstrate the model's ability to identify potential fraud while also highlighting the challenges of detecting fraudulent transactions in an imbalanced dataset.

---

### 9. Explainable AI – SHAP

SHAP (SHapley Additive exPlanations) was implemented to understand how different transaction features influence model predictions.

The explainability workflow includes:

- SHAP Summary Plot
- Feature Importance Analysis
- Individual Transaction Explanation
- Feature Contribution Analysis
- Model Prediction Interpretation

SHAP helps understand which features contribute positively or negatively to an individual model prediction.

It explains model behaviour and does not establish the actual cause of a fraudulent transaction.

---

### 10. Streamlit Fraud Monitoring Dashboard

An interactive dashboard was developed using Streamlit to demonstrate transaction monitoring and fraud prediction.

Dashboard features include:

- 📊 Total Transactions
- 🚨 Fraud Alerts
- 🔍 Transactions to Review
- 📈 Average Fraud Probability
- 📋 Transaction Monitoring Table
- 📊 Fraud Probability Distribution
- ⚠️ Risk-Level Classification
- 🧠 Individual Transaction Explanation
- 📤 CSV Export
- 🔗 FastAPI Prediction Integration

### Risk Classification

Transactions are categorized based on their predicted fraud probability.

- 🔴 **HIGH RISK** – Fraud probability greater than or equal to 0.75.
- 🟠 **MEDIUM RISK** – Fraud probability from 0.40 to below 0.75.
- 🟢 **LOW RISK** – Fraud probability below 0.40.

The HIGH risk threshold is based on the validation-selected model threshold. MEDIUM and LOW are additional dashboard display categories.

The dashboard uses simulated transactions generated from historical IEEE-CIS dataset records. It does not receive actual live banking transactions.

---

### 11. FastAPI Prediction Integration

FastAPI was used to develop a REST API for machine learning-based transaction predictions.

The API loads the trained XGBoost model, preprocessing pipeline, and selected classification threshold.

It receives transaction features, preprocesses the input, generates fraud probability, and returns a prediction response.

### API Endpoints

- `/` – API information.
- `/health` – API health check.
- `/sample-input` – Sample transaction input.
- `/predict` – Transaction fraud prediction.
- `/demo-predict` – Demonstration prediction.
- `/model-info` – Model information.

Swagger API documentation is available through:

`http://127.0.0.1:8000/docs`

### Streamlit and FastAPI Integration

The Streamlit dashboard sends transaction features to the FastAPI prediction endpoint.

The API processes the transaction and returns:

- Transaction ID
- Transaction Amount
- Fraud Probability
- Fraud Probability Percentage
- Risk Level
- Prediction Result
- Decision Threshold
- Model Information

This integration demonstrates how a trained machine learning model can be exposed through an API and connected to an interactive application.

---

### 12. Project Files

Important project files include:

- `20_live_fraud_monitor.py` – Streamlit fraud monitoring dashboard.
- `21_fraud_prediction_api.py` – FastAPI prediction application.
- `23_time_based_split.py` – Chronological dataset splitting.
- `24_time_based_preprocessing.py` – Time-based preprocessing pipeline.
- `25_time_random_forest.py` – Chronological Random Forest model.
- `26_time_logistic_regression.py` – Chronological Logistic Regression model.
- `27_time_xgboost.py` – Chronological XGBoost model development.
- `28_final_xgboost_test.py` – Final XGBoost test evaluation.
- `27_time_xgboost.pkl` – Saved XGBoost model.
- `24_time_preprocessor.pkl` – Saved preprocessing pipeline.
- `27_time_xgb_threshold.pkl` – Saved classification threshold.
- `28_final_test_results.csv` – Final chronological test results.
- `18_feature_importance.csv` – Feature importance results.
- `19_shap_summary.png` – SHAP summary visualization, if retained.
- `19_shap_feature_importance.csv` – SHAP feature importance results, if retained.
- `19_individual_transaction_explanation.png` – Individual SHAP explanation, if retained.
- `23_train_time.csv` – Chronological training dataset.
- `23_validation_time.csv` – Chronological validation dataset.
- `23_test_time.csv` – Chronological test dataset.

*Include only the files that are actually present in the repository. Large datasets and model files can be excluded from GitHub when appropriate.*

---

### 13. How to Run the Project

**Step 1 – Install Dependencies**

```bash
pip install pandas numpy matplotlib scikit-learn xgboost shap streamlit fastapi uvicorn scipy joblib requests
```

**Step 2 – Start FastAPI**

Open a terminal in the project directory:

```powershell
python -m uvicorn 21_fraud_prediction_api:app --reload
```

**Step 3 – Start Streamlit**

Open a second terminal:

```powershell
python -m streamlit run 20_live_fraud_monitor.py
```

**Step 4 – Open the Applications**

Streamlit Dashboard:

`http://localhost:8501`

FastAPI Documentation:

`http://127.0.0.1:8000/docs`

The trained model, preprocessing pipeline, threshold file, and required dataset files must be available in the expected project paths before running the applications.

---

### 14. Key Project Learnings

- Handling highly imbalanced financial transaction datasets.
- Performing exploratory data analysis and feature engineering.
- Building machine learning classification pipelines.
- Comparing multiple classification algorithms.
- Implementing chronological validation and testing.
- Understanding precision, recall, F1-score, ROC-AUC, and PR-AUC.
- Selecting classification thresholds using validation data.
- Explaining machine learning predictions using SHAP.
- Developing interactive dashboards using Streamlit.
- Building REST APIs using FastAPI.
- Integrating machine learning models with web applications.
- Generating simulated transaction predictions.

---

### 15. Key Outcomes & Insights

The project demonstrates:

- Application of machine learning to financial fraud detection.
- Identification of potentially fraudulent transactions.
- Fraud probability estimation and risk classification.
- Comparison of Logistic Regression, Random Forest, and XGBoost.
- Chronological model validation and final testing.
- SHAP-based model explainability.
- Interactive fraud monitoring using Streamlit.
- Machine learning prediction services using FastAPI.
- Integration of data science, machine learning, explainable AI, and application development in one project.

---

### 16. Future Improvements

- Integrate a secure real-time transaction data source.
- Implement persistent transaction storage using a database.
- Add authentication and authorization to API endpoints.
- Improve fraud detection recall while controlling false positives.
- Implement model monitoring and data drift detection.
- Explore additional feature engineering and model optimization.
- Deploy the dashboard and API to a cloud platform.

---

### 17. Project Preview

The project dashboard demonstrates simulated transaction monitoring, fraud probability estimation, risk classification, transaction-level predictions, and API integration.

The project also includes model evaluation reports, feature importance visualizations, and SHAP-based prediction explanations.

---

### 18. Tools Used

**Python | Pandas | NumPy | Matplotlib | Scikit-learn | Logistic Regression | Random Forest | XGBoost | SHAP | Streamlit | FastAPI | Uvicorn | SciPy | Joblib | Machine Learning | Fraud Detection | Explainable AI | REST API**

---

### 👩‍💻 Author

**Hemavarshini Manoharan**

[GitHub](https://github.com/HemavarshiniManoharan) | [LinkedIn](https://www.linkedin.com/in/hemavarshini-m-1b95072b3/)

---

**Disclaimer:** This project is developed for educational and portfolio demonstration purposes. It uses historical IEEE-CIS data and simulated transactions. It is not connected to any real banking system or payment gateway and is not a production-ready fraud detection solution.

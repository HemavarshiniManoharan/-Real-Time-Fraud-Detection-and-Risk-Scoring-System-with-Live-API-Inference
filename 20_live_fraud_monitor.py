
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import random
import shap
import xgboost as xgb
import matplotlib.pyplot as plt
import requests

from datetime import datetime


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Real-Time Fraud Monitoring",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Real-Time Fraud & Risk Scoring System")

st.caption(
    "Machine Learning | XGBoost | SHAP Explainable AI"
)

st.warning(
    "DEMO MODE: Transactions are simulated using sampled "
    "historical IEEE-CIS features. This is not a live banking connection."
)


# ==================================================
# 2. LOAD MODEL AND RESOURCES
# ==================================================

@st.cache_resource
def load_resources():

    print("Loading XGBoost model...")
    model = joblib.load("27_time_xgboost.pkl")

    print("Loading preprocessor...")
    preprocessor = joblib.load("24_time_preprocessor.pkl")

    print("Loading threshold...")
    threshold = float(
        joblib.load("27_time_xgb_threshold.pkl")
    )

    print("Loading simulation dataset...")
    training_data = pd.read_csv("23_train_time.csv")

    # Remove target and transaction ID
    training_data = training_data.drop(
        columns=["TransactionID", "isFraud"],
        errors="ignore"
    )

    # Match expected input features
    expected_columns = list(
        preprocessor.feature_names_in_
    )

    training_data = training_data.reindex(
        columns=expected_columns
    )

    if training_data.empty:
        raise ValueError("Training dataset is empty.")

    # Identify numerical and categorical columns
    numerical_columns = []
    categorical_columns = []

    for name, transformer, columns in preprocessor.transformers_:

        if name == "num":
            numerical_columns = list(columns)

        elif name == "cat":
            categorical_columns = list(columns)

    # Safely convert numerical values
    for column in numerical_columns:

        training_data[column] = pd.to_numeric(
            training_data[column],
            errors="coerce"
        )

    # Safely convert categorical values
    for column in categorical_columns:

        training_data[column] = training_data[column].map(
            lambda value: np.nan
            if pd.isna(value)
            else str(value)
        )

    # Remove rows with invalid numerical values only if
    # all numerical fields are missing in that row
    if numerical_columns:

        valid_rows = ~training_data[
            numerical_columns
        ].isna().all(axis=1)

        training_data = training_data.loc[
            valid_rows
        ].reset_index(drop=True)

    if training_data.empty:
        raise ValueError(
            "No usable rows remain in the simulation dataset."
        )

    # Get transformed feature names
    feature_names = preprocessor.get_feature_names_out()

    # Test preprocessing using one sample
    test_sample = training_data.iloc[[0]].copy()

    test_processed = preprocessor.transform(test_sample)

    # Verify model prediction
    test_probability = model.predict_proba(
        test_processed
    )[0, 1]

    print("Resource loading successful!")
    print("Threshold:", threshold)
    print("Input features:", len(expected_columns))
    print("Transformed features:", len(feature_names))
    print("Test probability:", test_probability)

    return (
        model,
        preprocessor,
        threshold,
        training_data,
        feature_names,
        categorical_columns
    )


try:

    (
        model,
        preprocessor,
        threshold,
        training_data,
        feature_names,
        categorical_columns
    ) = load_resources()

except Exception as error:

    st.error("Resource loading failed.")

    st.exception(error)

    st.stop()


# ==================================================
# 3. SESSION STATE
# ==================================================

if "transactions" not in st.session_state:
    st.session_state.transactions = []

if "transaction_counter" not in st.session_state:
    st.session_state.transaction_counter = 0

if "latest_api_result" not in st.session_state:
    st.session_state.latest_api_result = None

if "latest_api_transaction_id" not in st.session_state:
    st.session_state.latest_api_transaction_id = None


# ==================================================
# 4. PREPROCESS TRANSACTION
# ==================================================

def preprocess_transaction(row):

    raw_data = pd.DataFrame([row])

    raw_data = raw_data.reindex(
        columns=preprocessor.feature_names_in_
    )

    for column in categorical_columns:

        if column in raw_data.columns:

            raw_data[column] = raw_data[column].map(
                lambda value: np.nan
                if pd.isna(value)
                else str(value)
            )

    processed = preprocessor.transform(raw_data)

    return processed


# ==================================================
# 5. PREPARE FEATURES FOR FASTAPI
# ==================================================

def prepare_api_features(row):

    api_features = {}

    for column in training_data.columns:

        value = row[column]

        if pd.isna(value):

            api_features[column] = None

        elif isinstance(value, np.generic):

            api_features[column] = value.item()

        else:

            api_features[column] = value

    return api_features


# ==================================================
# 6. GENERATE SIMULATED TRANSACTIONS
# ==================================================

def generate_transactions(count):

    results = []

    for _ in range(count):

        index = random.randrange(
            len(training_data)
        )

        row = training_data.iloc[index].copy()

        # Modify transaction amount for simulation
        if "TransactionAmt" in row.index:

            original_amount = float(
                row["TransactionAmt"]
            )

            new_amount = max(
                0.01,
                original_amount * random.uniform(0.70, 1.50)
            )

            row["TransactionAmt"] = new_amount

            if "LogTransactionAmt" in row.index:

                row["LogTransactionAmt"] = np.log1p(
                    new_amount
                )

        # Prepare API features
        api_features = prepare_api_features(row)

        # Preprocess
        processed = preprocess_transaction(row)

        # Predict
        probability = float(
            model.predict_proba(processed)[0, 1]
        )

        # Risk classification
        if probability >= threshold:

            prediction = "FRAUD ALERT"
            risk = "HIGH"

        elif probability >= 0.40:

            prediction = "REVIEW"
            risk = "MEDIUM"

        else:

            prediction = "NORMAL"
            risk = "LOW"

        st.session_state.transaction_counter += 1

        transaction_id = (
            f"SIM-{st.session_state.transaction_counter:06d}"
        )

        # Convert processed features for SHAP
        processed_array = (
            processed.toarray()[0]
            if hasattr(processed, "toarray")
            else np.asarray(processed)[0]
        )

        results.append({

            "Transaction ID": transaction_id,

            "Generated At": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),

            "Amount": round(
                float(row.get("TransactionAmt", 0)), 2
            ),

            "Fraud Probability (%)": round(
                probability * 100, 2
            ),

            "Risk Level": risk,

            "Prediction": prediction,

            "_processed_features": processed_array,

            "_api_features": api_features

        })

    return results


# ==================================================
# 7. SIDEBAR CONTROLS
# ==================================================

st.sidebar.title("⚙️ Simulation Controls")

st.sidebar.write(
    f"XGBoost Fraud Threshold: {threshold:.2f}"
)

transaction_count = st.sidebar.selectbox(
    "Transactions to generate",
    [1, 5, 10, 20],
    index=1
)

if st.sidebar.button(
    "🚀 Generate Transactions",
    type="primary",
    use_container_width=True
):

    try:

        new_transactions = generate_transactions(
            transaction_count
        )

        st.session_state.transactions = (
            new_transactions + st.session_state.transactions
        )[:500]

        st.rerun()

    except Exception as error:

        st.error("Transaction generation failed.")
        st.exception(error)


if st.sidebar.button(
    "🗑️ Clear Transaction History",
    use_container_width=True
):

    st.session_state.transactions = []

    st.session_state.transaction_counter = 0

    st.session_state.latest_api_result = None

    st.session_state.latest_api_transaction_id = None

    st.rerun()


# ==================================================
# 8. DASHBOARD KPI METRICS
# ==================================================

transactions = st.session_state.transactions

total_transactions = len(transactions)

fraud_alerts = sum(
    item["Risk Level"] == "HIGH"
    for item in transactions
)

review_count = sum(
    item["Risk Level"] == "MEDIUM"
    for item in transactions
)

normal_count = sum(
    item["Risk Level"] == "LOW"
    for item in transactions
)

average_probability = (

    np.mean([
        item["Fraud Probability (%)"]
        for item in transactions
    ])

    if transactions else 0

)

st.header("📊 Fraud Monitoring Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Transactions",
    total_transactions
)

col2.metric(
    "Fraud Alerts",
    fraud_alerts
)

col3.metric(
    "Transactions to Review",
    review_count
)

col4.metric(
    "Average Fraud Probability",
    f"{average_probability:.2f}%"
)


# ==================================================
# 9. TRANSACTION MONITORING TABLE
# ==================================================

st.divider()

st.header("📋 Transaction Monitoring")

if transactions:

    display_df = pd.DataFrame([

        {
            key: value
            for key, value in item.items()
            if not key.startswith("_")
        }

        for item in transactions

    ])

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Fraud Probability Distribution")

    st.bar_chart(
        display_df.set_index("Transaction ID")[
            "Fraud Probability (%)"
        ]
    )

else:

    st.info(
        "No transactions available. "
        "Generate transactions from the sidebar."
    )


# ==================================================
# 10. RISK SUMMARY
# ==================================================

st.divider()

st.header("📈 Risk Summary")

if transactions:

    risk_summary = pd.DataFrame({

        "Risk Level": ["HIGH", "MEDIUM", "LOW"],

        "Transactions": [
            fraud_alerts,
            review_count,
            normal_count
        ]

    })

    st.bar_chart(
        risk_summary.set_index("Risk Level")
    )

    if fraud_alerts > 0:

        st.error(
            f"⚠️ {fraud_alerts} transaction(s) crossed "
            f"the fraud threshold of {threshold:.2f}."
        )

    else:

        st.success(
            "No transactions crossed the fraud threshold."
        )


# ==================================================
# 11. INDIVIDUAL TRANSACTION SHAP EXPLANATION
# ==================================================

st.divider()

st.header("🔍 Individual Transaction Explainability")

if transactions:

    transaction_ids = [
        item["Transaction ID"]
        for item in transactions
    ]

    selected_id = st.selectbox(
        "Select a transaction",
        transaction_ids
    )

    selected_transaction = next(
        item
        for item in transactions
        if item["Transaction ID"] == selected_id
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Transaction Amount",
        f"{selected_transaction['Amount']:.2f}"
    )

    col2.metric(
        "Fraud Probability",
        f"{selected_transaction['Fraud Probability (%)']:.2f}%"
    )

    col3.metric(
        "Risk Level",
        selected_transaction["Risk Level"]
    )

    st.subheader("SHAP Waterfall Explanation")

    try:

        selected_features = np.asarray(
            selected_transaction["_processed_features"]
        ).reshape(1, -1)

        booster = model.get_booster()

        dmatrix = xgb.DMatrix(
            selected_features
        )

        native_contributions = booster.predict(
            dmatrix,
            pred_contribs=True
        )

        fraud_shap = native_contributions[0, :-1]

        base_value = native_contributions[0, -1]

        explanation = shap.Explanation(

            values=fraud_shap,

            base_values=base_value,

            data=selected_features[0],

            feature_names=feature_names

        )

        st.write(
            "This chart explains how individual features "
            "contribute to the XGBoost model output. "
            "These contributions are not proof of fraud."
        )

        shap.plots.waterfall(
            explanation,
            max_display=15,
            show=False
        )

        st.pyplot(
            plt.gcf(),
            clear_figure=True
        )

        plt.close("all")

        contribution_df = pd.DataFrame({

            "Feature": feature_names,

            "SHAP Value": fraud_shap

        })

        contribution_df["Absolute SHAP"] = (
            contribution_df["SHAP Value"].abs()
        )

        contribution_df = contribution_df.sort_values(
            "Absolute SHAP",
            ascending=False
        )

        st.subheader("Top Feature Contributions")

        st.dataframe(
            contribution_df[
                ["Feature", "SHAP Value"]
            ].head(15),
            use_container_width=True,
            hide_index=True
        )

    except Exception as error:

        st.error("SHAP explanation error.")
        st.exception(error)

else:

    st.info(
        "Generate a transaction to view its SHAP explanation."
    )


# ==================================================
# 12. FASTAPI PREDICTION INTEGRATION
# ==================================================

st.divider()

st.header("🔗 FastAPI Prediction Integration")

st.write(
    "Send a simulated transaction from this Streamlit dashboard "
    "to the FastAPI prediction endpoint."
)

if transactions:

    api_transaction_ids = [
        item["Transaction ID"]
        for item in transactions
    ]

    selected_api_id = st.selectbox(
        "Select a transaction for API prediction",
        api_transaction_ids,
        key="api_transaction_selector"
    )

    selected_api_transaction = next(
        item
        for item in transactions
        if item["Transaction ID"] == selected_api_id
    )

    st.write(
        f"Selected transaction amount: "
        f"{selected_api_transaction['Amount']:.2f}"
    )

    if st.button(
        "🚀 Send Transaction to FastAPI",
        type="primary",
        key="send_transaction_to_fastapi"
    ):

        try:

            api_url = "http://127.0.0.1:8000/predict"

            payload = {
                "features": selected_api_transaction["_api_features"]
            }

            response = requests.post(
                api_url,
                json=payload,
                timeout=20
            )

            response.raise_for_status()

            api_result = response.json()

            st.session_state.latest_api_result = api_result

            st.session_state.latest_api_transaction_id = (
                selected_api_id
            )

            st.success(
                "FastAPI prediction successful!"
            )

        except requests.exceptions.ConnectionError:

            st.error(
                "Cannot connect to FastAPI. Make sure the API server "
                "is running at http://127.0.0.1:8000."
            )

        except requests.exceptions.Timeout:

            st.error(
                "The FastAPI request timed out. Please try again."
            )

        except requests.exceptions.HTTPError as error:

            st.error(
                f"FastAPI returned an HTTP error: {error}"
            )

            try:
                st.code(response.text)
            except Exception:
                pass

        except requests.exceptions.RequestException as error:

            st.error(
                f"API request failed: {error}"
            )

        except Exception as error:

            st.error(
                f"Unexpected integration error: {error}"
            )

    if st.session_state.latest_api_result is not None:

        api_result = st.session_state.latest_api_result

        st.subheader("📊 FastAPI Prediction Result")

        result_col1, result_col2, result_col3 = st.columns(3)

        result_col1.metric(
            "Fraud Probability",
            f"{api_result.get('fraud_probability_percentage', 0):.2f}%"
        )

        result_col2.metric(
            "Risk Level",
            api_result.get("risk_level", "N/A")
        )

        result_col3.metric(
            "Prediction",
            api_result.get("prediction", "N/A")
        )

        st.write(
            "**API Transaction ID:**",
            api_result.get("transaction_id", "N/A")
        )

        st.write(
            "**Model:**",
            api_result.get("model", "N/A")
        )

        st.write(
            "**Demo Mode:**",
            api_result.get("demo_mode", "N/A")
        )

        st.json(api_result)

else:

    st.info(
        "Generate transactions from the sidebar first, "
        "then select one to send to FastAPI."
    )


# ==================================================
# 13. FRAUD ALERT CENTER
# ==================================================

st.divider()

st.header("🚨 Fraud Alert Center")

if transactions:

    high_risk_transactions = [

        item for item in transactions
        if item["Risk Level"] == "HIGH"

    ]

    if high_risk_transactions:

        st.error(
            f"{len(high_risk_transactions)} HIGH-RISK "
            "transaction(s) detected!"
        )

        alert_df = pd.DataFrame([

            {
                "Transaction ID": item["Transaction ID"],
                "Amount": item["Amount"],
                "Fraud Probability (%)": item["Fraud Probability (%)"],
                "Generated At": item["Generated At"]
            }

            for item in high_risk_transactions

        ])

        st.dataframe(
            alert_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.success(
            "No HIGH-RISK transactions detected."
        )

else:

    st.info(
        "Generate transactions to activate fraud alerts."
    )


# ==================================================
# 14. TRANSACTION LOG EXPORT
# ==================================================

st.divider()

st.header("📁 Transaction Logs")

if transactions:

    export_df = pd.DataFrame([

        {
            key: value
            for key, value in item.items()
            if not key.startswith("_")
        }

        for item in transactions

    ])

    csv_data = export_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download Transaction Logs (CSV)",
        data=csv_data,
        file_name="fraud_transaction_logs.csv",
        mime="text/csv"
    )

    st.write(
        f"Total records available for export: {len(export_df)}"
    )

else:

    st.info(
        "No transaction records available for export."
    )


# ==================================================
# 15. TRANSACTION AMOUNT ANALYSIS
# ==================================================

st.divider()

st.header("💰 Transaction Amount Analysis")

if transactions:

    amount_chart_df = pd.DataFrame({

        "Transaction ID": [
            item["Transaction ID"]
            for item in transactions
        ],

        "Amount": [
            item["Amount"]
            for item in transactions
        ]

    })

    st.line_chart(
        amount_chart_df.set_index("Transaction ID")
    )

else:

    st.info(
        "Generate transactions to view amount analytics."
    )


# ==================================================
# 16. MODEL INFORMATION
# ==================================================

st.divider()

st.header("⚙️ Model Information")

col1, col2, col3 = st.columns(3)

col1.write("**Algorithm:** XGBoost")

col2.write(
    f"**Decision Threshold:** {threshold:.2f}"
)

col3.write(
    "**Dataset:** IEEE-CIS"
)

st.caption(
    "Portfolio demonstration using simulated historical transactions. "
    "Predictions are model outputs, not verified fraud findings. "
    "SHAP values explain model contributions, not actual fraud causes. "
    "This application is not connected to a banking transaction feed."
)

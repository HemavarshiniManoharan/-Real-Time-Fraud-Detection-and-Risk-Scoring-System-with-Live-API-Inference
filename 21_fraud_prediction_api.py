
import uuid
import random
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Any

# ==================================================
# 1. FASTAPI CONFIGURATION
# ==================================================

app = FastAPI(
    title="Fraud Detection Prediction API",
    description="XGBoost-based Fraud & Risk Scoring API",
    version="1.0"
)

# ==================================================
# 2. LOAD MODEL AND RESOURCES
# ==================================================

try:
    model = joblib.load("27_time_xgboost.pkl")

    preprocessor = joblib.load(
        "24_time_preprocessor.pkl"
    )

    threshold = float(
        joblib.load("27_time_xgb_threshold.pkl")
    )

    training_data = pd.read_csv(
        "23_train_time.csv"
    )

    expected_columns = list(
        preprocessor.feature_names_in_
    )

    training_data = training_data.drop(
        columns=["TransactionID", "isFraud"],
        errors="ignore"
    )

    training_data = training_data.reindex(
        columns=expected_columns
    )

    categorical_columns = []

    for name, transformer, columns in preprocessor.transformers_:
        if name == "cat":
            categorical_columns = list(columns)

    print("XGBoost model loaded successfully!")
    print("Preprocessor loaded successfully!")
    print("Threshold:", threshold)
    print("Expected features:", len(expected_columns))

except Exception as error:
    raise RuntimeError(
        f"Failed to load model resources: {error}"
    )


# ==================================================
# 3. REQUEST SCHEMA
# ==================================================

class PredictionRequest(BaseModel):
    features: Dict[str, Any]


# ==================================================
# 4. PREPROCESS INPUT
# ==================================================

def preprocess_input(features):

    input_df = pd.DataFrame([features])

    input_df = input_df.reindex(
        columns=expected_columns
    )

    for column in categorical_columns:

        if column in input_df.columns:

            input_df[column] = input_df[column].map(
                lambda value: np.nan
                if pd.isna(value)
                else str(value)
            )

    processed = preprocessor.transform(input_df)

    return processed


# ==================================================
# 5. GENERATE PREDICTION
# ==================================================

def generate_prediction(features, demo_mode=False):

    try:

        processed = preprocess_input(features)

        probability = float(
            model.predict_proba(processed)[0, 1]
        )

        if probability >= threshold:

            risk_level = "HIGH"
            prediction = "FRAUD ALERT"

        elif probability >= 0.40:

            risk_level = "MEDIUM"
            prediction = "REVIEW"

        else:

            risk_level = "LOW"
            prediction = "NORMAL"

        transaction_amount = features.get(
            "TransactionAmt", 0
        )

        return {
            "transaction_id": "API-" + uuid.uuid4().hex[:16].upper(),

            "timestamp": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),

            "transaction_amount": round(
                float(transaction_amount), 2
            ),

            "fraud_probability": round(
                probability, 6
            ),

            "fraud_probability_percentage": round(
                probability * 100, 2
            ),

            "risk_level": risk_level,

            "prediction": prediction,

            "decision_threshold": threshold,

            "model": "XGBoost",

            "demo_mode": demo_mode
        }

    except Exception as error:

        raise HTTPException(
            status_code=400,
            detail=f"Prediction failed: {str(error)}"
        )


# ==================================================
# 6. ROOT ENDPOINT
# ==================================================

@app.get("/")
def home():

    return {
        "message": "Fraud Detection API is running!",
        "model": "XGBoost",
        "status": "Active",
        "threshold": threshold
    }


# ==================================================
# 7. HEALTH CHECK
# ==================================================

@app.get("/health")
def health_check():

    return {
        "status": "Healthy",
        "model_loaded": True,
        "model": "XGBoost",
        "threshold": threshold
    }


# ==================================================
# 8. SAMPLE INPUT
# ==================================================

@app.get("/sample-input")
def sample_input():

    row = training_data.iloc[
        random.randrange(len(training_data))
    ]

    sample = {}

    for column in expected_columns:

        value = row[column]

        if pd.isna(value):
            sample[column] = None

        elif isinstance(value, np.generic):
            sample[column] = value.item()

        else:
            sample[column] = value

    return {
        "message": "Sample transaction features",
        "features": sample
    }


# ==================================================
# 9. PREDICTION ENDPOINT
# ==================================================

@app.post("/predict")
def predict_transaction(request: PredictionRequest):

    features = request.features

    missing_columns = [
        column
        for column in expected_columns
        if column not in features
    ]

    if missing_columns:

        raise HTTPException(
            status_code=400,
            detail={
                "message": "Missing required features",
                "missing_features": missing_columns
            }
        )

    return generate_prediction(
        features,
        demo_mode=False
    )


# ==================================================
# 10. DEMO PREDICTION ENDPOINT
# ==================================================

@app.post("/demo-predict")
def demo_prediction():

    row = training_data.iloc[
        random.randrange(len(training_data))
    ].copy()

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

    features = {}

    for column in expected_columns:

        value = row[column]

        if pd.isna(value):
            features[column] = None

        elif isinstance(value, np.generic):
            features[column] = value.item()

        else:
            features[column] = value

    return generate_prediction(
        features,
        demo_mode=True
    )


# ==================================================
# 11. MODEL INFORMATION
# ==================================================

@app.get("/model-info")
def model_information():

    return {
        "model": "XGBoost",
        "dataset": "IEEE-CIS",
        "threshold": threshold,
        "number_of_features": len(expected_columns),
        "validation_method": "Chronological split",
        "preprocessing": "Training-only fitted preprocessor",
        "demo_mode": True
    }


import joblib
import pandas as pd
import xgboost as xgb
import shap
import traceback

print("XGBoost version:", xgb.__version__)
print("SHAP version:", shap.__version__)

print("\n1. Checking XGBoost model...")

try:
    model = joblib.load("27_time_xgboost.pkl")
    print("SUCCESS: XGBoost model loaded")
    print("Model type:", type(model))
except Exception:
    print("FAILED: XGBoost model")
    traceback.print_exc()

print("\n2. Checking preprocessor...")

try:
    preprocessor = joblib.load("24_time_preprocessor.pkl")
    print("SUCCESS: Preprocessor loaded")
except Exception:
    print("FAILED: Preprocessor")
    traceback.print_exc()

print("\n3. Checking threshold...")

try:
    threshold = joblib.load("27_time_xgb_threshold.pkl")
    print("SUCCESS: Threshold loaded:", threshold)
except Exception:
    print("FAILED: Threshold")
    traceback.print_exc()

print("\n4. Checking simulation dataset...")

try:
    data = pd.read_csv("23_train_time.csv")
    print("SUCCESS: Dataset loaded")
    print("Shape:", data.shape)
except Exception:
    print("FAILED: Dataset")
    traceback.print_exc()

print("\nDIAGNOSTIC COMPLETED")

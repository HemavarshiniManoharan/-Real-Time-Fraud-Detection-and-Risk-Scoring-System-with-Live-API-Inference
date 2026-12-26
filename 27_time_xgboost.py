
import numpy as np
import pandas as pd
import joblib

from scipy.sparse import load_npz
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    confusion_matrix
)

print("Loading time-based datasets...")

X_train = load_npz("24_X_train_time.npz")
X_val = load_npz("24_X_validation_time.npz")

y_train = pd.read_csv("24_y_train_time.csv").values.ravel()
y_val = pd.read_csv("24_y_validation_time.csv").values.ravel()

scale_weight = (y_train == 0).sum() / (y_train == 1).sum()

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Scale positive weight:", round(scale_weight, 2))

print("\nTraining XGBoost...")

model = XGBClassifier(
    n_estimators=250,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    scale_pos_weight=scale_weight,
    objective="binary:logistic",
    eval_metric="aucpr",
    tree_method="hist",
    n_jobs=2,
    random_state=42
)

model.fit(X_train, y_train)

print("\nGenerating validation probabilities...")
probabilities = model.predict_proba(X_val)[:, 1]

thresholds = np.arange(0.10, 0.91, 0.05)
best_threshold = 0.50
best_f1 = 0

for threshold in thresholds:
    predictions = (probabilities >= threshold).astype(int)
    score = f1_score(y_val, predictions, zero_division=0)

    if score > best_f1:
        best_f1 = score
        best_threshold = threshold

predictions = (probabilities >= best_threshold).astype(int)

print("\nTIME-BASED XGBOOST VALIDATION RESULTS")
print("--------------------------------------")
print("Accuracy :", round(accuracy_score(y_val, predictions), 4))
print("Precision:", round(precision_score(y_val, predictions, zero_division=0), 4))
print("Recall   :", round(recall_score(y_val, predictions, zero_division=0), 4))
print("F1 Score :", round(f1_score(y_val, predictions, zero_division=0), 4))
print("ROC-AUC  :", round(roc_auc_score(y_val, probabilities), 4))
print("PR-AUC   :", round(average_precision_score(y_val, probabilities), 4))
print("Threshold:", round(best_threshold, 2))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, predictions))

joblib.dump(model, "27_time_xgboost.pkl")
joblib.dump(best_threshold, "27_time_xgb_threshold.pkl")

print("\nXGBoost model saved successfully!")


import numpy as np
import pandas as pd
import joblib

from scipy.sparse import load_npz
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

print("Loading final test dataset...")

X_test = load_npz("24_X_test_time.npz")
y_test = pd.read_csv("24_y_test_time.csv").values.ravel()

print("Test shape:", X_test.shape)

print("\nLoading selected XGBoost model...")
model = joblib.load("27_time_xgboost.pkl")
threshold = joblib.load("27_time_xgb_threshold.pkl")

print("Selected threshold:", threshold)

print("\nGenerating test predictions...")
probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= threshold).astype(int)

# Final test metrics
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)
roc_auc = roc_auc_score(y_test, probabilities)
pr_auc = average_precision_score(y_test, probabilities)

cm = confusion_matrix(y_test, predictions)
tn, fp, fn, tp = cm.ravel()

fpr = fp / (fp + tn) if (fp + tn) else 0

print("\nFINAL CHRONOLOGICAL TEST RESULTS")
print("--------------------------------")
print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1 Score :", round(f1, 4))
print("ROC-AUC  :", round(roc_auc, 4))
print("PR-AUC   :", round(pr_auc, 4))
print("FPR      :", round(fpr, 4))
print("Threshold:", threshold)

print("\nCONFUSION MATRIX")
print(cm)

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    predictions,
    target_names=["Legitimate", "Fraud"],
    zero_division=0
))

# Save final evaluation results
results = pd.DataFrame([{
    "Model": "XGBoost",
    "Threshold": threshold,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1": f1,
    "ROC_AUC": roc_auc,
    "PR_AUC": pr_auc,
    "FPR": fpr,
    "True_Negatives": tn,
    "False_Positives": fp,
    "False_Negatives": fn,
    "True_Positives": tp
}])

results.to_csv("28_final_test_results.csv", index=False)

print("\nSaved: 28_final_test_results.csv")
print("FINAL TEST EVALUATION COMPLETED!")

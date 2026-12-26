
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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

print("Loading test dataset...")

X_test = load_npz("X_test_processed.npz")
y_test = pd.read_csv("y_test.csv").values.ravel()

print("Test data shape:", X_test.shape)

print("\nLoading Random Forest model...")
rf_model = joblib.load("random_forest_validation_model.pkl")

best_threshold = joblib.load("rf_best_threshold.pkl")

print("Selected validation threshold:", best_threshold)

print("\nGenerating test predictions...")

y_probability = rf_model.predict_proba(X_test)[:, 1]

y_pred = (
    y_probability >= best_threshold
).astype(int)

# Evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

roc_auc = roc_auc_score(y_test, y_probability)
pr_auc = average_precision_score(y_test, y_probability)

cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

false_positive_rate = fp / (fp + tn)

print("\nRANDOM FOREST FINAL TEST RESULTS")
print("--------------------------------")
print(f"Threshold            : {best_threshold:.2f}")
print(f"Accuracy              : {accuracy:.4f}")
print(f"Precision             : {precision:.4f}")
print(f"Recall                : {recall:.4f}")
print(f"F1 Score              : {f1:.4f}")
print(f"ROC-AUC               : {roc_auc:.4f}")
print(f"PR-AUC                : {pr_auc:.4f}")
print(f"False Positive Rate   : {false_positive_rate:.4f}")

print("\nCONFUSION MATRIX")
print("----------------")
print(cm)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Legitimate", "Fraud"],
    zero_division=0
))

# Save final metrics
metrics = pd.DataFrame([{
    "Model": "Random Forest",
    "Threshold": best_threshold,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1": f1,
    "ROC_AUC": roc_auc,
    "PR_AUC": pr_auc,
    "False_Positive_Rate": false_positive_rate,
    "True_Negatives": tn,
    "False_Positives": fp,
    "False_Negatives": fn,
    "True_Positives": tp
}])

metrics.to_csv(
    "14_random_forest_final_metrics.csv",
    index=False
)

# Save confusion matrix graph
plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")
plt.title("Random Forest - Final Test Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.xticks([0, 1], ["Legitimate", "Fraud"])
plt.yticks([0, 1], ["Legitimate", "Fraud"])

for i in range(2):
    for j in range(2):
        plt.text(
            j, i, str(cm[i, j]),
            ha="center",
            va="center",
            fontsize=12
        )

plt.tight_layout()
plt.savefig(
    "14_random_forest_final_confusion_matrix.png",
    dpi=300
)
plt.close()

# Save individual predictions
predictions = pd.DataFrame({
    "Actual": y_test,
    "Fraud_Probability": y_probability,
    "Predicted": y_pred
})

predictions.to_csv(
    "14_random_forest_test_predictions.csv",
    index=False
)

print("\nSTEP 14 COMPLETED SUCCESSFULLY!")
print("Saved:")
print("- 14_random_forest_final_metrics.csv")
print("- 14_random_forest_final_confusion_matrix.png")
print("- 14_random_forest_test_predictions.csv")

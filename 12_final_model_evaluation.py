
import os
import joblib
import pandas as pd
import numpy as np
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
    classification_report,
    ConfusionMatrixDisplay
)

# --------------------------------------------------
# 1. PROJECT PATH
# --------------------------------------------------

BASE_DIR = r"F:\Fraud Detection"

print("Loading test dataset...")

X_test = load_npz(
    os.path.join(BASE_DIR, "X_test_processed.npz")
)

y_test = pd.read_csv(
    os.path.join(BASE_DIR, "y_test.csv")
).values.ravel()

# --------------------------------------------------
# 2. LOAD VALIDATION MODEL AND THRESHOLD
# --------------------------------------------------

print("\nLoading trained model and selected threshold...")

model = joblib.load(
    os.path.join(BASE_DIR, "logistic_validation_model.pkl")
)

best_threshold = joblib.load(
    os.path.join(BASE_DIR, "best_fraud_threshold.pkl")
)

print("Selected threshold:", best_threshold)

# --------------------------------------------------
# 3. GENERATE TEST PROBABILITIES
# --------------------------------------------------

print("\nGenerating test predictions...")

y_prob = model.predict_proba(X_test)[:, 1]

# Default threshold predictions
y_pred_default = (y_prob >= 0.50).astype(int)

# Selected threshold predictions
y_pred_selected = (
    y_prob >= best_threshold
).astype(int)

# --------------------------------------------------
# 4. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_model(y_true, y_pred, y_probability, label):

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    roc_auc = roc_auc_score(
        y_true, y_probability
    )

    pr_auc = average_precision_score(
        y_true, y_probability
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    fpr = fp / (fp + tn) if (fp + tn) else 0

    print("\n======================================")
    print(label)
    print("======================================")

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print(f"ROC-AUC   : {roc_auc:.4f}")
    print(f"PR-AUC    : {pr_auc:.4f}")
    print(f"False Positive Rate: {fpr:.4f}")

    print("\nConfusion Matrix:")
    print([[tn, fp], [fn, tp]])

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=["Legitimate", "Fraud"],
            zero_division=0
        )
    )

    return {
        "Threshold": label,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
        "False_Positive_Rate": fpr,
        "True_Negatives": tn,
        "False_Positives": fp,
        "False_Negatives": fn,
        "True_Positives": tp
    }

# --------------------------------------------------
# 5. EVALUATE DEFAULT THRESHOLD
# --------------------------------------------------

default_results = evaluate_model(
    y_test,
    y_pred_default,
    y_prob,
    "DEFAULT THRESHOLD - 0.50"
)

# --------------------------------------------------
# 6. EVALUATE SELECTED THRESHOLD
# --------------------------------------------------

selected_results = evaluate_model(
    y_test,
    y_pred_selected,
    y_prob,
    f"SELECTED THRESHOLD - {best_threshold:.2f}"
)

# --------------------------------------------------
# 7. SAVE COMPARISON RESULTS
# --------------------------------------------------

comparison = pd.DataFrame([
    default_results,
    selected_results
])

comparison.to_csv(
    os.path.join(BASE_DIR, "12_test_threshold_comparison.csv"),
    index=False
)

# --------------------------------------------------
# 8. SAVE CONFUSION MATRIX PLOT
# --------------------------------------------------

cm = confusion_matrix(
    y_test,
    y_pred_selected
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Legitimate", "Fraud"]
)

disp.plot(cmap="Blues", values_format="d")

plt.title(
    f"Fraud Detection - Test Set (Threshold {best_threshold:.2f})"
)

plt.tight_layout()

plt.savefig(
    os.path.join(BASE_DIR, "12_final_confusion_matrix.png"),
    dpi=300
)

plt.show()

# --------------------------------------------------
# 9. SAVE TEST PREDICTIONS
# --------------------------------------------------

predictions = pd.DataFrame({
    "Actual": y_test,
    "Fraud_Probability": y_prob,
    "Default_Prediction": y_pred_default,
    "Selected_Threshold_Prediction": y_pred_selected
})

predictions.to_csv(
    os.path.join(BASE_DIR, "12_test_predictions.csv"),
    index=False
)

# --------------------------------------------------
# 10. FINAL SUMMARY
# --------------------------------------------------

print("\n======================================")
print("STEP 12 COMPLETED")
print("======================================")

print("Test transactions:", len(y_test))
print("Selected threshold:", best_threshold)

print("\nGenerated files:")
print("1. 12_test_threshold_comparison.csv")
print("2. 12_final_confusion_matrix.png")
print("3. 12_test_predictions.csv")

print("\nFinal test evaluation completed!")

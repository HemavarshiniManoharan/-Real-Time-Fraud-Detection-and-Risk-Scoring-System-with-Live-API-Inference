
import os
import joblib
import pandas as pd
import numpy as np

from scipy.sparse import load_npz

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. PROJECT PATH
# --------------------------------------------------

BASE_DIR = r"F:\Fraud Detection"

print("Loading processed datasets...")

X_train = load_npz(
    os.path.join(BASE_DIR, "X_train_processed.npz")
)

X_test = load_npz(
    os.path.join(BASE_DIR, "X_test_processed.npz")
)

y_train = pd.read_csv(
    os.path.join(BASE_DIR, "y_train.csv")
).values.ravel()

y_test = pd.read_csv(
    os.path.join(BASE_DIR, "y_test.csv")
).values.ravel()

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# --------------------------------------------------
# 2. INITIALIZE MODEL
# --------------------------------------------------

print("\nInitializing Logistic Regression...")

model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    solver="liblinear",
    random_state=42
)

# --------------------------------------------------
# 3. TRAIN MODEL
# --------------------------------------------------

print("\nTraining Logistic Regression model...")

model.fit(X_train, y_train)

print("Model training completed!")

# --------------------------------------------------
# 4. PREDICTIONS
# --------------------------------------------------

print("\nGenerating predictions...")

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:, 1]

# --------------------------------------------------
# 5. EVALUATION METRICS
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

roc_auc = roc_auc_score(y_test, y_prob)

pr_auc = average_precision_score(y_test, y_prob)

print("\n======================================")
print("LOGISTIC REGRESSION MODEL RESULTS")
print("======================================")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")
print(f"PR-AUC    : {pr_auc:.4f}")

# --------------------------------------------------
# 6. CLASSIFICATION REPORT
# --------------------------------------------------

print("\nCLASSIFICATION REPORT")
print("---------------------")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Legitimate", "Fraud"],
        zero_division=0
    )
)

# --------------------------------------------------
# 7. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(y_test, y_pred)

print("\nCONFUSION MATRIX")
print("----------------")

print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Legitimate", "Fraud"]
)

disp.plot(cmap="Blues", values_format="d")

plt.title("Logistic Regression - Fraud Detection")
plt.tight_layout()

plt.savefig(
    os.path.join(BASE_DIR, "10_logistic_confusion_matrix.png"),
    dpi=300
)

plt.show()

# --------------------------------------------------
# 8. SAVE MODEL
# --------------------------------------------------

model_path = os.path.join(
    BASE_DIR,
    "logistic_fraud_model.pkl"
)

joblib.dump(model, model_path)

print("\nModel saved successfully!")
print("File:", model_path)

# --------------------------------------------------
# 9. FINAL SUMMARY
# --------------------------------------------------

print("\n======================================")
print("STEP 10 COMPLETED")
print("======================================")

print("Algorithm: Logistic Regression")
print("Class balancing: Balanced class weights")
print("Training rows:", X_train.shape[0])
print("Testing rows:", X_test.shape[0])
print("Features:", X_train.shape[1])

print("\nSaved files:")
print("1. logistic_fraud_model.pkl")
print("2. 10_logistic_confusion_matrix.png")

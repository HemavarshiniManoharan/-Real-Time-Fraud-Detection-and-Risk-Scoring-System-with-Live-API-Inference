
import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.sparse import load_npz

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    average_precision_score
)

# --------------------------------------------------
# 1. PROJECT PATH
# --------------------------------------------------

BASE_DIR = r"F:\Fraud Detection"

print("Loading processed training data...")

X_train = load_npz(
    os.path.join(BASE_DIR, "X_train_processed.npz")
)

y_train = pd.read_csv(
    os.path.join(BASE_DIR, "y_train.csv")
).values.ravel()

# --------------------------------------------------
# 2. CREATE VALIDATION DATA
# --------------------------------------------------

print("\nSplitting training data into train and validation...")

X_subtrain, X_validation, y_subtrain, y_validation = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

print("Sub-training shape:", X_subtrain.shape)
print("Validation shape:", X_validation.shape)

# --------------------------------------------------
# 3. TRAIN A FRESH LOGISTIC REGRESSION MODEL
# --------------------------------------------------

from sklearn.linear_model import LogisticRegression

print("\nTraining Logistic Regression model...")

model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    solver="liblinear",
    random_state=42
)

model.fit(X_subtrain, y_subtrain)

print("Model training completed!")

# --------------------------------------------------
# 4. GET VALIDATION PROBABILITIES
# --------------------------------------------------

print("\nGenerating validation probabilities...")

y_prob = model.predict_proba(X_validation)[:, 1]

print(
    "Validation PR-AUC:",
    round(average_precision_score(y_validation, y_prob), 4)
)

# --------------------------------------------------
# 5. TEST DIFFERENT THRESHOLDS
# --------------------------------------------------

thresholds = [
    0.10, 0.15, 0.20, 0.25, 0.30,
    0.35, 0.40, 0.45, 0.50, 0.55,
    0.60, 0.65, 0.70, 0.75, 0.80
]

results = []

print("\nTHRESHOLD COMPARISON")
print("-" * 75)

for threshold in thresholds:

    y_pred = (y_prob >= threshold).astype(int)

    precision = precision_score(
        y_validation, y_pred, zero_division=0
    )

    recall = recall_score(
        y_validation, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_validation, y_pred, zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_validation, y_pred, labels=[0, 1]
    ).ravel()

    fpr = fp / (fp + tn) if (fp + tn) else 0

    results.append({
        "Threshold": threshold,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "False_Positive_Rate": fpr,
        "True_Positives": tp,
        "False_Positives": fp,
        "False_Negatives": fn
    })

    print(
        f"Threshold: {threshold:.2f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1: {f1:.4f} | "
        f"FPR: {fpr:.4f}"
    )

# --------------------------------------------------
# 6. SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    os.path.join(BASE_DIR, "threshold_comparison.csv"),
    index=False
)

# --------------------------------------------------
# 7. SELECT BEST F1 THRESHOLD
# --------------------------------------------------

best_index = results_df["F1_Score"].idxmax()

best_row = results_df.loc[best_index]

best_threshold = float(best_row["Threshold"])

print("\n======================================")
print("BEST F1 THRESHOLD")
print("======================================")

print("Threshold:", best_threshold)
print("Precision:", round(best_row["Precision"], 4))
print("Recall:", round(best_row["Recall"], 4))
print("F1 Score:", round(best_row["F1_Score"], 4))
print("False Positive Rate:",
      round(best_row["False_Positive_Rate"], 4))

# --------------------------------------------------
# 8. SAVE VALIDATION MODEL AND THRESHOLD
# --------------------------------------------------

joblib.dump(
    model,
    os.path.join(BASE_DIR, "logistic_validation_model.pkl")
)

joblib.dump(
    best_threshold,
    os.path.join(BASE_DIR, "best_fraud_threshold.pkl")
)

# --------------------------------------------------
# 9. PLOT PRECISION AND RECALL
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.plot(
    results_df["Threshold"],
    results_df["Precision"],
    marker="o",
    label="Precision"
)

plt.plot(
    results_df["Threshold"],
    results_df["Recall"],
    marker="o",
    label="Recall"
)

plt.plot(
    results_df["Threshold"],
    results_df["F1_Score"],
    marker="o",
    label="F1 Score"
)

plt.axvline(
    best_threshold,
    linestyle="--",
    label=f"Best F1 Threshold = {best_threshold:.2f}"
)

plt.xlabel("Classification Threshold")
plt.ylabel("Score")
plt.title("Fraud Detection - Threshold Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(BASE_DIR, "11_threshold_comparison.png"),
    dpi=300
)

plt.show()

# --------------------------------------------------
# 10. FINAL SUMMARY
# --------------------------------------------------

print("\n======================================")
print("STEP 11 COMPLETED")
print("======================================")

print("Saved files:")
print("1. threshold_comparison.csv")
print("2. logistic_validation_model.pkl")
print("3. best_fraud_threshold.pkl")
print("4. 11_threshold_comparison.png")

print("\nNext: Final test evaluation using selected threshold.")

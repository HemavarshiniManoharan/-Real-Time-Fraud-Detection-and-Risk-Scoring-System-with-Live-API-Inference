
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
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

print("Loading preprocessed training data...")

X_train = load_npz("X_train_processed.npz")
y_train = pd.read_csv("y_train.csv").values.ravel()

print("Training data shape:", X_train.shape)

# Split training data into sub-training and validation sets
X_subtrain, X_val, y_subtrain, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

print("\nSub-training shape:", X_subtrain.shape)
print("Validation shape:", X_val.shape)

print("\nTraining Random Forest Classifier...")

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=14,
    min_samples_split=10,
    min_samples_leaf=5,
    max_features="sqrt",
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=2
)

rf_model.fit(X_subtrain, y_subtrain)

print("\nRandom Forest training completed!")

# Get validation probabilities
y_val_probability = rf_model.predict_proba(X_val)[:, 1]

# Evaluate at default threshold
threshold = 0.50
y_val_pred = (y_val_probability >= threshold).astype(int)

accuracy = accuracy_score(y_val, y_val_pred)
precision = precision_score(y_val, y_val_pred, zero_division=0)
recall = recall_score(y_val, y_val_pred, zero_division=0)
f1 = f1_score(y_val, y_val_pred, zero_division=0)
roc_auc = roc_auc_score(y_val, y_val_probability)
pr_auc = average_precision_score(y_val, y_val_probability)

print("\nRANDOM FOREST VALIDATION RESULTS")
print("--------------------------------")
print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")
print(f"PR-AUC    : {pr_auc:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_val,
    y_val_pred,
    target_names=["Legitimate", "Fraud"],
    zero_division=0
))

# Threshold comparison using validation data only
print("\nEvaluating different thresholds...")

thresholds = np.arange(0.10, 0.91, 0.05)
results = []

for current_threshold in thresholds:
    predictions = (
        y_val_probability >= current_threshold
    ).astype(int)

    cm = confusion_matrix(y_val, predictions)
    tn, fp, fn, tp = cm.ravel()

    results.append({
        "Threshold": round(current_threshold, 2),
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_val, predictions, zero_division=0
        ),
        "False_Positive_Rate": fp / (fp + tn)
    })

threshold_df = pd.DataFrame(results)

threshold_df.to_csv(
    "13_random_forest_threshold_comparison.csv",
    index=False
)

best_row = threshold_df.loc[threshold_df["F1"].idxmax()]
best_threshold = float(best_row["Threshold"])

print("\nBEST VALIDATION THRESHOLD")
print("-------------------------")
print(threshold_df.sort_values("F1", ascending=False).head(5).to_string(index=False))

print(f"\nSelected threshold: {best_threshold:.2f}")

# Save model and selected threshold
joblib.dump(
    rf_model,
    "random_forest_validation_model.pkl"
)

joblib.dump(
    best_threshold,
    "rf_best_threshold.pkl"
)

# Save validation metrics
metrics_df = pd.DataFrame([{
    "Model": "Random Forest",
    "Threshold": threshold,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1": f1,
    "ROC_AUC": roc_auc,
    "PR_AUC": pr_auc
}])

metrics_df.to_csv(
    "13_random_forest_validation_metrics.csv",
    index=False
)

# Confusion matrix at default threshold
cm = confusion_matrix(y_val, y_val_pred)

plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")
plt.title("Random Forest - Validation Confusion Matrix")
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
    "13_random_forest_confusion_matrix.png",
    dpi=300
)
plt.close()

print("\nSTEP 13 COMPLETED SUCCESSFULLY!")
print("Saved:")
print("- random_forest_validation_model.pkl")
print("- rf_best_threshold.pkl")
print("- 13_random_forest_validation_metrics.csv")
print("- 13_random_forest_threshold_comparison.csv")
print("- 13_random_forest_confusion_matrix.png")

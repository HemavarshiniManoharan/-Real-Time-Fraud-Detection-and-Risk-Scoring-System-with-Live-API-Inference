
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz
from sklearn.model_selection import train_test_split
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

from xgboost import XGBClassifier

print("Loading preprocessed training data...")

X_train = load_npz("X_train_processed.npz")
y_train = pd.read_csv("y_train.csv").values.ravel()

print("Training data shape:", X_train.shape)

# Split into sub-training and validation
X_subtrain, X_val, y_subtrain, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

print("\nSub-training shape:", X_subtrain.shape)
print("Validation shape:", X_val.shape)

# Calculate class imbalance ratio
negative_count = np.sum(y_subtrain == 0)
positive_count = np.sum(y_subtrain == 1)

scale_pos_weight = negative_count / positive_count

print("\nLegitimate transactions:", negative_count)
print("Fraudulent transactions:", positive_count)
print("Scale Pos Weight:", round(scale_pos_weight, 2))

print("\nTraining XGBoost Classifier...")

xgb_model = XGBClassifier(
    n_estimators=250,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    scale_pos_weight=scale_pos_weight,
    objective="binary:logistic",
    eval_metric="aucpr",
    tree_method="hist",
    random_state=42,
    n_jobs=2
)

xgb_model.fit(X_subtrain, y_subtrain)

print("\nXGBoost training completed!")

# Validation probabilities
y_val_probability = xgb_model.predict_proba(X_val)[:, 1]

# Default threshold evaluation
threshold = 0.50
y_val_pred = (y_val_probability >= threshold).astype(int)

accuracy = accuracy_score(y_val, y_val_pred)
precision = precision_score(y_val, y_val_pred, zero_division=0)
recall = recall_score(y_val, y_val_pred, zero_division=0)
f1 = f1_score(y_val, y_val_pred, zero_division=0)
roc_auc = roc_auc_score(y_val, y_val_probability)
pr_auc = average_precision_score(y_val, y_val_probability)

print("\nXGBOOST VALIDATION RESULTS")
print("--------------------------")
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

# Threshold tuning on validation data only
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
    "15_xgboost_threshold_comparison.csv",
    index=False
)

best_row = threshold_df.loc[threshold_df["F1"].idxmax()]
best_threshold = float(best_row["Threshold"])

print("\nBEST VALIDATION THRESHOLD")
print("-------------------------")
print(
    threshold_df.sort_values(
        "F1", ascending=False
    ).head(5).to_string(index=False)
)

print(f"\nSelected threshold: {best_threshold:.2f}")

# Save model and threshold
joblib.dump(
    xgb_model,
    "xgboost_validation_model.pkl"
)

joblib.dump(
    best_threshold,
    "xgb_best_threshold.pkl"
)

# Save validation metrics
metrics_df = pd.DataFrame([{
    "Model": "XGBoost",
    "Threshold": threshold,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1": f1,
    "ROC_AUC": roc_auc,
    "PR_AUC": pr_auc
}])

metrics_df.to_csv(
    "15_xgboost_validation_metrics.csv",
    index=False
)

# Confusion matrix graph at threshold 0.50
cm = confusion_matrix(y_val, y_val_pred)

plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")
plt.title("XGBoost - Validation Confusion Matrix")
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
    "15_xgboost_confusion_matrix.png",
    dpi=300
)
plt.close()

print("\nSTEP 15 COMPLETED SUCCESSFULLY!")
print("Saved:")
print("- xgboost_validation_model.pkl")
print("- xgb_best_threshold.pkl")
print("- 15_xgboost_validation_metrics.csv")
print("- 15_xgboost_threshold_comparison.csv")
print("- 15_xgboost_confusion_matrix.png")

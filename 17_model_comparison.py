
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

print("Preparing model comparison...")

# Final test results at validation-selected thresholds
data = {
    "Model": [
        "Logistic Regression",
        "Random Forest",
        "XGBoost"
    ],
    "Threshold": [0.80, 0.65, 0.75],
    "Accuracy": [0.9386, 0.9514, 0.9447],
    "Precision": [0.2302, 0.3250, 0.2899],
    "Recall": [0.3224, 0.3623, 0.4007],
    "F1": [0.2686, 0.3426, 0.3364],
    "ROC_AUC": [0.7694, 0.8363, 0.8284],
    "PR_AUC": [0.1944, 0.2971, 0.2941],
    "False_Positive_Rate": [0.0391, 0.0273, 0.0356]
}

df = pd.DataFrame(data)

# Save comparison results
df.to_csv(
    "17_model_comparison_results.csv",
    index=False
)

print("\nFINAL MODEL COMPARISON")
print("----------------------")
print(df.to_string(index=False))

# Best model by F1 score
best_f1_model = df.loc[df["F1"].idxmax(), "Model"]

# Best model by PR-AUC
best_pr_model = df.loc[df["PR_AUC"].idxmax(), "Model"]

print("\nMODEL PERFORMANCE SUMMARY")
print("-------------------------")
print("Best F1 Score Model:", best_f1_model)
print("Best PR-AUC Model:", best_pr_model)

# Chart 1: Precision, Recall and F1
metrics = ["Precision", "Recall", "F1"]
x = np.arange(len(df["Model"]))
width = 0.25

plt.figure(figsize=(10, 6))

for i, metric in enumerate(metrics):
    plt.bar(
        x + (i - 1) * width,
        df[metric],
        width,
        label=metric
    )

plt.xticks(x, df["Model"], rotation=10)
plt.ylabel("Score")
plt.title("Model Comparison - Precision, Recall and F1")
plt.ylim(0, 1)
plt.legend()
plt.tight_layout()

plt.savefig(
    "17_classification_metrics_comparison.png",
    dpi=300
)
plt.close()

# Chart 2: ROC-AUC and PR-AUC
plt.figure(figsize=(9, 5))

plt.bar(
    x - width / 2,
    df["ROC_AUC"],
    width,
    label="ROC-AUC"
)

plt.bar(
    x + width / 2,
    df["PR_AUC"],
    width,
    label="PR-AUC"
)

plt.xticks(x, df["Model"], rotation=10)
plt.ylabel("Score")
plt.title("Model Comparison - ROC-AUC and PR-AUC")
plt.ylim(0, 1)
plt.legend()
plt.tight_layout()

plt.savefig(
    "17_auc_comparison.png",
    dpi=300
)
plt.close()

# Chart 3: Accuracy comparison
plt.figure(figsize=(8, 5))

plt.bar(
    df["Model"],
    df["Accuracy"]
)

plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.ylim(0, 1)
plt.xticks(rotation=10)
plt.tight_layout()

plt.savefig(
    "17_accuracy_comparison.png",
    dpi=300
)
plt.close()

# Chart 4: Confusion matrix comparison
confusion_matrices = {
    "Logistic Regression": [
        [37237, 1515],
        [952, 453]
    ],
    "Random Forest": [
        [37695, 1057],
        [896, 509]
    ],
    "XGBoost": [
        [37373, 1379],
        [842, 563]
    ]
}

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, (model_name, matrix) in zip(
    axes,
    confusion_matrices.items()
):
    matrix = np.array(matrix)

    ax.imshow(matrix, cmap="Blues")
    ax.set_title(model_name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Legitimate", "Fraud"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Legitimate", "Fraud"])

    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center"
            )

plt.suptitle("Confusion Matrix Comparison")
plt.tight_layout()

plt.savefig(
    "17_confusion_matrix_comparison.png",
    dpi=300
)
plt.close()

print("\nSTEP 17 COMPLETED SUCCESSFULLY!")

print("\nGenerated Files:")
print("- 17_model_comparison_results.csv")
print("- 17_classification_metrics_comparison.png")
print("- 17_auc_comparison.png")
print("- 17_accuracy_comparison.png")
print("- 17_confusion_matrix_comparison.png")

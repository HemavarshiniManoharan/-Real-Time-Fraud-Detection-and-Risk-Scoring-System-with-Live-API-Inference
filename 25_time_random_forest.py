
import numpy as np
import pandas as pd
import joblib

from scipy.sparse import load_npz
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

print("Loading time-based processed datasets...")

X_train = load_npz("24_X_train_time.npz")
X_val = load_npz("24_X_validation_time.npz")

y_train = pd.read_csv("24_y_train_time.csv").values.ravel()
y_val = pd.read_csv("24_y_validation_time.csv").values.ravel()

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)

print("\nTraining Random Forest...")

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=14,
    min_samples_split=10,
    min_samples_leaf=5,
    max_features="sqrt",
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=2
)

model.fit(X_train, y_train)

print("\nGenerating validation predictions...")

probabilities = model.predict_proba(X_val)[:, 1]

# Find the threshold with the best validation F1
thresholds = np.arange(0.10, 0.91, 0.05)

best_threshold = 0.50
best_f1 = 0

for threshold in thresholds:
    predictions = (probabilities >= threshold).astype(int)

    score = f1_score(
        y_val,
        predictions,
        zero_division=0
    )

    if score > best_f1:
        best_f1 = score
        best_threshold = threshold

# Evaluate at selected threshold
predictions = (probabilities >= best_threshold).astype(int)

print("\nTIME-BASED RANDOM FOREST VALIDATION RESULTS")
print("--------------------------------------------")
print("Accuracy :", round(accuracy_score(y_val, predictions), 4))
print("Precision:", round(precision_score(y_val, predictions, zero_division=0), 4))
print("Recall   :", round(recall_score(y_val, predictions, zero_division=0), 4))
print("F1 Score :", round(f1_score(y_val, predictions, zero_division=0), 4))
print("ROC-AUC  :", round(roc_auc_score(y_val, probabilities), 4))
print("PR-AUC   :", round(average_precision_score(y_val, probabilities), 4))
print("Threshold:", round(best_threshold, 2))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, predictions))

# Save as separate files; preserve the old model
joblib.dump(model, "25_time_random_forest.pkl")
joblib.dump(best_threshold, "25_time_rf_threshold.pkl")

print("\nModel saved successfully!")
print("25_time_random_forest.pkl")
print("25_time_rf_threshold.pkl")

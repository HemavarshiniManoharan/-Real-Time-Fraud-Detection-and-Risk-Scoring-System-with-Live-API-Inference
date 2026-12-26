
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import load_npz

print("Loading Random Forest model...")
model = joblib.load("random_forest_validation_model.pkl")

print("Loading preprocessed training data...")
X_train = load_npz("X_train_processed.npz")

print("Loading training labels...")
y_train = pd.read_csv("y_train.csv")["isFraud"]

# Select a small sample to control memory usage
rng = np.random.default_rng(42)
sample_size = min(500, X_train.shape[0])
sample_indices = rng.choice(
    X_train.shape[0],
    size=sample_size,
    replace=False
)

X_sample = X_train[sample_indices].toarray()

print("Sample shape:", X_sample.shape)

print("Creating SHAP TreeExplainer...")
explainer = shap.TreeExplainer(model)

print("Calculating SHAP values...")
shap_values = explainer.shap_values(X_sample)

# Handle binary classification output
if isinstance(shap_values, list):
    fraud_shap_values = shap_values[1]
elif shap_values.ndim == 3:
    fraud_shap_values = shap_values[:, :, 1]
else:
    fraud_shap_values = shap_values

feature_names = model.feature_names_in_ if hasattr(
    model, "feature_names_in_"
) else None

# Use preprocessor feature names
preprocessor = joblib.load("fraud_preprocessor.pkl")
feature_names = preprocessor.get_feature_names_out()

X_sample_df = pd.DataFrame(
    X_sample,
    columns=feature_names
)

# SHAP summary plot
print("Generating SHAP summary plot...")
shap.summary_plot(
    fraud_shap_values,
    X_sample_df,
    show=False,
    max_display=20
)
plt.tight_layout()
plt.savefig("19_shap_summary.png", dpi=200, bbox_inches="tight")
plt.close()

# SHAP global feature importance
print("Calculating mean absolute SHAP values...")
mean_shap = np.abs(fraud_shap_values).mean(axis=0)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Mean_Absolute_SHAP": mean_shap
}).sort_values(
    by="Mean_Absolute_SHAP",
    ascending=False
)

importance_df.to_csv("19_shap_feature_importance.csv", index=False)

print("\nTOP 20 SHAP FEATURES")
print("--------------------")
print(importance_df.head(20).to_string(index=False))

# Explain one transaction
print("\nGenerating individual transaction explanation...")
explanation = shap.Explanation(
    values=fraud_shap_values[0],
    base_values=explainer.expected_value[1]
        if isinstance(explainer.expected_value, (list, np.ndarray))
        else explainer.expected_value,
    data=X_sample[0],
    feature_names=feature_names
)

shap.plots.waterfall(explanation, max_display=15, show=False)
plt.tight_layout()
plt.savefig("19_individual_transaction_explanation.png",
            dpi=200, bbox_inches="tight")
plt.close()

print("\nSTEP 19 COMPLETED SUCCESSFULLY!")
print("Generated files:")
print("- 19_shap_summary.png")
print("- 19_shap_feature_importance.csv")
print("- 19_individual_transaction_explanation.png")

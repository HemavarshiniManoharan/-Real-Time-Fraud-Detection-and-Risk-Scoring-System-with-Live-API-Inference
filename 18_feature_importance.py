import joblib
import pandas as pd
import matplotlib.pyplot as plt

print("Loading Random Forest model...")
rf_model = joblib.load("random_forest_validation_model.pkl")

print("Loading preprocessing pipeline...")
preprocessor = joblib.load("fraud_preprocessor.pkl")

feature_names = preprocessor.get_feature_names_out()
importance_values = rf_model.feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

importance_df.to_csv("18_feature_importance.csv", index=False)

print("\nTOP 20 IMPORTANT FEATURES")
print("-------------------------")
print(importance_df.head(20).to_string(index=False))

top_features = importance_df.head(20).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(10, 8))
plt.barh(top_features["Feature"], top_features["Importance"])
plt.xlabel("Feature Importance")
plt.ylabel("Features")
plt.title("Random Forest - Top 20 Important Features")
plt.tight_layout()

plt.savefig("18_top_feature_importance.png", dpi=300)
plt.close()

print("\nSTEP 18 COMPLETED SUCCESSFULLY!")
print("Saved:")
print("- 18_feature_importance.csv")
print("- 18_top_feature_importance.png")
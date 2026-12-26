
import pandas as pd
from pathlib import Path

# Load dataset
print("Loading feature-engineered dataset...")
df = pd.read_csv("fraud_feature_engineered.csv")

# Sort transactions chronologically
df = df.sort_values("TransactionDT").reset_index(drop=True)

# Calculate split positions
total_rows = len(df)

train_end = int(total_rows * 0.70)
validation_end = int(total_rows * 0.85)

# Split chronologically
train_df = df.iloc[:train_end].copy()
validation_df = df.iloc[train_end:validation_end].copy()
test_df = df.iloc[validation_end:].copy()

# Save separate datasets
train_df.to_csv("23_train_time.csv", index=False)
validation_df.to_csv("23_validation_time.csv", index=False)
test_df.to_csv("23_test_time.csv", index=False)

# Display results
print("\nTIME-BASED SPLIT COMPLETED")
print("--------------------------------")

for name, data in [
    ("TRAIN", train_df),
    ("VALIDATION", validation_df),
    ("TEST", test_df)
]:
    print(f"\n{name} DATA")
    print("Rows:", len(data))
    print("Fraud cases:", int(data["isFraud"].sum()))
    print("Legitimate cases:", int((data["isFraud"] == 0).sum()))
    print("Fraud percentage:", round(data["isFraud"].mean() * 100, 2), "%")
    print("Start TransactionDT:", data["TransactionDT"].min())
    print("End TransactionDT:", data["TransactionDT"].max())

print("\nSaved files:")
print("23_train_time.csv")
print("23_validation_time.csv")
print("23_test_time.csv")

print("\nAll datasets are sorted chronologically.")


import pandas as pd
import numpy as np

INPUT_PATH = r"F:\Fraud Detection\fraud_model_sample.csv"
OUTPUT_PATH = r"F:\Fraud Detection\fraud_feature_engineered.csv"

print("Loading representative dataset...")

df = pd.read_csv(INPUT_PATH)

print("\nOriginal Dataset Shape:", df.shape)

# 1. Create relative transaction time features
print("\nCreating transaction time features...")

SECONDS_PER_DAY = 24 * 60 * 60

df["TransactionDay"] = (
    df["TransactionDT"] // SECONDS_PER_DAY
).astype("int32")

df["TransactionHour"] = (
    (df["TransactionDT"] % SECONDS_PER_DAY) // 3600
).astype("int8")

# 2. Identity availability indicator
print("Creating identity availability feature...")

df["MissingIdentity"] = (
    df["DeviceType"].isna() &
    df["DeviceInfo"].isna()
).astype("int8")

# 3. Amount feature
print("Creating transaction amount features...")

df["LogTransactionAmt"] = np.log1p(
    df["TransactionAmt"].clip(lower=0)
)

# 4. Check duplicate transactions
print("\nChecking duplicates...")

duplicate_count = df["TransactionID"].duplicated().sum()

print("Duplicate TransactionIDs:", duplicate_count)

# 5. Dataset summary
print("\nFEATURE ENGINEERING SUMMARY")
print("---------------------------")

print("Final Dataset Shape:", df.shape)

print("\nNew Features:")
print([
    "TransactionDay",
    "TransactionHour",
    "MissingIdentity",
    "LogTransactionAmt"
])

print("\nMissing Identity Distribution:")
print(df["MissingIdentity"].value_counts())

print("\nSample Feature Records:")
print(
    df[
        [
            "TransactionID",
            "TransactionAmt",
            "TransactionDay",
            "TransactionHour",
            "MissingIdentity",
            "LogTransactionAmt",
            "isFraud"
        ]
    ].head()
)

# 6. Save dataset
df.to_csv(OUTPUT_PATH, index=False)

print("\nFeature-engineered dataset saved successfully!")
print(OUTPUT_PATH)


import pandas as pd
import os

DATA_PATH = r"F:\Fraud Detection\ieee-fraud-detection"
OUTPUT_PATH = r"F:\Fraud Detection\fraud_model_sample.csv"

transaction_file = os.path.join(
    DATA_PATH, "train_transaction.csv"
)

identity_file = os.path.join(
    DATA_PATH, "train_identity.csv"
)

transaction_cols = [
    "TransactionID", "isFraud", "TransactionDT",
    "TransactionAmt", "ProductCD",
    "card1", "card2", "card3", "card4",
    "card5", "card6", "addr1", "addr2",
    "P_emaildomain", "R_emaildomain"
]

identity_cols = [
    "TransactionID", "DeviceType", "DeviceInfo",
    "id_01", "id_02", "id_05", "id_06",
    "id_11", "id_13", "id_17", "id_19", "id_20"
]

samples = []

print("Sampling from the complete transaction dataset...")

for chunk in pd.read_csv(
    transaction_file,
    usecols=transaction_cols,
    chunksize=50000
):
    # Sample each class separately within each chunk
    sampled_chunk = (
        chunk.groupby("isFraud", group_keys=False)
        .sample(frac=0.34, random_state=42)
    )

    samples.append(sampled_chunk)

transactions = pd.concat(samples, ignore_index=True)

print("Sampled transaction shape:", transactions.shape)

print("\nLoading identity data...")

identity = pd.read_csv(
    identity_file,
    usecols=identity_cols
)

print("Identity shape:", identity.shape)

print("\nMerging sampled data...")

merged = transactions.merge(
    identity,
    on="TransactionID",
    how="left",
    validate="one_to_one"
)

print("\nFINAL REPRESENTATIVE SAMPLE")
print("---------------------------")
print("Rows:", merged.shape[0])
print("Columns:", merged.shape[1])

print("\nFraud distribution:")
print(merged["isFraud"].value_counts())

print("\nFraud percentages:")
print(
    (merged["isFraud"].value_counts(normalize=True) * 100)
    .round(2)
)

merged.to_csv(OUTPUT_PATH, index=False)

print("\nSaved successfully:", OUTPUT_PATH)

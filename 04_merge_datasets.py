
import pandas as pd
import os

DATA_PATH = r"F:\Fraud Detection\ieee-fraud-detection"

transaction_file = os.path.join(
    DATA_PATH, "train_transaction.csv"
)

identity_file = os.path.join(
    DATA_PATH, "train_identity.csv"
)

print("Loading transaction dataset...")

# Select useful transaction columns
transaction_cols = [
    "TransactionID",
    "isFraud",
    "TransactionDT",
    "TransactionAmt",
    "ProductCD",
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr1",
    "addr2",
    "P_emaildomain",
    "R_emaildomain"
]

transactions = pd.read_csv(
    transaction_file,
    usecols=transaction_cols,
    nrows=200000
)

print("Transaction shape:", transactions.shape)

print("\nLoading identity dataset...")

identity_cols = [
    "TransactionID",
    "DeviceType",
    "DeviceInfo",
    "id_01",
    "id_02",
    "id_05",
    "id_06",
    "id_11",
    "id_13",
    "id_17",
    "id_19",
    "id_20"
]

identity = pd.read_csv(
    identity_file,
    usecols=identity_cols
)

print("Identity shape:", identity.shape)

print("\nMerging datasets...")

merged = transactions.merge(
    identity,
    on="TransactionID",
    how="left"
)

print("\nMERGED DATASET")
print("-----------------------")
print("Rows:", merged.shape[0])
print("Columns:", merged.shape[1])

print("\nFirst 5 records:")
print(merged.head())

# Save merged sample
output_file = os.path.join(
    r"F:\Fraud Detection",
    "merged_fraud_sample.csv"
)

merged.to_csv(output_file, index=False)

print("\nMerged dataset saved successfully!")
print(output_file)

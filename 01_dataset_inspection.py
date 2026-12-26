
import pandas as pd
import os

# Dataset folder
DATA_PATH = r"F:\Fraud Detection\ieee-fraud-detection"

# Dataset files
train_path = os.path.join(DATA_PATH, "train_transaction.csv")
identity_path = os.path.join(DATA_PATH, "train_identity.csv")

# Read only first 5 rows to avoid high RAM usage
train_sample = pd.read_csv(train_path, nrows=5)
identity_sample = pd.read_csv(identity_path, nrows=5)

print("TRAIN TRANSACTION DATA")
print("----------------------")
print("Columns:", train_sample.shape[1])
print(train_sample.head())

print("\nTRAIN IDENTITY DATA")
print("-------------------")
print("Columns:", identity_sample.shape[1])
print(identity_sample.head())

# Check target column
print("\nTarget column available:", "isFraud" in train_sample.columns)


import pandas as pd

FILE = "fraud_feature_engineered.csv"

print("Loading dataset...")
df = pd.read_csv(FILE)

print("\nDATASET SHAPE")
print(df.shape)

print("\nCOLUMN NAMES")
print(df.columns.tolist())

print("\nTARGET DISTRIBUTION")
print(df["isFraud"].value_counts())
print("\nTarget percentages:")
print(df["isFraud"].value_counts(normalize=True) * 100)

print("\nTRANSACTION TIME SUMMARY")
print(df["TransactionDT"].describe())

print("\nMISSING TRANSACTIONDT:", df["TransactionDT"].isna().sum())
print("MISSING TARGET:", df["isFraud"].isna().sum())

print("\nFIRST 5 TRANSACTION TIMES")
print(df["TransactionDT"].head())

print("\nLAST 5 TRANSACTION TIMES")
print(df["TransactionDT"].tail())

print("\nCHECK COMPLETED")

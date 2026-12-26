
import pandas as pd
from sklearn.model_selection import train_test_split

INPUT_PATH = r"F:\Fraud Detection\fraud_feature_engineered.csv"

print("Loading feature-engineered dataset...")

df = pd.read_csv(INPUT_PATH)

print("Dataset Shape:", df.shape)

# Separate features and target
X = df.drop(columns=["isFraud", "TransactionID"])
y = df["isFraud"]

print("\nSplitting dataset...")

# Stratified 80:20 split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTRAINING DATA")
print("----------------")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("\nTESTING DATA")
print("----------------")
print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

print("\nTRAIN FRAUD DISTRIBUTION")
print(y_train.value_counts())
print((y_train.value_counts(normalize=True) * 100).round(2))

print("\nTEST FRAUD DISTRIBUTION")
print(y_test.value_counts())
print((y_test.value_counts(normalize=True) * 100).round(2))

# Save split datasets
X_train.to_csv(r"F:\Fraud Detection\X_train.csv", index=False)
X_test.to_csv(r"F:\Fraud Detection\X_test.csv", index=False)

y_train.to_csv(r"F:\Fraud Detection\y_train.csv", index=False)
y_test.to_csv(r"F:\Fraud Detection\y_test.csv", index=False)

print("\nTrain-test split completed and saved!")

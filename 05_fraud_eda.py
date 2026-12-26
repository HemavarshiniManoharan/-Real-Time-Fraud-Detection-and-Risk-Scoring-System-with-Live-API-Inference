
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = r"F:\Fraud Detection\merged_fraud_sample.csv"

print("Loading merged dataset...")

df = pd.read_csv(DATA_PATH)

print("\nDataset Shape:", df.shape)

# 1. Fraud distribution
print("\n1. FRAUD DISTRIBUTION")
print(df["isFraud"].value_counts())

# 2. Transaction amount statistics
print("\n2. TRANSACTION AMOUNT ANALYSIS")
print(df.groupby("isFraud")["TransactionAmt"].describe())

# 3. Fraud percentage by product category
print("\n3. FRAUD BY PRODUCT CATEGORY")

product_fraud = (
    df.groupby("ProductCD")["isFraud"]
    .agg(["count", "mean"])
)

product_fraud["Fraud_Percentage"] = (
    product_fraud["mean"] * 100
)

print(product_fraud)

# 4. Fraud percentage by card type
print("\n4. FRAUD BY CARD TYPE")

card_fraud = (
    df.groupby("card4")["isFraud"]
    .agg(["count", "mean"])
)

card_fraud["Fraud_Percentage"] = (
    card_fraud["mean"] * 100
)

print(card_fraud)

# 5. Missing identity information
print("\n5. IDENTITY INFORMATION")

print("Missing DeviceType:",
      df["DeviceType"].isnull().sum())

print("Missing DeviceInfo:",
      df["DeviceInfo"].isnull().sum())

# 6. Visualizations
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

sns.countplot(
    data=df,
    x="isFraud",
    ax=axes[0, 0]
)
axes[0, 0].set_title("Fraud vs Legitimate Transactions")
axes[0, 0].set_xticks([0, 1], ["Legitimate", "Fraud"])

sns.boxplot(
    data=df,
    x="isFraud",
    y="TransactionAmt",
    showfliers=False,
    ax=axes[0, 1]
)
axes[0, 1].set_title("Transaction Amount by Fraud Status")
axes[0, 1].set_xticks([0, 1], ["Legitimate", "Fraud"])

sns.barplot(
    data=product_fraud.reset_index(),
    x="ProductCD",
    y="Fraud_Percentage",
    ax=axes[1, 0]
)
axes[1, 0].set_title("Fraud Percentage by Product Category")

sns.barplot(
    data=card_fraud.reset_index(),
    x="card4",
    y="Fraud_Percentage",
    ax=axes[1, 1]
)
axes[1, 1].set_title("Fraud Percentage by Card Type")

plt.tight_layout()
plt.show()

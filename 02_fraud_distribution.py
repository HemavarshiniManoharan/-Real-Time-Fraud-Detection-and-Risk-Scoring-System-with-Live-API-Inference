
import pandas as pd
import matplotlib.pyplot as plt

DATA_PATH = r"F:\Fraud Detection\ieee-fraud-detection\train_transaction.csv"

# Store class counts
class_counts = {0: 0, 1: 0}
total_rows = 0

print("Reading dataset in chunks...")

# Read only the target column to reduce RAM usage
for chunk in pd.read_csv(
    DATA_PATH,
    usecols=["isFraud"],
    chunksize=50000
):
    counts = chunk["isFraud"].value_counts()

    class_counts[0] += counts.get(0, 0)
    class_counts[1] += counts.get(1, 0)

    total_rows += len(chunk)

# Calculate percentages
legitimate = class_counts[0]
fraudulent = class_counts[1]

legitimate_pct = (legitimate / total_rows) * 100
fraudulent_pct = (fraudulent / total_rows) * 100

print("\nFRAUD DISTRIBUTION")
print("------------------")
print("Total Transactions:", total_rows)
print("Legitimate Transactions:", legitimate)
print("Fraudulent Transactions:", fraudulent)

print(f"\nLegitimate Percentage: {legitimate_pct:.2f}%")
print(f"Fraud Percentage: {fraudulent_pct:.2f}%")

# Visualize class distribution
labels = ["Legitimate", "Fraudulent"]
values = [legitimate, fraudulent]

plt.figure(figsize=(8, 5))
plt.bar(labels, values)
plt.title("Fraud vs Legitimate Transaction Distribution")
plt.xlabel("Transaction Type")
plt.ylabel("Number of Transactions")
plt.tight_layout()
plt.show()

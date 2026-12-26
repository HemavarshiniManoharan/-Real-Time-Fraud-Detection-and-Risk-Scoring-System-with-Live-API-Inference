
import pandas as pd

DATA_PATH = r"F:\Fraud Detection\ieee-fraud-detection"

files = {
    "Transaction": DATA_PATH + r"\train_transaction.csv",
    "Identity": DATA_PATH + r"\train_identity.csv"
}

for name, file_path in files.items():

    print(f"\n{name.upper()} DATASET")
    print("=" * 50)

    missing_counts = None
    total_rows = 0

    # Process in smaller chunks to save RAM
    for chunk in pd.read_csv(file_path, chunksize=20000):

        counts = chunk.isnull().sum()

        if missing_counts is None:
            missing_counts = counts
        else:
            missing_counts += counts

        total_rows += len(chunk)

    missing_percentage = (
        missing_counts / total_rows * 100
    ).sort_values(ascending=False)

    result = pd.DataFrame({
        "Missing_Count": missing_counts,
        "Missing_Percentage": missing_percentage
    })

    result = result[result["Missing_Count"] > 0]

    print("Total Rows:", total_rows)
    print("Total Columns:", len(missing_counts))
    print("Columns with Missing Values:", len(result))

    print("\nTop 20 columns with missing values:")
    print(result.head(20).round(2))


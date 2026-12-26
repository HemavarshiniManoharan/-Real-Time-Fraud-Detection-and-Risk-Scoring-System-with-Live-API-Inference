
import joblib
import pandas as pd
import traceback

print("Loading preprocessor...")

try:
    preprocessor = joblib.load("24_time_preprocessor.pkl")
    print("1. Preprocessor loaded successfully")

    print("\nChecking input feature names...")
    expected_columns = list(preprocessor.feature_names_in_)
    print("2. Input columns:", len(expected_columns))

    print("\nChecking training dataset...")
    training_data = pd.read_csv("23_train_time.csv")
    training_data = training_data.drop(
        columns=["TransactionID", "isFraud"],
        errors="ignore"
    )
    print("3. Dataset columns:", len(training_data.columns))

    print("\nReordering columns...")
    training_data = training_data.reindex(
        columns=expected_columns
    )
    print("4. Column reordering successful")

    print("\nChecking missing columns...")
    print(training_data.columns[training_data.isnull().all()].tolist())

    print("\nChecking transformed feature names...")
    feature_names = preprocessor.get_feature_names_out()
    print("5. Feature names generated:", len(feature_names))

    print("\nChecking categorical columns...")
    categorical_columns = []

    for name, transformer, columns in preprocessor.transformers_:
        if name == "cat":
            categorical_columns = list(columns)

    print("6. Categorical columns:", categorical_columns)

    print("\nALL PREPROCESSOR CHECKS PASSED")

except Exception as error:
    print("\nERROR FOUND:")
    print(error)
    traceback.print_exc()

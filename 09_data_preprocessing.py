
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy.sparse import csr_matrix, save_npz

# --------------------------------------------------
# 1. PROJECT PATH
# --------------------------------------------------

BASE_DIR = r"F:\Fraud Detection"

print("Loading training and testing datasets...")

X_train = pd.read_csv(os.path.join(BASE_DIR, "X_train.csv"))
X_test = pd.read_csv(os.path.join(BASE_DIR, "X_test.csv"))

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# --------------------------------------------------
# 2. IDENTIFY FEATURE TYPES
# --------------------------------------------------

categorical_cols = X_train.select_dtypes(
    include=["object", "string", "category"]
).columns.tolist()

numerical_cols = [
    col for col in X_train.columns
    if col not in categorical_cols
]

print("\nNumerical Features:", len(numerical_cols))
print("Categorical Features:", len(categorical_cols))

# --------------------------------------------------
# 3. CLEAN CATEGORICAL VALUES
# --------------------------------------------------

print("\nCleaning categorical missing values...")

for col in categorical_cols:

    # Convert each non-missing value to a normal string.
    # Convert every missing value to numpy NaN.
    X_train[col] = X_train[col].map(
        lambda value: np.nan if pd.isna(value) else str(value)
    )

    X_test[col] = X_test[col].map(
        lambda value: np.nan if pd.isna(value) else str(value)
    )

# --------------------------------------------------
# 4. NUMERICAL PIPELINE
# --------------------------------------------------

numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

# --------------------------------------------------
# 5. CATEGORICAL PIPELINE
# --------------------------------------------------

categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="Missing"
            )
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=50,
                max_categories=50,
                sparse_output=True
            )
        )
    ]
)

# --------------------------------------------------
# 6. COMBINE PREPROCESSING
# --------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_pipeline, numerical_cols),
        ("cat", categorical_pipeline, categorical_cols)
    ],
    remainder="drop",
    sparse_threshold=1.0
)

# --------------------------------------------------
# 7. FIT TRAINING DATA
# --------------------------------------------------

print("\nFitting preprocessing on training data...")

X_train_processed = preprocessor.fit_transform(X_train)

print("Training preprocessing completed!")

# --------------------------------------------------
# 8. TRANSFORM TEST DATA
# --------------------------------------------------

print("\nTransforming testing data...")

X_test_processed = preprocessor.transform(X_test)

print("Testing preprocessing completed!")

# --------------------------------------------------
# 9. CONVERT TO SPARSE FORMAT
# --------------------------------------------------

X_train_processed = csr_matrix(X_train_processed)
X_test_processed = csr_matrix(X_test_processed)

print("\nProcessed Training Shape:", X_train_processed.shape)
print("Processed Testing Shape:", X_test_processed.shape)

# --------------------------------------------------
# 10. SAVE PROCESSED DATA
# --------------------------------------------------

print("\nSaving processed files...")

save_npz(
    os.path.join(BASE_DIR, "X_train_processed.npz"),
    X_train_processed
)

save_npz(
    os.path.join(BASE_DIR, "X_test_processed.npz"),
    X_test_processed
)

joblib.dump(
    preprocessor,
    os.path.join(BASE_DIR, "fraud_preprocessor.pkl")
)

# --------------------------------------------------
# 11. FINAL SUMMARY
# --------------------------------------------------

print("\n======================================")
print("DATA PREPROCESSING COMPLETED")
print("======================================")

print("Training rows:", X_train_processed.shape[0])
print("Testing rows:", X_test_processed.shape[0])
print("Total processed features:", X_train_processed.shape[1])

print("\nGenerated files:")
print("1. X_train_processed.npz")
print("2. X_test_processed.npz")
print("3. fraud_preprocessor.pkl")

print("\nSTEP 9 COMPLETED SUCCESSFULLY!")

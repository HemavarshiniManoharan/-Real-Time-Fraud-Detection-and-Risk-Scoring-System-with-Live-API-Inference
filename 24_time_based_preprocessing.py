
import pandas as pd
import numpy as np
import joblib
from scipy.sparse import save_npz
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

print("Loading time-based datasets...")

train_df = pd.read_csv("23_train_time.csv")
val_df = pd.read_csv("23_validation_time.csv")
test_df = pd.read_csv("23_test_time.csv")

# Separate target and features
drop_cols = ["isFraud", "TransactionID"]

X_train = train_df.drop(columns=drop_cols)
y_train = train_df["isFraud"]

X_val = val_df.drop(columns=drop_cols)
y_val = val_df["isFraud"]

X_test = test_df.drop(columns=drop_cols)
y_test = test_df["isFraud"]

# Identify numerical and categorical columns
numerical_cols = X_train.select_dtypes(
    include=["int64", "float64", "int32", "float32"]
).columns.tolist()

categorical_cols = X_train.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

print("\nNumerical features:", len(numerical_cols))
print("Categorical features:", len(categorical_cols))

# Convert categorical missing values safely
for col in categorical_cols:
    X_train[col] = X_train[col].map(
        lambda x: np.nan if pd.isna(x) else str(x)
    )
    X_val[col] = X_val[col].map(
        lambda x: np.nan if pd.isna(x) else str(x)
    )
    X_test[col] = X_test[col].map(
        lambda x: np.nan if pd.isna(x) else str(x)
    )

# Numerical preprocessing
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        min_frequency=50,
        max_categories=50,
        sparse_output=True
    ))
])

# Combine pipelines
preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_cols),
    ("cat", categorical_pipeline, categorical_cols)
], sparse_threshold=1.0)

# IMPORTANT: Fit only on training data
print("\nFitting preprocessing on TRAINING data...")
X_train_processed = preprocessor.fit_transform(X_train)

print("Transforming validation data...")
X_val_processed = preprocessor.transform(X_val)

print("Transforming test data...")
X_test_processed = preprocessor.transform(X_test)

# Save processed data
save_npz("24_X_train_time.npz", X_train_processed)
save_npz("24_X_validation_time.npz", X_val_processed)
save_npz("24_X_test_time.npz", X_test_processed)

# Save labels
y_train.to_csv("24_y_train_time.csv", index=False)
y_val.to_csv("24_y_validation_time.csv", index=False)
y_test.to_csv("24_y_test_time.csv", index=False)

# Save fitted preprocessor
joblib.dump(preprocessor, "24_time_preprocessor.pkl")

print("\nPREPROCESSING COMPLETED")
print("--------------------------------")
print("Training shape:", X_train_processed.shape)
print("Validation shape:", X_val_processed.shape)
print("Test shape:", X_test_processed.shape)
print("\nPreprocessor fitted ONLY on training data.")
print("All processed files saved successfully.")

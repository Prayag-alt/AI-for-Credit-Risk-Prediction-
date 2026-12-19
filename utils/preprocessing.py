"""
utils/preprocessing.py
-----------------------
All data-loading and preprocessing helpers used by train.py and app.py.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
import pickle, logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

# ── Column meta-data ──────────────────────────────────────────────────────────
CATEGORICAL_COLS = [
    "credit_history", "purpose", "savings",
    "checking_account", "employment", "housing",
]
NUMERICAL_COLS = [
    "age", "income", "loan_amount", "loan_duration",
    "existing_credits", "num_dependents", "telephone", "foreign_worker",
]
TARGET_COL = "risk"


def load_data(csv_path: str) -> pd.DataFrame:
    """Load the credit dataset from a CSV file."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")
    df = pd.read_csv(path)
    logger.info(f"Loaded {len(df)} rows × {len(df.columns)} columns from {path}")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values: median for numeric, mode for categorical."""
    df = df.copy()
    num_imputer = SimpleImputer(strategy="median")
    cat_imputer = SimpleImputer(strategy="most_frequent")

    num_cols_present = [c for c in NUMERICAL_COLS if c in df.columns]
    cat_cols_present = [c for c in CATEGORICAL_COLS if c in df.columns]

    if num_cols_present:
        df[num_cols_present] = num_imputer.fit_transform(df[num_cols_present])
    if cat_cols_present:
        df[cat_cols_present] = cat_imputer.fit_transform(df[cat_cols_present])

    logger.info(f"Missing values after imputation: {df.isnull().sum().sum()}")
    return df


def encode_categoricals(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Label-encode categorical columns.
    Returns (encoded_df, encoders_dict) so encoders can be saved and reused.
    """
    df = df.copy()
    encoders = {}
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
    logger.info(f"Encoded {len(encoders)} categorical columns.")
    return df, encoders


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Standard-scale numerical features (fit on train only)."""
    scaler = StandardScaler()
    num_cols = [c for c in NUMERICAL_COLS if c in X_train.columns]
    X_train = X_train.copy()
    X_test  = X_test.copy()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols]  = scaler.transform(X_test[num_cols])
    logger.info("Feature scaling applied.")
    return X_train, X_test, scaler


def full_preprocessing_pipeline(
    csv_path: str,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """
    End-to-end preprocessing.
    Returns: X_train, X_test, y_train, y_test, feature_names, encoders, scaler
    """
    df = load_data(csv_path)
    df = handle_missing_values(df)
    df, encoders = encode_categoricals(df)

    feature_cols = CATEGORICAL_COLS + NUMERICAL_COLS
    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    logger.info(f"Train: {len(X_train)}  |  Test: {len(X_test)}")

    X_train, X_test, scaler = scale_features(X_train, X_test)

    return X_train, X_test, y_train, y_test, feature_cols, encoders, scaler


def save_artifact(obj, path: str):
    """Pickle-save any Python object."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    logger.info(f"Saved → {path}")


def load_artifact(path: str):
    """Load a pickled object."""
    with open(path, "rb") as f:
        return pickle.load(f)

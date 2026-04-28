# =============================================================================
# preprocessing.py — Load, clean, and encode the Telco churn dataset
# =============================================================================
#
# PURPOSE:
#   Convert the raw CSV into clean numeric arrays that the Decision Tree
#   and Bagging ensemble can consume. Machine learning algorithms work on
#   numbers — not strings like "Month-to-month" or "Fiber optic".
#
# STEPS:
#   1. Load the CSV
#   2. Drop unusable rows (missing TotalCharges)
#   3. Drop the customerID column (not a predictive feature)
#   4. Encode the target column (Churn: Yes→1, No→0)
#   5. Encode categorical columns (Yes/No → 1/0, multi-value → integers)
#   6. Return train/test split as numpy arrays
#
# WHY MANUAL ENCODING?
#   We avoid sklearn's LabelEncoder/OrdinalEncoder to keep everything
#   from scratch and transparent. Every encoding decision is explicit.
# =============================================================================

import os
import numpy as np
import pandas as pd
from config import DATA_PATH, TEST_SIZE, RANDOM_SEED, PREPROCESS_CACHE_PATH, ENCODED_DATA_PATH


# Column names that are binary Yes/No → encoded as 1/0
BINARY_COLUMNS = [
    "Partner", "Dependents", "PhoneService",
    "PaperlessBilling", "Churn"
]

# Columns with more than 2 categories → encoded as integers
MULTI_CATEGORY_COLUMNS = {
    "gender"          : {"Male": 0, "Female": 1},
    "MultipleLines"   : {"No phone service": 0, "No": 1, "Yes": 2},
    "InternetService" : {"No": 0, "DSL": 1, "Fiber optic": 2},
    "OnlineSecurity"  : {"No internet service": 0, "No": 1, "Yes": 2},
    "OnlineBackup"    : {"No internet service": 0, "No": 1, "Yes": 2},
    "DeviceProtection": {"No internet service": 0, "No": 1, "Yes": 2},
    "TechSupport"     : {"No internet service": 0, "No": 1, "Yes": 2},
    "StreamingTV"     : {"No internet service": 0, "No": 1, "Yes": 2},
    "StreamingMovies" : {"No internet service": 0, "No": 1, "Yes": 2},
    "Contract"        : {"Month-to-month": 0, "One year": 1, "Two year": 2},
    "PaymentMethod"   : {
        "Electronic check"          : 0,
        "Mailed check"              : 1,
        "Bank transfer (automatic)" : 2,
        "Credit card (automatic)"   : 3,
    },
}

# Numeric columns — kept as-is (no encoding needed)
NUMERIC_COLUMNS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]


def load_and_clean(filepath: str = DATA_PATH) -> pd.DataFrame:
    """
    Load the raw CSV and apply basic cleaning.

    Key issues in the Telco dataset:
      1. TotalCharges is stored as a string and contains spaces for new
         customers (tenure=0). We coerce to float and drop those rows.
      2. customerID is a unique identifier — not a predictive feature.
         Including it would cause the model to memorise IDs, not learn patterns.
      3. SeniorCitizen is already 0/1 — no encoding needed.

    Returns a clean DataFrame ready for encoding.
    """
    df = pd.read_csv(filepath)

    # TotalCharges has spaces for some rows — convert, drop NaN
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    rows_before = len(df)
    df.dropna(subset=["TotalCharges"], inplace=True)
    dropped = rows_before - len(df)
    if dropped > 0:
        print(f"[Preprocessing] Dropped {dropped} rows with missing TotalCharges")

    # Drop the ID column — unique per customer, zero predictive value
    df.drop(columns=["customerID"], inplace=True)

    print(f"[Preprocessing] Loaded {len(df)} rows × {len(df.columns)} columns")
    return df


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode all categorical columns into integers.

    WHY ORDINAL ENCODING FOR CONTRACT?
      Tree-based models don't care about ordinal relationships — they find
      splits by trying all possible thresholds. So encoding Contract as
      {Month-to-month:0, One year:1, Two year:2} works fine: the tree
      will find "Contract <= 0 (month-to-month)" as a split naturally.

    WHY NOT ONE-HOT ENCODING?
      One-hot would explode our feature space (e.g., PaymentMethod → 4 columns)
      and isn't necessary for tree-based models. Trees handle ordinal integers
      just as well because they find thresholds by scanning values.

    Returns a DataFrame with all columns as numeric.
    """
    df = df.copy()

    # Binary columns: Yes → 1, No → 0
    for col in BINARY_COLUMNS:
        if col in df.columns:
            df[col] = df[col].map({"Yes": 1, "No": 0})

    # Multi-category columns: map to integer codes
    for col, mapping in MULTI_CATEGORY_COLUMNS.items():
        if col in df.columns:
            df[col] = df[col].map(mapping)

    # Verify no NaN values remain after encoding
    missing = df.isnull().sum()
    if missing.any():
        problem_cols = missing[missing > 0].index.tolist()
        print(f"[Preprocessing] WARNING: NaN in columns after encoding: {problem_cols}")
        df.dropna(inplace=True)

    return df


def get_feature_names(df: pd.DataFrame) -> list[str]:
    """
    Return the ordered list of feature column names (all columns except Churn).
    Used by the Streamlit app to display feature importances.
    """
    return [c for c in df.columns if c != "Churn"]


def train_test_split_manual(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = TEST_SIZE,
    seed: int = RANDOM_SEED
) -> tuple:
    """
    Split arrays into train and test sets without sklearn.

    Implementation:
      1. Create a shuffled index array using the random seed.
      2. Slice the first (1-test_size) fraction as train, rest as test.

    This is exactly what sklearn's train_test_split does internally.
    Implementing it manually keeps the project self-contained.

    Returns: X_train, X_test, y_train, y_test
    """
    rng = np.random.RandomState(seed)
    n = len(X)

    # Shuffle indices
    indices = rng.permutation(n)

    # Calculate split point
    n_test  = int(n * test_size)
    n_train = n - n_test

    train_idx = indices[:n_train]
    test_idx  = indices[n_train:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def _is_cache_valid(data_path: str, cache_path: str, encoded_path: str) -> bool:
    """
    Cache is valid if the cache files exist and are newer than the raw data.
    """
    if not os.path.exists(cache_path) or not os.path.exists(encoded_path):
        return False

    data_mtime = os.path.getmtime(data_path)
    cache_mtime = os.path.getmtime(cache_path)
    encoded_mtime = os.path.getmtime(encoded_path)

    return cache_mtime >= data_mtime and encoded_mtime >= data_mtime


def _load_cache(cache_path: str, encoded_path: str):
    """Load cached arrays and encoded dataframe."""
    cached = np.load(cache_path, allow_pickle=True)
    X_train = cached["X_train"]
    X_test = cached["X_test"]
    y_train = cached["y_train"]
    y_test = cached["y_test"]
    feature_names = cached["feature_names"].tolist()
    df_encoded = pd.read_csv(encoded_path)
    return X_train, X_test, y_train, y_test, feature_names, df_encoded


def _save_cache(
    cache_path: str,
    encoded_path: str,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    df_encoded: pd.DataFrame,
) -> None:
    """Persist preprocessed outputs to disk for reuse."""
    np.savez_compressed(
        cache_path,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_names=np.array(feature_names, dtype=object),
    )
    df_encoded.to_csv(encoded_path, index=False)


def run_preprocessing(filepath: str = DATA_PATH, use_cache: bool = True):
    """
    Full preprocessing pipeline.

    Returns:
        X_train, X_test  : feature arrays (float64)
        y_train, y_test  : label arrays (int: 0 or 1)
        feature_names    : list of feature column names
        df_encoded       : full encoded DataFrame (for Streamlit EDA charts)
    """
    if use_cache and _is_cache_valid(filepath, PREPROCESS_CACHE_PATH, ENCODED_DATA_PATH):
        print("[Preprocessing] Using cached data")
        return _load_cache(PREPROCESS_CACHE_PATH, ENCODED_DATA_PATH)

    df_raw = load_and_clean(filepath)
    df_encoded = encode_features(df_raw)

    feature_names = get_feature_names(df_encoded)

    X = df_encoded[feature_names].values.astype(np.float64)
    y = df_encoded["Churn"].values.astype(int)

    X_train, X_test, y_train, y_test = train_test_split_manual(X, y)

    churn_rate = y.mean()
    print(f"[Preprocessing] Churn rate: {churn_rate:.1%}  "
          f"(train: {len(y_train)}, test: {len(y_test)})")
    print(f"[Preprocessing] Features: {len(feature_names)}")

    _save_cache(
        PREPROCESS_CACHE_PATH,
        ENCODED_DATA_PATH,
        X_train,
        X_test,
        y_train,
        y_test,
        feature_names,
        df_encoded,
    )

    return X_train, X_test, y_train, y_test, feature_names, df_encoded

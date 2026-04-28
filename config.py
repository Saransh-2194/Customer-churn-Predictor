# =============================================================================
# config.py — Central configuration for the Churn Prediction System
# =============================================================================
# All tuneable parameters live here. Change them once, every module picks
# them up automatically.
# =============================================================================

import os

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, "Telco Customer Churn.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
PREPROCESS_CACHE_PATH = os.path.join(BASE_DIR, "preprocessed_data.npz")
ENCODED_DATA_PATH = os.path.join(BASE_DIR, "telco_encoded.csv")

# -----------------------------------------------------------------------------
# Decision Tree parameters
# -----------------------------------------------------------------------------

# Maximum depth of each individual tree.
# Deeper = more complex trees, more prone to overfitting on their own.
# Bagging corrects overfitting, so individual trees can be deeper.
# Typical range: 5–15. None = grow until pure leaves (usually too deep).
MAX_DEPTH = 8

# Minimum samples required to split a node.
# Prevents splitting on tiny groups. Raise this on noisy data.
MIN_SAMPLES_SPLIT = 10

# Minimum samples that must be in a leaf node.
# Leaf nodes with fewer samples are not created.
MIN_SAMPLES_LEAF = 5

# Criterion for measuring split quality.
# "gini"    → Gini impurity (faster, generally equally good)
# "entropy" → Information gain (slightly more expensive)
CRITERION = "gini"

# -----------------------------------------------------------------------------
# Bagging (Random Forest) parameters
# -----------------------------------------------------------------------------

# Number of trees in the ensemble.
# More trees = more stable predictions + slower training.
# After ~100 trees, accuracy gains diminish. 50 is a good balance.
N_TREES = 50

# Fraction of training samples to use per tree (bootstrap sample size).
# 1.0 = full dataset size (with replacement = bootstrap).
# Lower values increase diversity between trees.
MAX_SAMPLES_FRACTION = 1.0

# Number of features to consider at each split in each tree.
# "sqrt" = sqrt(n_features)  → standard for classification (Random Forest default)
# "log2" = log2(n_features)  → slightly fewer features, more diversity
# None   = use all features  → plain bagging (less diverse than Random Forest)
# Using sqrt makes this a proper Random Forest, not just plain bagging.
MAX_FEATURES = "sqrt"

# Random seed for reproducibility.
RANDOM_SEED = 42

# -----------------------------------------------------------------------------
# Train/test split
# -----------------------------------------------------------------------------

TEST_SIZE = 0.20   # 20% of data held out for evaluation

# -----------------------------------------------------------------------------
# Streamlit UI
# -----------------------------------------------------------------------------

# Churn probability threshold above which a customer is flagged as high risk.
CHURN_THRESHOLD = 0.5

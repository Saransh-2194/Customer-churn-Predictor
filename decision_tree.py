# =============================================================================
# decision_tree.py — Decision Tree classifier, built entirely from scratch
# =============================================================================
#
# WHAT IS A DECISION TREE?
# ──────────────────────────
# A decision tree is a flowchart-like structure where:
#   - Each INTERNAL NODE tests one feature against a threshold.
#     e.g. "Is tenure <= 12?"
#   - Each BRANCH is the result of that test (True / False).
#   - Each LEAF NODE holds a prediction (class label + probability).
#
# During TRAINING, the tree learns which feature and threshold at each
# node best separates churn=1 from churn=0 customers.
#
# During PREDICTION, a customer's features flow down the tree, taking
# branches at each node until reaching a leaf — that leaf's class is
# the prediction.
#
# HOW THE BEST SPLIT IS CHOSEN — GINI IMPURITY:
# ───────────────────────────────────────────────
# At each node, we want to split data into two groups that are as
# "pure" as possible — i.e. one group mostly churn, the other mostly
# no-churn.
#
# Gini Impurity of a node = 1 - Σ(p_i²)
#   where p_i is the fraction of samples belonging to class i.
#
# Perfect purity  → Gini = 0   (all samples are one class)
# Maximum impurity→ Gini = 0.5 (50/50 split between two classes)
#
# Weighted Gini after split:
#   Gini(split) = (n_left/n) × Gini(left) + (n_right/n) × Gini(right)
#
# We search ALL features and ALL thresholds and pick the split with
# the LOWEST weighted Gini — that's the best split.
#
# ENTROPY (alternative to Gini):
# ─────────────────────────────
# Entropy = -Σ(p_i × log2(p_i))
# Information Gain = Entropy(parent) - weighted Entropy(children)
# We maximise Information Gain, which is equivalent to minimising entropy.
# Gini is faster (no log) and usually gives similar results.
#
# STOPPING CONDITIONS (when to stop growing):
# ─────────────────────────────────────────────
#   1. max_depth reached       → stop, make leaf
#   2. Node too small to split → stop (min_samples_split)
#   3. Leaf would be too small → stop (min_samples_leaf)
#   4. Node is already pure    → stop (all one class)
#   5. No valid split found    → stop
# =============================================================================

import numpy as np
from config import MAX_DEPTH, MIN_SAMPLES_SPLIT, MIN_SAMPLES_LEAF, CRITERION


# =============================================================================
# NODE — the building block of the tree
# =============================================================================

class Node:
    """
    A single node in the decision tree.

    Internal nodes have: feature_index, threshold, left, right
    Leaf nodes have:     value (majority class), class_probs
    """

    def __init__(
        self,
        feature_index : int   = None,   # which feature to split on
        threshold     : float = None,   # split threshold value
        left          = None,           # left child Node (feature <= threshold)
        right         = None,           # right child Node (feature > threshold)
        value         : int   = None,   # leaf prediction (majority class)
        class_probs   : np.ndarray = None,  # [P(no churn), P(churn)] at leaf
        n_samples     : int   = 0,      # number of training samples here
        impurity      : float = 0.0,    # Gini/entropy at this node
    ):
        self.feature_index = feature_index
        self.threshold     = threshold
        self.left          = left
        self.right         = right
        self.value         = value
        self.class_probs   = class_probs
        self.n_samples     = n_samples
        self.impurity      = impurity

    def is_leaf(self) -> bool:
        """A node is a leaf if it has a value (prediction) and no children."""
        return self.value is not None


# =============================================================================
# IMPURITY FUNCTIONS
# =============================================================================

def gini_impurity(y: np.ndarray) -> float:
    """
    Compute Gini impurity for a set of labels.

    Formula: 1 - Σ(p_k²)  where p_k = fraction of class k in y.

    Examples:
      y = [0,0,0,0]  → p0=1.0 → gini = 1 - 1.0 = 0.0  (perfect purity)
      y = [0,0,1,1]  → p0=0.5, p1=0.5 → gini = 1-0.25-0.25 = 0.5  (max impurity)
      y = [0,0,0,1]  → p0=0.75, p1=0.25 → gini = 1-0.5625-0.0625 = 0.375
    """
    n = len(y)
    if n == 0:
        return 0.0
    # Count occurrences of each class
    _, counts = np.unique(y, return_counts=True)
    probs = counts / n
    return 1.0 - np.sum(probs ** 2)


def entropy(y: np.ndarray) -> float:
    """
    Compute Shannon entropy for a set of labels.

    Formula: -Σ(p_k × log2(p_k))

    Examples:
      y = [0,0,0,0]  → entropy = 0   (no uncertainty)
      y = [0,0,1,1]  → entropy = 1.0 (maximum uncertainty for 2 classes)
    """
    n = len(y)
    if n == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    probs = counts / n
    # Clip to avoid log(0) — though counts > 0 by construction here
    return -np.sum(probs * np.log2(np.clip(probs, 1e-12, 1.0)))


def weighted_impurity(
    y_left: np.ndarray,
    y_right: np.ndarray,
    criterion: str = CRITERION
) -> float:
    """
    Compute the weighted impurity of a binary split.

    After splitting y into y_left and y_right, the overall impurity is:
      weighted = (n_left/n) × impurity(left) + (n_right/n) × impurity(right)

    Smaller weighted impurity = better split.
    """
    n       = len(y_left) + len(y_right)
    n_left  = len(y_left)
    n_right = len(y_right)

    if criterion == "gini":
        imp_fn = gini_impurity
    else:
        imp_fn = entropy

    return (n_left / n) * imp_fn(y_left) + (n_right / n) * imp_fn(y_right)


# =============================================================================
# SPLIT FINDING — the most important part of the tree
# =============================================================================

def find_best_split(
    X: np.ndarray,
    y: np.ndarray,
    feature_indices: np.ndarray,
    criterion: str = CRITERION,
    min_samples_leaf: int = MIN_SAMPLES_LEAF
) -> tuple[int, float, float]:
    """
    Search for the best (feature, threshold) pair to split node data.

    ALGORITHM:
      For each feature in feature_indices:
        Sort the unique values of that feature.
        For each adjacent pair of values, try the midpoint as a threshold.
        Split y into left (feature <= threshold) and right (feature > threshold).
        Compute weighted impurity of this split.
        If best so far, remember it.

    WHY MIDPOINTS?
      If values are [1, 2, 5, 8], the candidate thresholds are:
      1.5, 3.5, 6.5 — midpoints between consecutive unique values.
      This covers all meaningful splits without redundancy.

    Args:
        X               : feature matrix for samples at this node
        y               : labels for samples at this node
        feature_indices : which features to consider (subset for Random Forest)
        criterion       : "gini" or "entropy"
        min_samples_leaf: both sides of split must have at least this many samples

    Returns:
        (best_feature_index, best_threshold, best_impurity)
        Returns (None, None, inf) if no valid split found.
    """
    best_feature   = None
    best_threshold = None
    best_impurity  = float("inf")

    for feature_idx in feature_indices:
        col_values = X[:, feature_idx]

        # Unique sorted values — candidate thresholds are midpoints between them
        unique_vals = np.unique(col_values)
        if len(unique_vals) <= 1:
            continue   # Can't split on a constant feature

        thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2.0

        for threshold in thresholds:
            left_mask  = col_values <= threshold
            right_mask = ~left_mask

            # Enforce minimum leaf size
            if left_mask.sum() < min_samples_leaf or right_mask.sum() < min_samples_leaf:
                continue

            y_left  = y[left_mask]
            y_right = y[right_mask]

            imp = weighted_impurity(y_left, y_right, criterion)

            if imp < best_impurity:
                best_impurity  = imp
                best_feature   = feature_idx
                best_threshold = threshold

    return best_feature, best_threshold, best_impurity


# =============================================================================
# DECISION TREE CLASS
# =============================================================================

class DecisionTree:
    """
    A binary classification Decision Tree, built from scratch.

    Supports:
      - Gini impurity or entropy as the splitting criterion
      - max_depth, min_samples_split, min_samples_leaf stopping conditions
      - Feature subsampling per split (used by Bagging to create diversity)
      - Probability predictions (not just hard class labels)
      - Feature importance scores (cumulative impurity reduction per feature)

    Usage:
        tree = DecisionTree(max_depth=8)
        tree.fit(X_train, y_train)
        predictions    = tree.predict(X_test)
        probabilities  = tree.predict_proba(X_test)
    """

    def __init__(
        self,
        max_depth         : int   = MAX_DEPTH,
        min_samples_split : int   = MIN_SAMPLES_SPLIT,
        min_samples_leaf  : int   = MIN_SAMPLES_LEAF,
        criterion         : str   = CRITERION,
        max_features      : str | int | None = None,
        random_state      : int   = None,
    ):
        self.max_depth          = max_depth
        self.min_samples_split  = min_samples_split
        self.min_samples_leaf   = min_samples_leaf
        self.criterion          = criterion
        self.max_features       = max_features
        self.random_state       = random_state

        self.root               = None
        self.n_features_        = None
        self.n_classes_         = None
        self.feature_importances_ = None
        self._rng               = np.random.RandomState(random_state)

    # ── TRAINING ─────────────────────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTree":
        """
        Train the decision tree on feature matrix X and labels y.

        Recursively builds the tree by:
          1. Finding the best split at the current node
          2. Splitting data into left and right subsets
          3. Recursing on each subset

        Feature importances are accumulated during building: each split
        records how much it reduced impurity (weighted by the number of
        samples that flowed through it). More important features cause
        larger reductions across more samples.
        """
        self.n_features_ = X.shape[1]
        self.n_classes_  = len(np.unique(y))

        # Initialise importance accumulator (one value per feature)
        self._importance_accumulator = np.zeros(self.n_features_)

        self.root = self._build(X, y, depth=0)

        # Normalise importances to sum to 1
        total = self._importance_accumulator.sum()
        if total > 0:
            self.feature_importances_ = self._importance_accumulator / total
        else:
            self.feature_importances_ = self._importance_accumulator

        return self

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int) -> Node:
        """
        Recursively build the tree. Returns the root Node of this subtree.

        This is the core recursive function. It alternates between:
          - Creating a LEAF (stopping condition met)
          - Creating an INTERNAL NODE (best split found, recurse on children)
        """
        n_samples = len(y)
        n_pos     = y.sum()            # number of churn=1 samples
        n_neg     = n_samples - n_pos  # number of churn=0 samples

        # Current node impurity (before splitting)
        if self.criterion == "gini":
            node_impurity = gini_impurity(y)
        else:
            node_impurity = entropy(y)

        # --- Check stopping conditions ---
        if (
            depth >= self.max_depth                or   # 1. too deep
            n_samples < self.min_samples_split     or   # 2. too few to split
            node_impurity == 0.0                        # 3. already pure
        ):
            return self._make_leaf(y, n_samples, node_impurity)

        # --- Select features to consider at this split ---
        # Random Forest: use a random subset of features per node.
        # This is what makes trees diverse — each tree sees different features
        # at each split, so they learn different patterns.
        feature_indices = self._get_feature_indices()

        # --- Find the best split ---
        best_feat, best_thresh, best_imp = find_best_split(
            X, y, feature_indices,
            self.criterion, self.min_samples_leaf
        )

        # No valid split found → make leaf
        if best_feat is None:
            return self._make_leaf(y, n_samples, node_impurity)

        # --- Accumulate feature importance ---
        # Importance contribution of this split:
        #   impurity_reduction = (n/N) × (parent_impurity - weighted_child_impurity)
        # We accumulate across all splits where this feature was chosen.
        impurity_reduction = (n_samples / len(y)) * (node_impurity - best_imp)
        self._importance_accumulator[best_feat] += impurity_reduction

        # --- Split data ---
        left_mask  = X[:, best_feat] <= best_thresh
        right_mask = ~left_mask

        # --- Recurse ---
        left_child  = self._build(X[left_mask],  y[left_mask],  depth + 1)
        right_child = self._build(X[right_mask], y[right_mask], depth + 1)

        return Node(
            feature_index = best_feat,
            threshold     = best_thresh,
            left          = left_child,
            right         = right_child,
            n_samples     = n_samples,
            impurity      = node_impurity,
        )

    def _make_leaf(self, y: np.ndarray, n_samples: int, impurity: float) -> Node:
        """
        Create a leaf node from the samples that reach it.

        The leaf stores:
          - value: the majority class (0 or 1) → hard prediction
          - class_probs: [P(0), P(1)] → probability prediction
        """
        n     = len(y)
        n_pos = y.sum()
        n_neg = n - n_pos

        # Majority class vote
        value = 1 if n_pos >= n_neg else 0

        # Probability = fraction of each class at this leaf
        # Laplace smoothing (adding 1 to numerator, 2 to denominator)
        # prevents extreme 0% or 100% predictions from very small leaves
        prob_churn    = (n_pos + 1) / (n + 2)
        prob_no_churn = (n_neg + 1) / (n + 2)

        return Node(
            value       = value,
            class_probs = np.array([prob_no_churn, prob_churn]),
            n_samples   = n_samples,
            impurity    = impurity,
        )

    def _get_feature_indices(self) -> np.ndarray:
        """
        Select which features to consider at this node.

        - "sqrt" : randomly sample sqrt(n_features) features  ← Random Forest
        - "log2" : randomly sample log2(n_features) features
        - int    : randomly sample that many features
        - None   : use all features  ← plain bagging (less diverse)
        """
        n = self.n_features_
        if self.max_features == "sqrt":
            k = max(1, int(np.sqrt(n)))
        elif self.max_features == "log2":
            k = max(1, int(np.log2(n)))
        elif isinstance(self.max_features, int):
            k = min(self.max_features, n)
        else:
            return np.arange(n)  # use all features

        return self._rng.choice(n, size=k, replace=False)

    # ── PREDICTION ───────────────────────────────────────────────────────────

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels (0 or 1) for each row in X.

        Each sample travels down the tree from root to leaf.
        The leaf's majority class is the prediction.
        """
        return np.array([self._traverse(x, self.root) for x in X])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities for each row in X.

        Returns array of shape (n_samples, 2):
          column 0 = P(no churn), column 1 = P(churn)
        """
        return np.array([self._traverse_proba(x, self.root) for x in X])

    def _traverse(self, x: np.ndarray, node: Node) -> int:
        """
        Traverse the tree for one sample, return the leaf's class label.

        At each internal node:
          - If x[feature] <= threshold → go LEFT
          - Otherwise                  → go RIGHT
        """
        if node.is_leaf():
            return node.value

        if x[node.feature_index] <= node.threshold:
            return self._traverse(x, node.left)
        else:
            return self._traverse(x, node.right)

    def _traverse_proba(self, x: np.ndarray, node: Node) -> np.ndarray:
        """Traverse the tree for one sample, return leaf class probabilities."""
        if node.is_leaf():
            return node.class_probs

        if x[node.feature_index] <= node.threshold:
            return self._traverse_proba(x, node.left)
        else:
            return self._traverse_proba(x, node.right)

    def get_depth(self) -> int:
        """Return the actual maximum depth of the trained tree."""
        return self._get_depth(self.root)

    def _get_depth(self, node: Node) -> int:
        if node is None or node.is_leaf():
            return 0
        return 1 + max(self._get_depth(node.left), self._get_depth(node.right))

    def count_nodes(self) -> int:
        """Return total number of nodes (internal + leaf)."""
        return self._count(self.root)

    def _count(self, node: Node) -> int:
        if node is None:
            return 0
        if node.is_leaf():
            return 1
        return 1 + self._count(node.left) + self._count(node.right)

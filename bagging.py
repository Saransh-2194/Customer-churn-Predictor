# =============================================================================
# bagging.py — Bagging Ensemble (Random Forest), built from scratch
# =============================================================================
#
# WHAT IS BAGGING?
# ─────────────────
# Bagging = Bootstrap AGGregatING (Breiman, 1996).
#
# The key idea:
#   Train N decision trees, each on a different BOOTSTRAP SAMPLE of the
#   data. Combine their predictions by majority vote (classification).
#
# WHY DOES BAGGING WORK?
# ───────────────────────
# A single decision tree is a HIGH-VARIANCE model — it's very sensitive
# to the specific training data it sees. Change a few training rows and
# the tree structure can change dramatically.
#
# When we average many such trees (each trained on different data),
# their individual errors tend to CANCEL OUT because they're independent.
# The ensemble's variance = single tree variance / N_trees.
#
# Think of it like taking multiple polls instead of one: each poll has
# sampling error, but averaging many polls gives a much more accurate
# estimate.
#
# BOOTSTRAP SAMPLING:
# ────────────────────
# A bootstrap sample draws N rows FROM N available rows, WITH replacement.
# This means:
#   - Some rows appear 2 or 3 times (selected more than once)
#   - About 37% of rows are NEVER selected (out-of-bag samples)
#
# Why with replacement?
#   It ensures each tree sees a DIFFERENT dataset, creating diversity.
#   Without replacement, each tree would see (1-fraction)×N unique samples
#   which is less diverse and gives smaller performance gains.
#
# RANDOM FEATURE SUBSAMPLING (what makes it a RANDOM FOREST):
# ─────────────────────────────────────────────────────────────
# Standard Bagging: each tree uses ALL features at each split.
# Random Forest: each tree uses a random SUBSET of sqrt(n_features) features
#               at each split node.
#
# Why? Feature subsampling decorrelates the trees further. If one feature
# is very strong (e.g. tenure), plain bagging trees all split on it first
# and end up too similar. Forcing each node to consider only sqrt(n_features)
# features means different trees find different patterns.
#
# OUT-OF-BAG (OOB) EVALUATION:
# ──────────────────────────────
# Since each tree only trains on ~63% of data, the remaining ~37%
# (out-of-bag samples) can be used as a validation set FOR THAT TREE.
# Averaging OOB predictions across all trees gives a free accuracy estimate
# without needing a separate validation set.
# =============================================================================

import numpy as np
import pickle
from decision_tree import DecisionTree
from config import (
    N_TREES, MAX_SAMPLES_FRACTION, MAX_FEATURES,
    MAX_DEPTH, MIN_SAMPLES_SPLIT, MIN_SAMPLES_LEAF,
    CRITERION, RANDOM_SEED, MODEL_PATH
)


class BaggingClassifier:
    """
    Bagging ensemble of Decision Trees (Random Forest variant).

    Implements:
      - Bootstrap sampling (with replacement) per tree
      - Random feature subsampling per split (configurable via max_features)
      - Majority vote for class prediction
      - Soft probability averaging (better than hard vote)
      - Out-of-bag accuracy estimation
      - Aggregate feature importances

    Usage:
        model = BaggingClassifier(n_trees=50)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)
        oob   = model.oob_score_
    """

    def __init__(
        self,
        n_trees              : int   = N_TREES,
        max_samples_fraction : float = MAX_SAMPLES_FRACTION,
        max_features         : str | int | None = MAX_FEATURES,
        max_depth            : int   = MAX_DEPTH,
        min_samples_split    : int   = MIN_SAMPLES_SPLIT,
        min_samples_leaf     : int   = MIN_SAMPLES_LEAF,
        criterion            : str   = CRITERION,
        random_state         : int   = RANDOM_SEED,
    ):
        self.n_trees              = n_trees
        self.max_samples_fraction = max_samples_fraction
        self.max_features         = max_features
        self.max_depth            = max_depth
        self.min_samples_split    = min_samples_split
        self.min_samples_leaf     = min_samples_leaf
        self.criterion            = criterion
        self.random_state         = random_state

        self.trees_          = []         # list of trained DecisionTree objects
        self.oob_indices_    = []         # OOB sample indices per tree
        self.oob_score_      = None       # overall OOB accuracy
        self.feature_importances_ = None  # averaged across all trees
        self._rng = np.random.RandomState(random_state)

    # ── TRAINING ─────────────────────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaggingClassifier":
        """
        Train the bagging ensemble.

        For each of n_trees iterations:
          1. Draw a bootstrap sample (with replacement)
          2. Train one DecisionTree on that sample
          3. Record the OOB indices for this tree (rows NOT in the sample)

        After training all trees:
          4. Compute OOB accuracy (free cross-validation estimate)
          5. Average feature importances across all trees

        Args:
            X : training feature matrix, shape (n_samples, n_features)
            y : training labels, shape (n_samples,)

        Returns self for method chaining.
        """
        n_samples   = X.shape[0]
        n_bootstrap = int(n_samples * self.max_samples_fraction)

        self.trees_       = []
        self.oob_indices_ = []

        # OOB prediction accumulators
        # For each training sample, collect probabilities from trees
        # where that sample was OUT-OF-BAG (not in bootstrap sample)
        oob_prob_sum   = np.zeros((n_samples, 2))  # sum of OOB probability predictions
        oob_pred_count = np.zeros(n_samples)        # how many trees had this sample OOB

        print(f"[Bagging] Training {self.n_trees} trees ...")

        for i in range(self.n_trees):
            # --- STEP 1: Bootstrap sample ---
            # Sample n_bootstrap indices WITH replacement
            # Each tree sees a different random subset of training data
            bootstrap_indices = self._rng.choice(
                n_samples, size=n_bootstrap, replace=True
            )

            # OOB indices = rows NOT selected in this bootstrap sample
            # set difference: all indices minus bootstrap indices
            all_indices = set(range(n_samples))
            oob_indices = np.array(list(all_indices - set(bootstrap_indices)))

            # --- STEP 2: Build and train one tree ---
            # Each tree gets a unique random_state derived from the ensemble's seed
            # so they're reproducible but produce different feature subsets
            tree = DecisionTree(
                max_depth         = self.max_depth,
                min_samples_split = self.min_samples_split,
                min_samples_leaf  = self.min_samples_leaf,
                criterion         = self.criterion,
                max_features      = self.max_features,
                random_state      = self.random_state + i,  # unique per tree
            )
            tree.fit(X[bootstrap_indices], y[bootstrap_indices])

            self.trees_.append(tree)
            self.oob_indices_.append(oob_indices)

            # --- STEP 3: Accumulate OOB predictions ---
            # For each OOB sample, get this tree's probability prediction
            # and add it to the running sum
            if len(oob_indices) > 0:
                oob_probs = tree.predict_proba(X[oob_indices])  # shape (n_oob, 2)
                oob_prob_sum[oob_indices]   += oob_probs
                oob_pred_count[oob_indices] += 1

            # Progress indicator every 10 trees
            if (i + 1) % 10 == 0:
                print(f"[Bagging]   Tree {i+1}/{self.n_trees} done")

        # --- STEP 4: Compute OOB score ---
        # Samples that appeared in at least one OOB set
        oob_mask = oob_pred_count > 0

        if oob_mask.sum() > 0:
            # Average the OOB probability predictions across trees that had each
            # sample as OOB, then take the argmax as the predicted class
            avg_oob_probs   = oob_prob_sum[oob_mask] / oob_pred_count[oob_mask, np.newaxis]
            oob_predictions = np.argmax(avg_oob_probs, axis=1)
            self.oob_score_ = (oob_predictions == y[oob_mask]).mean()
            print(f"[Bagging] OOB accuracy: {self.oob_score_:.4f} "
                  f"(based on {oob_mask.sum()} samples)")
        else:
            self.oob_score_ = None

        # --- STEP 5: Aggregate feature importances ---
        # Average each tree's feature importances
        # Trees with max_features="sqrt" see fewer features per split,
        # so their importances are sparse — averaging smooths this out
        all_importances = np.array([
            tree.feature_importances_
            for tree in self.trees_
            if tree.feature_importances_ is not None
        ])
        if len(all_importances) > 0:
            self.feature_importances_ = all_importances.mean(axis=0)

        print(f"[Bagging] Training complete. {self.n_trees} trees built.")
        return self

    # ── PREDICTION ───────────────────────────────────────────────────────────

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities by AVERAGING probabilities from all trees.

        WHY AVERAGE PROBABILITIES INSTEAD OF HARD VOTES?
          Hard majority vote: each tree says "churn" or "no churn", we count.
          Soft probability average: each tree outputs P(churn)=0.72, we average.

          Soft averaging is MORE ACCURATE because it preserves the confidence
          of each tree's prediction. A tree that's 90% sure of "churn" should
          influence the ensemble more than one that's 51% sure.

        Returns:
            Array of shape (n_samples, 2) — columns are P(no churn), P(churn)
        """
        # Collect probability predictions from all trees: shape (n_trees, n_samples, 2)
        all_probs = np.array([tree.predict_proba(X) for tree in self.trees_])

        # Average across trees (axis 0 = tree dimension)
        return all_probs.mean(axis=0)   # shape (n_samples, 2)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels by taking the argmax of averaged probabilities.

        This is equivalent to soft majority vote.

        Returns:
            Array of shape (n_samples,) with values 0 (no churn) or 1 (churn)
        """
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)

    # ── EVALUATION ───────────────────────────────────────────────────────────

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        """Fraction of correct predictions on (X, y)."""
        return (self.predict(X) == y).mean()

    # ── PERSISTENCE ──────────────────────────────────────────────────────────

    def save(self, path: str = MODEL_PATH) -> None:
        """Save the trained model to disk using pickle."""
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"[Bagging] Model saved to {path}")

    @staticmethod
    def load(path: str = MODEL_PATH) -> "BaggingClassifier":
        """Load a previously saved model from disk."""
        with open(path, "rb") as f:
            model = pickle.load(f)
        print(f"[Bagging] Model loaded from {path}")
        return model

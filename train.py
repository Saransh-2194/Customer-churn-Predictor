# =============================================================================
# train.py — Train the model and save it to disk
# =============================================================================
# USAGE:  python train.py
#
# This script:
#   1. Loads and preprocesses the Telco dataset
#   2. Trains a single Decision Tree (baseline)
#   3. Trains the Bagging ensemble (Random Forest)
#   4. Evaluates both on the held-out test set
#   5. Saves the ensemble model to model.pkl
#   6. Saves evaluation results to results.json
#
# Run this ONCE before launching the Streamlit app.
# The app loads model.pkl — it never retrains.
# =============================================================================

import json
import time
import numpy as np
import pickle

from preprocessing import run_preprocessing
from decision_tree  import DecisionTree
from bagging        import BaggingClassifier
from evaluation     import full_report, print_report
from config         import MODEL_PATH, N_TREES, MAX_DEPTH, RANDOM_SEED

RESULTS_PATH = "results.json"


def train():
    print("=" * 55)
    print("  CUSTOMER CHURN — BAGGING ENSEMBLE TRAINER")
    print("=" * 55)

    # ------------------------------------------------------------------
    # 1. Preprocessing
    # ------------------------------------------------------------------
    print("\n[1/4] Preprocessing data...")
    t0 = time.time()
    X_train, X_test, y_train, y_test, feature_names, df_encoded = run_preprocessing(use_cache=True)
    print(f"      Done in {time.time()-t0:.1f}s")

    # ------------------------------------------------------------------
    # 2. Baseline: single Decision Tree
    # ------------------------------------------------------------------
    print("\n[2/4] Training baseline Decision Tree...")
    t1 = time.time()
    single_tree = DecisionTree(
        max_depth    = MAX_DEPTH,
        random_state = RANDOM_SEED,
        max_features = None          # single tree uses ALL features
    )
    single_tree.fit(X_train, y_train)
    single_time = time.time() - t1

    single_pred  = single_tree.predict(X_test)
    single_proba = single_tree.predict_proba(X_test)
    single_report = full_report(y_test, single_pred, single_proba)
    print(f"      Done in {single_time:.1f}s")
    print_report(single_report, "Single Decision Tree (baseline)")

    # ------------------------------------------------------------------
    # 3. Bagging Ensemble (Random Forest)
    # ------------------------------------------------------------------
    print(f"\n[3/4] Training Bagging Ensemble ({N_TREES} trees)...")
    t2 = time.time()
    ensemble = BaggingClassifier(n_trees=N_TREES, random_state=RANDOM_SEED)
    ensemble.fit(X_train, y_train)
    ensemble_time = time.time() - t2

    ensemble_pred  = ensemble.predict(X_test)
    ensemble_proba = ensemble.predict_proba(X_test)
    ensemble_report = full_report(y_test, ensemble_pred, ensemble_proba,
                                  oob_score=ensemble.oob_score_)
    print(f"      Done in {ensemble_time:.1f}s")
    print_report(ensemble_report, f"Bagging Ensemble ({N_TREES} trees)")

    # ------------------------------------------------------------------
    # 4. Save model + results
    # ------------------------------------------------------------------
    print("[4/4] Saving model and results...")

    # Save ensemble model
    ensemble.save(MODEL_PATH)

    # Save feature names alongside the model
    with open("feature_names.json", "w") as f:
        json.dump(feature_names, f)

    # Save full results for the Streamlit app
    results = {
        "single_tree"    : single_report,
        "ensemble"       : ensemble_report,
        "feature_names"  : feature_names,
        "n_trees"        : N_TREES,
        "max_depth"      : MAX_DEPTH,
        "train_size"     : int(len(y_train)),
        "test_size"      : int(len(y_test)),
        "churn_rate_train": float(y_train.mean()),
        "churn_rate_test" : float(y_test.mean()),
        "ensemble_train_time_s"  : round(ensemble_time, 2),
        "single_tree_train_time_s": round(single_time, 2),
        "feature_importances": {
            name: round(float(imp), 6)
            for name, imp in zip(feature_names, ensemble.feature_importances_)
        }
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)

    # Print comparison summary
    print("\n" + "=" * 55)
    print("  COMPARISON SUMMARY")
    print("=" * 55)
    metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    print(f"  {'Metric':15s}  {'Single Tree':>12s}  {'Ensemble':>12s}  {'Gain':>8s}")
    print(f"  {'-'*55}")
    for m in metrics:
        sv = single_report[m]
        ev = ensemble_report[m]
        gain = ev - sv
        gain_str = f"+{gain:.4f}" if gain >= 0 else f"{gain:.4f}"
        print(f"  {m:15s}  {sv:>12.4f}  {ev:>12.4f}  {gain_str:>8s}")
    print("=" * 55)
    print(f"\n  Results saved to: {RESULTS_PATH}")
    print(f"  Model saved to:   {MODEL_PATH}")


if __name__ == "__main__":
    train()

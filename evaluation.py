# =============================================================================
# evaluation.py — Classification metrics, computed from scratch
# =============================================================================
#
# PURPOSE:
#   After training, we need to understand HOW WELL the model works.
#   Accuracy alone is misleading for churn datasets because churn is
#   IMBALANCED — typically 26% churn, 74% no-churn.
#
#   A model that predicts "no churn" for EVERYONE would be 74% accurate
#   but completely useless — it catches zero churners.
#
# THE CONFUSION MATRIX:
# ──────────────────────
#   Predicted →        No Churn     Churn
#   Actual ↓
#   No Churn      True Negative   False Positive
#   Churn         False Negative  True Positive
#
# KEY METRICS:
# ─────────────
#   Precision = TP / (TP + FP)
#     "Of all customers we flagged as churners, what fraction actually churned?"
#     High precision = few false alarms (we don't waste retention budget)
#
#   Recall = TP / (TP + FN)
#     "Of all actual churners, what fraction did we catch?"
#     High recall = we don't miss many churners (fewer missed revenue losses)
#
#   F1-Score = 2 × (Precision × Recall) / (Precision + Recall)
#     Harmonic mean — penalises when either metric is very low.
#     Use when you care equally about precision and recall.
#
#   ROC AUC = Area Under the Receiver Operating Characteristic Curve
#     Measures how well the model RANKS customers by churn probability.
#     AUC = 0.5 → random guessing, AUC = 1.0 → perfect.
#     It's threshold-independent — doesn't depend on choosing 0.5.
# =============================================================================

import numpy as np


def confusion_matrix_manual(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute the 2×2 confusion matrix for binary classification.

    Returns a dict with keys: TP, TN, FP, FN
    """
    TP = int(((y_pred == 1) & (y_true == 1)).sum())
    TN = int(((y_pred == 0) & (y_true == 0)).sum())
    FP = int(((y_pred == 1) & (y_true == 0)).sum())
    FN = int(((y_pred == 0) & (y_true == 1)).sum())
    return {"TP": TP, "TN": TN, "FP": FP, "FN": FN}


def precision(cm: dict) -> float:
    """
    Precision = TP / (TP + FP)

    Answers: "When we predict churn, how often are we right?"
    Returns 0 if no positive predictions made.
    """
    denom = cm["TP"] + cm["FP"]
    return cm["TP"] / denom if denom > 0 else 0.0


def recall(cm: dict) -> float:
    """
    Recall (Sensitivity) = TP / (TP + FN)

    Answers: "Of all customers who actually churn, how many do we catch?"
    Returns 0 if there are no actual positives.
    """
    denom = cm["TP"] + cm["FN"]
    return cm["TP"] / denom if denom > 0 else 0.0


def f1_score(cm: dict) -> float:
    """
    F1-Score = 2 × Precision × Recall / (Precision + Recall)

    The harmonic mean of precision and recall.
    A score close to 1 means both precision and recall are high.
    Returns 0 if both precision and recall are 0.
    """
    p = precision(cm)
    r = recall(cm)
    denom = p + r
    return (2 * p * r / denom) if denom > 0 else 0.0


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of all predictions that are correct."""
    return (y_true == y_pred).mean()


def specificity(cm: dict) -> float:
    """
    Specificity = TN / (TN + FP)

    Answers: "Of all non-churners, how many do we correctly identify?"
    Also called True Negative Rate.
    """
    denom = cm["TN"] + cm["FP"]
    return cm["TN"] / denom if denom > 0 else 0.0


def roc_auc_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """
    Compute the Area Under the ROC Curve (AUC) from scratch.

    HOW ROC CURVES WORK:
      At each probability threshold t (from 1 to 0):
        - Predict "churn" for all customers with P(churn) >= t
        - Compute True Positive Rate (recall) = TP / (TP + FN)
        - Compute False Positive Rate = FP / (FP + TN)
        - Plot (FPR, TPR) as one point on the ROC curve

      The curve starts at (0,0) [threshold=1, nothing predicted positive]
      and ends at (1,1) [threshold=0, everything predicted positive].

    AUC IS THE AREA UNDER THIS CURVE.
      AUC = 0.5 → the curve follows the diagonal → random guessing
      AUC = 1.0 → the curve hugs the top-left corner → perfect ranking

    IMPLEMENTATION — Trapezoidal Rule:
      Sort samples by predicted probability descending.
      Walk through them, computing FPR and TPR at each threshold.
      Use the trapezoid rule to sum up the area: Σ (Δfpr × avg_tpr)

    Args:
        y_true : true labels (0 or 1)
        y_prob : predicted probabilities of class 1 (P(churn))

    Returns:
        AUC value between 0 and 1
    """
    # Sort by predicted probability descending
    # At each position, the threshold is just below this probability
    order   = np.argsort(y_prob)[::-1]
    y_true  = y_true[order]
    y_prob  = y_prob[order]

    n_pos = y_true.sum()       # total actual positives
    n_neg = len(y_true) - n_pos  # total actual negatives

    if n_pos == 0 or n_neg == 0:
        return 0.0   # AUC undefined if only one class present

    tpr_list = [0.0]  # True Positive Rate at each threshold
    fpr_list = [0.0]  # False Positive Rate at each threshold

    tp = 0
    fp = 0

    for i in range(len(y_true)):
        # For each new threshold position, accumulate TP or FP
        if y_true[i] == 1:
            tp += 1
        else:
            fp += 1

        # Record (FPR, TPR) at this threshold
        tpr_list.append(tp / n_pos)
        fpr_list.append(fp / n_neg)

    # Trapezoidal area: Σ (fpr[i] - fpr[i-1]) × (tpr[i] + tpr[i-1]) / 2
    auc = 0.0
    for i in range(1, len(fpr_list)):
        d_fpr = fpr_list[i] - fpr_list[i - 1]
        avg_tpr = (tpr_list[i] + tpr_list[i - 1]) / 2
        auc += d_fpr * avg_tpr

    return auc


def roc_curve_points(y_true: np.ndarray, y_prob: np.ndarray) -> tuple:
    """
    Compute all (FPR, TPR) points of the ROC curve.

    Returns: (fpr_array, tpr_array, thresholds_array)
    Used by the Streamlit app to plot the ROC curve.
    """
    order   = np.argsort(y_prob)[::-1]
    y_true  = y_true[order]
    y_prob  = y_prob[order]

    n_pos = y_true.sum()
    n_neg = len(y_true) - n_pos

    fpr_list    = [0.0]
    tpr_list    = [0.0]
    thresh_list = [1.0]

    tp = fp = 0
    for i in range(len(y_true)):
        if y_true[i] == 1:
            tp += 1
        else:
            fp += 1
        fpr_list.append(fp / n_neg if n_neg > 0 else 0)
        tpr_list.append(tp / n_pos if n_pos > 0 else 0)
        thresh_list.append(y_prob[i])

    return np.array(fpr_list), np.array(tpr_list), np.array(thresh_list)


def full_report(
    y_true    : np.ndarray,
    y_pred    : np.ndarray,
    y_prob    : np.ndarray,
    oob_score : float = None
) -> dict:
    """
    Compute all evaluation metrics and return as a structured dict.

    Used by train.py and the Streamlit app.
    """
    cm  = confusion_matrix_manual(y_true, y_pred)
    p   = precision(cm)
    r   = recall(cm)
    f1  = f1_score(cm)
    acc = accuracy_score(y_true, y_pred)
    sp  = specificity(cm)
    auc = roc_auc_score(y_true, y_prob[:, 1])

    report = {
        "accuracy"   : round(acc,  4),
        "precision"  : round(p,    4),
        "recall"     : round(r,    4),
        "f1_score"   : round(f1,   4),
        "specificity": round(sp,   4),
        "roc_auc"    : round(auc,  4),
        "oob_score"  : round(oob_score, 4) if oob_score is not None else None,
        "confusion_matrix": cm,
    }
    return report


def print_report(report: dict, title: str = "Evaluation Report") -> None:
    """Pretty-print the evaluation report to console."""
    print(f"\n{'='*50}")
    print(f"  {title}")
    print(f"{'='*50}")
    print(f"  Accuracy    : {report['accuracy']:.4f}  ({report['accuracy']:.1%})")
    print(f"  Precision   : {report['precision']:.4f}")
    print(f"  Recall      : {report['recall']:.4f}")
    print(f"  F1-Score    : {report['f1_score']:.4f}")
    print(f"  Specificity : {report['specificity']:.4f}")
    print(f"  ROC AUC     : {report['roc_auc']:.4f}")
    if report["oob_score"] is not None:
        print(f"  OOB Score   : {report['oob_score']:.4f}  (free cross-val estimate)")
    cm = report["confusion_matrix"]
    print(f"\n  Confusion matrix:")
    print(f"  {'':15s}  Pred No   Pred Yes")
    print(f"  {'Actual No':15s}  {cm['TN']:6d}    {cm['FP']:6d}")
    print(f"  {'Actual Yes':15s}  {cm['FN']:6d}    {cm['TP']:6d}")
    print(f"{'='*50}\n")

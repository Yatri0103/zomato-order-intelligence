"""Shared helpers for the cancellation-risk work (Stage 2, Stage 3, Part E)."""
import numpy as np

FN_COST_INR = 120.0   # cancelled order that was not flagged: wasted rider dispatch
FP_COST_INR = 15.0    # completed order that was flagged: proactive confirmation call
THRESHOLDS = np.round(np.arange(5, 96) / 100, 2)   # 0.05 .. 0.95 in steps of 0.01


def confusion_cells(y, pred):
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tn = int(((y == 0) & (pred == 0)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum()); tp = int(((y == 1) & (pred == 1)).sum())
    return tn, fp, fn, tp


def prf_by_hand(tn, fp, fn, tp):
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def cost_per_1000(y, pred):
    """Expected cost in INR per 1,000 orders = (120 FN + 15 FP) / N * 1000."""
    tn, fp, fn, tp = confusion_cells(y, pred)
    return (FN_COST_INR * fn + FP_COST_INR * fp) / len(y) * 1000


def sweep_thresholds(y, proba, thresholds=THRESHOLDS):
    """Return list of (threshold, cost per 1000) and the lowest-cost threshold (ties -> lower)."""
    costs = [(float(t), cost_per_1000(y, (proba >= t).astype(int))) for t in thresholds]
    best = min(costs, key=lambda c: (c[1], c[0]))
    return costs, best[0]

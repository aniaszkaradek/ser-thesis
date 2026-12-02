import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from src.config import UNIFIED_LABELS


def evaluate(y_true, y_pred) -> dict:
    #F1 for each of the 6 emotions separately
    per_class = f1_score(y_true, y_pred, labels=UNIFIED_LABELS, average=None, zero_division=0)

    return {
        #share of recordings predicted correctly
        "accuracy": accuracy_score(y_true, y_pred),
        #mean of the 6 per-class F1 scores: every emotion counts equally
        "f1_macro": f1_score(y_true, y_pred, labels=UNIFIED_LABELS, average="macro", zero_division=0),
        #same, but bigger classes count more
        "f1_weighted": f1_score(y_true, y_pred, labels=UNIFIED_LABELS, average="weighted", zero_division=0),
        #dict like {"angry": 0.55, "sad": 0.47, ...}
        "f1_per_class": dict(zip(UNIFIED_LABELS, np.round(per_class, 4).tolist())),
    }

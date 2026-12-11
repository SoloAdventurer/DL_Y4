"""Binary classification metrics. Pneumonia is the positive class (label 1)."""
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score


def binary_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    """Accuracy, sensitivity (recall), specificity, precision, F1 and ROC-AUC.

    y_true: 0/1 labels. y_prob: predicted probability of pneumonia.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if precision + sensitivity else 0.0
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else float("nan")

    return {
        "accuracy": float((tp + tn) / len(y_true)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision),
        "f1": float(f1),
        "auc": float(auc),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }

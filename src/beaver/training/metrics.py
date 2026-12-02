"""Classification metrics: scikit-learn's ROC AUC, as weaver uses."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def roc_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    """Binary ROC AUC; NaN when only one class is present."""
    y_true = np.asarray(y_true).astype(bool)
    if y_true.all() or not y_true.any():
        return float("nan")
    return float(roc_auc_score(y_true, score))


def rejection_at(sig_score: np.ndarray, bkg_score: np.ndarray, eff: float) -> float:
    """Background rejection 1/eps_B at signal efficiency ``eff``."""
    if len(sig_score) == 0 or len(bkg_score) == 0:
        return float("nan")
    cut = np.quantile(sig_score, 1 - eff)
    eps_b = np.mean(bkg_score >= cut)
    return float("inf") if eps_b == 0 else float(1.0 / eps_b)


def classification_metrics(
    labels: np.ndarray, probs: np.ndarray, class_names: list[str] | None = None, effs=(0.5, 0.3)
) -> dict[str, float]:
    """Accuracy, macro one-vs-rest AUC, and per-class rejection against class 0 (background).

    Rejection follows the ParT convention: score = p_sig / (p_sig + p_bkg) for signal class ``i``
    vs background class 0, computed on events of those two classes.
    """
    labels = np.asarray(labels)
    probs = np.asarray(probs, dtype=np.float64)
    k = probs.shape[1]
    names = class_names or [str(i) for i in range(k)]
    out = {"accuracy": float(np.mean(probs.argmax(1) == labels))}
    aucs = [roc_auc(labels == i, probs[:, i]) for i in range(k) if (labels == i).any()]
    out["auc"] = float(np.nanmean(aucs)) if k > 2 else roc_auc(labels == 1, probs[:, 1])
    for i in range(1, k):
        sel_s, sel_b = labels == i, labels == 0
        if not sel_s.any() or not sel_b.any():
            continue
        score = probs[:, i] / np.clip(probs[:, i] + probs[:, 0], 1e-12, None)
        for e in effs:
            out[f"rej{int(e * 100)}/{names[i]}"] = rejection_at(score[sel_s], score[sel_b], e)
    return out

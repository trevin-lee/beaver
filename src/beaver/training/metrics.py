"""Classification metrics in numpy (no sklearn dependency)."""

from __future__ import annotations

import numpy as np


def _native():
    from beaver.data.kernels import _native as native
    from beaver.data.kernels import resolve_backend

    return native if resolve_backend() == "rust" else None


def roc_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    """Binary ROC AUC via the rank-sum statistic (ties get average rank)."""
    y_true = np.asarray(y_true).astype(bool)
    native = _native()
    if native is not None:
        return float(
            native.roc_auc(
                np.ascontiguousarray(y_true), np.ascontiguousarray(score, dtype=np.float64)
            )
        )
    n_pos, n_neg = y_true.sum(), (~y_true).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    s = np.asarray(score)[order]
    ranks = np.empty(len(s), dtype=np.float64)
    # average ranks for ties
    _, first, counts = np.unique(s, return_index=True, return_counts=True)
    avg = first + (counts - 1) / 2.0 + 1.0
    ranks[order] = np.repeat(avg, counts)
    return float((ranks[y_true].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def rejection_at(sig_score: np.ndarray, bkg_score: np.ndarray, eff: float) -> float:
    """Background rejection 1/eps_B at signal efficiency ``eff``."""
    if len(sig_score) == 0 or len(bkg_score) == 0:
        return float("nan")
    native = _native()
    if native is not None:
        return float(
            native.rejection_at(
                np.ascontiguousarray(sig_score, dtype=np.float64),
                np.ascontiguousarray(bkg_score, dtype=np.float64),
                eff,
            )
        )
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

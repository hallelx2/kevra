"""Scores shared by every model in the evaluation (training-plan.md section 8).

All functions take integer class labels y (n,) and a probability matrix p (n, k) whose columns follow
`classes`. Classes a split never contains are left out of its macro-F1, so a test split without
extortion isn't scored as zero on extortion.
"""
import numpy as np
from scipy.optimize import minimize_scalar


def per_class(y, pred, k):
    rows = []
    for c in range(k):
        tp = int(((pred == c) & (y == c)).sum())
        support, predicted = int((y == c).sum()), int((pred == c).sum())
        prec = tp / predicted if predicted else None
        rec = tp / support if support else None
        f1 = 2 * prec * rec / (prec + rec) if prec and rec else (0.0 if support else None)
        rows.append({"support": support, "predicted": predicted, "precision": prec, "recall": rec, "f1": f1})
    return rows


def macro_f1(y, pred, k):
    f = [r["f1"] for r in per_class(y, pred, k) if r["support"]]
    return float(np.mean(f)) if f else None


def ece(y, p, bins=15):
    """Expected calibration error of the top answer: the gap between confidence and accuracy, by bin."""
    conf, pred = p.max(1), p.argmax(1)
    hit = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(hit[m].mean() - conf[m].mean())
    return float(total)


def brier(y, p):
    onehot = np.zeros_like(p)
    onehot[np.arange(len(y)), y] = 1
    return float(((p - onehot) ** 2).sum(1).mean())


def nll(y, p):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def temperature(y, p):
    """One temperature, fitted on validation by log loss, that softens or sharpens every answer."""
    logp = np.log(np.clip(p, 1e-12, 1))
    return float(minimize_scalar(lambda t: nll(y, scale(logp, t, logs=True)), bounds=(0.05, 20), method="bounded").x)


def scale(p, t, logs=False):
    z = (p if logs else np.log(np.clip(p, 1e-12, 1))) / t
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def group_recall(y, pred, members):
    """Recall of a group of classes taken together: a harmful email called any harmful intent counts as caught."""
    m = np.isin(y, members)
    return float(np.isin(pred[m], members).mean()) if m.any() else None


def summary(y, p, classes, harmful=()):
    k = len(classes)
    pred = p.argmax(1)
    hidx = [classes.index(h) for h in harmful if h in classes]
    return {
        "n": int(len(y)),
        "accuracy": float((pred == y).mean()) if len(y) else None,
        "macro_f1": macro_f1(y, pred, k),
        "harmful_recall": group_recall(y, pred, hidx),
        "harmless_called_harmful": (float(np.isin(pred[~np.isin(y, hidx)], hidx).mean())
                                    if (~np.isin(y, hidx)).any() else None),
        "ece": ece(y, p) if len(y) else None,
        "brier": brier(y, p) if len(y) else None,
        "nll": nll(y, p) if len(y) else None,
        "per_class": dict(zip(classes, per_class(y, pred, k))),
    }

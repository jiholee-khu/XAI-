"""Speaker-clustered bootstrap for UAR and for paired differences between conditions."""
from __future__ import annotations

import numpy as np


def _counts(y, pred, speaker, n_classes):
    """Per speaker and class: correct and total. Resampling speakers is then a weighted sum."""
    ids, s = np.unique(speaker, return_inverse=True)
    hit, tot = np.zeros((len(ids), n_classes)), np.zeros((len(ids), n_classes))
    np.add.at(hit, (s, y), pred == y)
    np.add.at(tot, (s, y), 1)
    return hit, tot


def uar(y, pred, n_classes=None) -> float:
    k = n_classes or int(y.max()) + 1
    return float(np.mean([np.mean(pred[y == c] == c) for c in range(k)]))


def bootstrap_uar(y, preds: dict[str, np.ndarray], speaker, n_boot=10_000, seed=0) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Point estimates and draws. The same speaker resamples are used for every condition, so draws are paired."""
    k = int(y.max()) + 1
    n_spk = len(np.unique(speaker))
    w = np.random.default_rng(seed).multinomial(n_spk, np.full(n_spk, 1 / n_spk), size=n_boot).astype(float)
    point, draws = {}, {}
    for name, p in preds.items():
        hit, tot = _counts(y, p, speaker, k)
        point[name] = float((hit.sum(0) / tot.sum(0)).mean())
        with np.errstate(invalid="ignore", divide="ignore"):
            draws[name] = np.nanmean((w @ hit) / (w @ tot), axis=1)
    return point, draws


def ci(d, level=0.95):
    a = (1 - level) / 2 * 100
    return float(np.percentile(d, a)), float(np.percentile(d, 100 - a))


def p_two_sided(d) -> float:
    """Bootstrap p-value for a difference of zero, with the +1 correction."""
    n = len(d)
    return min(1.0, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (n + 1))


def holm(ps) -> np.ndarray:
    ps = np.asarray(ps, float)
    order, m = np.argsort(ps), len(ps)
    adj = np.maximum.accumulate((m - np.arange(m)) * ps[order])
    out = np.empty(m)
    out[order] = np.minimum(adj, 1)
    return out

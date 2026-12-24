"""Speaker-independent classifiers on frozen features, scored under each condition."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

C_GRID = (1e-3, 1e-2, 1e-1, 1.0)


def probe(c: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000, class_weight="balanced"))


def _select(X: dict[str, np.ndarray], y, groups) -> tuple[float, int]:
    """Choose C and encoder layer on training speakers, original audio only."""
    A = X["original"]
    layers = range(A.shape[1])
    grid = C_GRID if len(layers) == 1 else (1e-3, 1e-2)
    score = np.zeros((len(grid), len(layers)))
    for tr, va in GroupKFold(3).split(A, y, groups):
        for j in layers:
            for i, c in enumerate(grid):
                p = probe(c).fit(A[tr, j], y[tr]).predict(A[va, j])
                score[i, j] += recall_score(y[va], p, average="macro")
    i, j = np.unravel_index(score.argmax(), score.shape)
    return grid[i], int(j)


def cross_validate(X: dict[str, np.ndarray], y: np.ndarray, groups: np.ndarray, folds: int = 6,
                   retrain: bool = False) -> dict[str, np.ndarray]:
    """Out-of-speaker class probabilities per condition, shape (clips, classes).

    X maps condition to (clips, layers, dims). By default the probe is trained on
    original audio and only the test audio is perturbed, which is what a masking
    explanation does. With retrain=True the probe is also trained on that same
    condition, which asks a different question: is the information still there?
    """
    from joblib import Parallel, delayed

    X = {k: (v if v.ndim == 3 else v[:, None]).astype(np.float32) for k, v in X.items()}

    def fold(tr, te):
        c, j = _select({"original": X["original"][tr]}, y[tr], groups[tr])
        base = None if retrain else probe(c).fit(X["original"][tr, j], y[tr])
        return te, {k: (base or probe(c).fit(v[tr, j], y[tr])).predict_proba(v[te, j]) for k, v in X.items()}

    P = {k: np.zeros((len(y), len(np.unique(y)))) for k in X}
    for te, out in Parallel(-1)(delayed(fold)(tr, te) for tr, te in GroupKFold(folds).split(y, y, groups)):
        for k, p in out.items():
            P[k][te] = p
    return P

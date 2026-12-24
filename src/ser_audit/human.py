"""Voice-only listener responses that ship with CREMA-D (about 10 listeners per clip)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import DATA, EMOTIONS

_CODE = {"N": "neutral", "H": "happy", "S": "sad", "A": "angry", "F": "fearful", "D": "disgust"}


def voice_responses(clips: list[str]) -> list[np.ndarray]:
    """For every clip, the class index each listener picked when they heard the audio alone."""
    r = pd.read_csv(DATA / "crema-d" / "finishedResponses.csv", low_memory=False)
    r = r[(r.queryType == 1) & r.respEmo.isin(list(_CODE))]
    by_clip = r.respEmo.map(lambda c: EMOTIONS.index(_CODE[c])).groupby(r.clipName).apply(lambda s: s.values)
    return [by_clip[c] for c in clips]


def vote_share(responses: list[np.ndarray]) -> np.ndarray:
    return np.stack([np.bincount(r, minlength=6) / len(r) for r in responses])


def split_halves(responses: list[np.ndarray], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    a, b = [], []
    for r in responses:
        r = rng.permutation(r)
        a.append(r[: len(r) // 2])
        b.append(r[len(r) // 2:])
    return vote_share(a), vote_share(b)


def residualise(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Remove the mean response to each intended emotion. What is left is clip-level disagreement with it."""
    R = P.copy()
    for c in np.unique(y):
        R[y == c] -= P[y == c].mean(0)
    return R


def corr(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.corrcoef((A - A.mean(0)).ravel(), (B - B.mean(0)).ravel())[0, 1])


def reliability(responses, y=None, n=50, seed=0) -> float:
    """Split-half reliability of the vote shares, Spearman-Brown corrected to the full panel."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        a, b = split_halves(responses, rng)
        if y is not None:
            a, b = residualise(a, y), residualise(b, y)
        r = corr(a, b)
        out.append(2 * r / (1 + r))
    return float(np.mean(out))

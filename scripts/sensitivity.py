"""Does the side-effect estimate depend on how the control was built? RAVDESS, eGeMAPS probe.

Two analyst choices are varied: the cutoff of the loudness contour that gets
restored or removed, and the classifier.
"""
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import hilbert
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ser_audit import perturb, stats
from ser_audit.features import _egemaps_chunk, egemaps, perturbed
from ser_audit.probes import cross_validate


def variant(waves, cutoff, kind):
    warnings.simplefilter("ignore")
    out = []
    for w in waves:
        x = w.astype(np.float64)
        env = lambda s: perturb.slow_envelope(s, cutoff)
        if kind == "restored":
            y = x / np.maximum(np.abs(hilbert(x)), 1e-6) * env(x)
        else:
            y = x
            for _ in range(perturb.SMOOTH_PASSES):
                y = y / env(y)
        out.append(np.clip(perturb.match_rms(y, x), -1, 1).astype(np.float32))
    return _egemaps_chunk(out).fillna(0.0)


df, waves = perturbed("ravdess", "original")
y, spk = df["y"].values, df["speaker"].values
X = {c: egemaps("ravdess", c).values for c in ("original", "energy_hilbert")}
chunks = [waves[i: i + 48] for i in range(0, len(waves), 48)]
for cutoff in (8, 16, 32):
    for kind in ("restored", "smooth"):
        X[f"{kind} {cutoff} Hz"] = pd.concat(Parallel(-1)(delayed(variant)(c, cutoff, kind) for c in chunks)).values


def svm(X):
    """Fixed hyperparameters: this is a check on the classifier family, not a tuned model."""
    pred = {k: np.zeros(len(y), int) for k in X}
    for tr, te in GroupKFold(6).split(y, y, spk):
        m = make_pipeline(StandardScaler(), SVC(C=1.0, class_weight="balanced")).fit(X["original"][tr], y[tr])
        for k in X:
            pred[k][te] = m.predict(X[k][te])
    return pred


rows = []
for clf, preds in (("logistic regression", {k: p.argmax(1) for k, p in cross_validate(X, y, spk).items()}), ("RBF SVM", svm(X))):
    point, draws = stats.bootstrap_uar(y, preds, spk)
    for k in X:
        lo, hi = stats.ci(draws["original"] - draws[k])
        rows.append(dict(classifier=clf, condition=k, uar=point[k], drop=point["original"] - point[k], lo=lo, hi=hi,
                         share_of_hilbert_drop=(point["original"] - point[k]) / (point["original"] - point["energy_hilbert"])))
T = pd.DataFrame(rows)
T.to_csv("results/study1_sensitivity.csv", index=False, float_format="%.4f")
print(T.round(3).to_string(index=False))

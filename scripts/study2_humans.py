"""Study 2. Do listeners and models lean on the same acoustic cues?

usage: python scripts/study2_humans.py <model> [<model> ...]

Tests the claim made in the first version of this project ("humans rely on pitch,
the model relies on energy") on the same 7,442 CREMA-D clips for both. Cue use is
the cross-validated variance in responses that a cue group explains on its own
("alone") and over and above every other group ("unique").
"""
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ser_audit import human, stats
from ser_audit.data import INDEX
from ser_audit.features import egemaps, feature_group, ssl_embeddings
from ser_audit.probes import cross_validate

df = INDEX["crema"]()
y, spk = df["y"].values, df["speaker"].values
cues = egemaps("crema", "original")
group = np.array([feature_group(n) for n in cues.columns])
GROUPS = ["pitch", "loudness", "voice quality", "spectrum", "timing"]

resp = human.voice_responses(list(df["clip"]))
votes = human.vote_share(resp)
targets = {"listeners": votes}
for m in sys.argv[1:]:
    X = cues.values if m == "egemaps" else ssl_embeddings("crema", "original", m)
    targets[m] = cross_validate({"original": X}, y, spk)["original"]
np.savez_compressed("results/study2_responses.npz", y=y, speaker=spk.astype(str), clip=np.array(list(df["clip"]), str),
                    **{k: v.astype(np.float16) for k, v in targets.items()})

ids, s = np.unique(spk, return_inverse=True)
W = np.random.default_rng(0).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=5000).astype(float)


def sse_by_speaker(cols, T):
    """Out-of-speaker squared error of a ridge fit, summed per speaker. cols=None is the mean-only model."""
    err = np.zeros(len(T))
    for tr, te in GroupKFold(6).split(T, T, spk):
        if cols is None:
            pred = T[tr].mean(0)
        else:
            Z = cues.values[:, cols]
            pred = make_pipeline(StandardScaler(), RidgeCV(np.logspace(0, 4, 9))).fit(Z[tr], T[tr]).predict(Z[te])
        err[te] = ((T[te] - pred) ** 2).sum(1)
    return np.bincount(s, err)


rows, uniq = [], {}
for name, T in targets.items():
    null, full = sse_by_speaker(None, T), sse_by_speaker(np.ones(len(group), bool), T)
    r2 = lambda e, w=None: 1 - e.sum() / null.sum() if w is None else 1 - (w @ e) / (w @ null)
    lo, hi = stats.ci(r2(full, W))
    rows.append(dict(responder=name, group="all", kind="full", r2=r2(full), lo=lo, hi=hi))
    for g in GROUPS:
        only, without = sse_by_speaker(group == g, T), sse_by_speaker(group != g, T)
        lo, hi = stats.ci(r2(only, W))
        rows.append(dict(responder=name, group=g, kind="alone", r2=r2(only), lo=lo, hi=hi))
        u = r2(full, W) - r2(without, W)
        uniq[name, g] = u
        lo, hi = stats.ci(u)
        rows.append(dict(responder=name, group=g, kind="unique", r2=r2(full) - r2(without), lo=lo, hi=hi))
        uniq[name, g, "alone"] = r2(only, W)
R = pd.DataFrame(rows)
R.to_csv("results/study2_cue_use.csv", index=False, float_format="%.5f")

rows = []
for name in targets:
    for kind, key in (("alone", ("alone",)), ("unique", ())):
        d = uniq[(name, "pitch", *key)] - uniq[(name, "loudness", *key)]
        lo, hi = stats.ci(d)
        rows.append(dict(responder=name, kind=kind, pitch_minus_loudness=float(np.mean(d)), lo=lo, hi=hi, p=stats.p_two_sided(d)))
pd.DataFrame(rows).to_csv("results/study2_pitch_vs_loudness.csv", index=False, float_format="%.5f")

rel, rel_w = human.reliability(resp), human.reliability(resp, y)
hum = np.array([(r == c).mean() for r, c in zip(resp, y)])
rows = [dict(responder="listeners", uar=float(np.mean([hum[y == c].mean() for c in range(6)])),
             majority_uar=stats.uar(y, votes.argmax(1)), r=rel, r_within=rel_w, r_corrected=1.0, r_within_corrected=1.0)]
for name, T in targets.items():
    if name != "listeners":
        r, rw = human.corr(T, votes), human.corr(human.residualise(T, y), human.residualise(votes, y))
        rows.append(dict(responder=name, uar=stats.uar(y, T.argmax(1)), majority_uar=np.nan, r=r, r_within=rw,
                         r_corrected=r / rel**0.5, r_within_corrected=rw / rel_w**0.5))
A = pd.DataFrame(rows)
A.to_csv("results/study2_alignment.csv", index=False, float_format="%.4f")
print(R.pivot(index=["kind", "group"], columns="responder", values="r2")[list(targets)].round(3).to_string())
print(pd.read_csv("results/study2_pitch_vs_loudness.csv").round(4).to_string(index=False))
print(A.round(3).to_string(index=False))

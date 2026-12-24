"""Study 3. Which modality does a text-audio fusion model follow, and does its attention explain it?

usage: python scripts/study3_conflict.py   (after scripts/meld_features.py)

  removal    How much does "audio importance" depend on how the audio is removed?
  conflict   Pair the text of one clip with the audio of another. Which label wins?
             Same-label swaps measure how much the act of swapping hurts on its own.
  attention  Does attention track pitch and loudness more than chance, and more than an
             untrained head does? Do the attended frames matter for the prediction?

Everything is averaged over training seeds and resampled by dialogue.
"""
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from ser_audit import fusion as F
from ser_audit import stats
from ser_audit.data import CACHE

SEEDS, DRAWS, K = range(5), 5, 4
z = np.load(CACHE / "meld" / "features.npz")
cut = lambda x, n: np.split(x, np.cumsum(n)[:-1])
A, T = cut(z["audio"].astype(np.float32), z["audio_n"]), cut(z["text"].astype(np.float32), z["text_n"])
RMS, F0 = cut(z["rms"], z["audio_n"]), cut(z["f0"], z["audio_n"])
y, split, dlg = z["y"], z["split"], z["dialogue"]
ix = {s: np.where(split == s)[0] for s in ("train", "dev", "test")}
take = lambda L, i: [L[k] for k in i]
te, yt, dt = ix["test"], y[ix["test"]], dlg[ix["test"]]
Tt, At = take(T, te), take(A, te)
mean_a, mean_t = z["audio"][np.isin(np.repeat(split, z["audio_n"]), ["train"])].mean(0, dtype=np.float64), z["text"][np.isin(np.repeat(split, z["text_n"]), ["train"])].mean(0, dtype=np.float64)
const = lambda v, L: [np.tile(v.astype(np.float32), (len(s), 1)) for s in L]

preds = {}       # name -> list of prediction vectors (seeds x draws)
swaps = {"conflict": [], "same label": []}
attn_rows, del_rows = [], []


def within(a, b):
    """Rank correlation inside one clip."""
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 8 or np.ptp(b[ok]) == 0:
        return np.nan
    return np.corrcoef(rankdata(a[ok]), rankdata(b[ok]))[0, 1]


for seed in SEEDS:
    rng = np.random.default_rng(seed)
    data = lambda t, a: (take(t, ix["train"]), take(a, ix["train"]), y[ix["train"]], take(t, ix["dev"]), take(a, ix["dev"]), y[ix["dev"]])
    model, dev = F.fit(*data(T, A), seed=seed)
    text_only, _ = F.fit(*data(T, const(mean_a, A)), seed=seed)
    audio_only, _ = F.fit(*data(const(mean_t, T), A), seed=seed)
    print(f"seed {seed}: dev UAR {dev:.3f}", flush=True)
    hat = lambda m, t, a: F.predict(m, t, a).argmax(1)
    add = lambda name, p: preds.setdefault(name, []).append(p)

    base = hat(model, Tt, At)
    add("fusion", base)
    add("text only, retrained", hat(text_only, Tt, const(mean_a, At)))
    add("audio only, retrained", hat(audio_only, const(mean_t, Tt), At))
    add("audio removed: silence", hat(model, Tt, [z["silence"][: len(a)].astype(np.float32) for a in At]))
    add("audio removed: zero vector", hat(model, Tt, const(0 * mean_a, At)))
    add("audio removed: mean vector", hat(model, Tt, const(mean_a, At)))
    add("text removed: mask tokens", hat(model, [z["masked_text"]] * len(te), At))
    add("text removed: zero vector", hat(model, const(0 * mean_t, Tt), At))
    add("text removed: mean vector", hat(model, const(mean_t, Tt), At))
    for _ in range(DRAWS):
        add("audio removed: random clip", hat(model, Tt, take(At, rng.permutation(len(te)))))
        add("text removed: random clip", hat(model, take(Tt, rng.permutation(len(te))), At))
        for kind in swaps:
            j = F.swap_partners(yt, rng, kind == "conflict")
            swaps[kind].append((hat(model, Tt, take(At, j)), yt[j]))

    torch.manual_seed(1000 + seed)
    untrained = F.CrossAttentionFusion(T[0].shape[1], A[0].shape[1], K)
    P, W = F.predict(model, Tt, At, attention=True)
    _, W0 = F.predict(untrained, Tt, At, attention=True)
    for i, k in enumerate(te):
        f0, loud = F0[k], RMS[k]
        cues = {"loudness": loud, "pitch": f0, "pitch change": np.abs(np.gradient(f0)) if len(f0) > 2 else f0}
        shift = rng.integers(1, len(loud)) if len(loud) > 1 else 0
        for cue, v in cues.items():
            attn_rows.append((seed, dt[i], cue, within(W[i], v), within(W0[i], v), within(np.roll(W[i], shift), v)))

    # Deletion test: drop a fifth of the frames and see how far the predicted class probability moves.
    c = P.argmax(1)
    for how in ("most attended", "least attended", "random", "loudest"):
        kept = []
        for i, k in enumerate(te):
            n = len(At[i])
            m = max(1, n // 5) if n > 4 else 0
            s = {"most attended": -W[i], "least attended": W[i], "random": rng.random(n), "loudest": -RMS[k]}[how]
            kept.append(At[i][np.sort(np.argsort(s, kind="stable")[m:])])
        d = P[np.arange(len(c)), c] - F.predict(model, Tt, kept)[np.arange(len(c)), c]
        del_rows += [(seed, g, how, abs(v), v) for g, v in zip(dt, d)]

# ------------------------------------------------------------ summaries
ids, g = np.unique(dt, return_inverse=True)
B = np.random.default_rng(0).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=5000).astype(float)


def ratio(num, den):
    """Bootstrap draws and point value of a ratio of clip-level sums."""
    n, d = np.bincount(g, num, len(ids)), np.bincount(g, den, len(ids))
    return n.sum() / d.sum(), (B @ n) / (B @ d)


def uar_draws(name):
    hit = np.mean([p == yt for p in preds[name]], 0)
    parts = [ratio(hit * (yt == c), (yt == c).astype(float)) for c in range(K)]
    return np.mean([p[0] for p in parts]), np.mean([p[1] for p in parts], 0)


rows, full = [], uar_draws("fusion")
for name in preds:
    pt, dr = uar_draws(name)
    lo, hi = stats.ci(dr)
    dlo, dhi = stats.ci(full[1] - dr)
    rows.append(dict(condition=name, uar=pt, lo=lo, hi=hi, drop=full[0] - pt, drop_lo=dlo, drop_hi=dhi))
R = pd.DataFrame(rows)
R.to_csv("results/study3_removal.csv", index=False, float_format="%.4f")

rows = []
conf = swaps["conflict"]
one = np.ones(len(yt))
ft = np.mean([p == yt for p, _ in conf], 0)
fa = np.mean([p == ya for p, ya in conf], 0)
keep = np.mean([p == yt for p, _ in swaps["same label"]], 0)
orig = np.mean([p == yt for p in preds["fusion"]], 0)
for name, (pt, dr) in {
    "original pairs: correct": ratio(orig, one), "same-label swap: correct": ratio(keep, one),
    "conflict: follows text": ratio(ft, one), "conflict: follows audio": ratio(fa, one),
    "conflict: follows neither": ratio(1 - ft - fa, one), "text share of followed": ratio(ft, ft + fa),
    **{f"text share, text says {c}": ratio(ft * (yt == i), (ft + fa) * (yt == i)) for i, c in enumerate(["neutral", "joy", "sadness", "anger"])},
}.items():
    lo, hi = stats.ci(dr)
    rows.append(dict(measure=name, value=pt, lo=lo, hi=hi))
S = pd.DataFrame(rows)
S.to_csv("results/study3_conflict.csv", index=False, float_format="%.4f")


def cluster_mean(df, col):
    v = df.dropna(subset=[col]).groupby("dialogue")[col].agg(["sum", "count"]).reindex(ids).fillna(0)
    return v["sum"].sum() / v["count"].sum(), (B @ v["sum"].values) / np.maximum(B @ v["count"].values, 1)


at = pd.DataFrame(attn_rows, columns=["seed", "dialogue", "cue", "trained", "untrained", "shifted"])
rows = []
for cue, d in at.groupby("cue", sort=False):
    m = {k: cluster_mean(d, k) for k in ("trained", "untrained", "shifted")}
    for k, (pt, dr) in m.items():
        lo, hi = stats.ci(dr)
        rows.append(dict(cue=cue, attention=k, rho=pt, lo=lo, hi=hi, p_vs_trained=np.nan if k == "trained" else stats.p_two_sided(m["trained"][1] - dr)))
C = pd.DataFrame(rows)
C.to_csv("results/study3_attention.csv", index=False, float_format="%.5f")

dl = pd.DataFrame(del_rows, columns=["seed", "dialogue", "removed", "abs_change", "change"])
ref = cluster_mean(dl[dl.removed == "random"], "abs_change")
rows = []
for how, d in dl.groupby("removed", sort=False):
    pt, dr = cluster_mean(d, "abs_change")
    lo, hi = stats.ci(dr)
    rows.append(dict(removed=how, abs_change=pt, lo=lo, hi=hi, signed_change=cluster_mean(d, "change")[0],
                     p_vs_random=np.nan if how == "random" else stats.p_two_sided(dr - ref[1])))
D = pd.DataFrame(rows)
D.to_csv("results/study3_deletion.csv", index=False, float_format="%.5f")
print(f"test clips {len(yt)}, dialogues {len(ids)}, chance {1 / K}")
for t in (R, S, C, D):
    print(t.round(4).to_string(index=False), "\n")

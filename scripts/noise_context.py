"""Context for scripts/noise_check.py: how noisy the corpora are, and one exploratory comparison.

Written after the results of noise_check.py were seen. Nothing here is a test of its hypothesis.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ser_audit.features import perturbed
from ser_audit.perturb import loudness_contour_db, speech_weight
from ser_audit.stats import bootstrap_uar, ci, holm, p_two_sided


def describe(x):
    c = loudness_contour_db(x)
    return np.percentile(c, 5) - np.percentile(c, 95), np.mean(speech_weight(x.astype(np.float64)) < 0.5)


rows = []
for d in ("ravdess", "crema5"):
    _, waves = perturbed(d, "original")
    floor, pause = np.array(Parallel(-1, batch_size=32)(delayed(describe)(x) for x in waves)).T
    rows.append(dict(dataset=d, floor_db=np.median(floor), pause_share=pause.mean()))
F = pd.DataFrame(rows)
F.to_csv("results/noise_floor.csv", index=False, float_format="%.4f")
print(F.round(2).to_string(index=False))

# Does energy stay ahead of pitch when the energy mask leaves pauses alone?
rows = []
for d in ("ravdess", "crema5"):
    for m in ("egemaps", "wav2vec2", "hubert", "wavlm"):
        z, n = np.load(f"results/study1_proba_{d}_{m}.npz"), np.load(f"results/noise_pred_{d}_{m}.npz")
        assert (z["original"].argmax(1) == n["original"]).mean() > 0.999
        preds = {k: z[k].argmax(1) for k in ("original", "pitch_psola", "pitch_psola_sham")} | {"flat": n["speech_flattened"]}
        pt, dr = bootstrap_uar(z["y"], preds, z["speaker"])
        g = lambda u: (u["original"] - u["flat"]) - (u["pitch_psola_sham"] - u["pitch_psola"])
        lo, hi = ci(g(dr))
        rows.append(dict(dataset=d, model=m, energy_minus_pitch=g(pt), lo=lo, hi=hi, p=p_two_sided(g(dr))))
G = pd.DataFrame(rows)
G["p_holm"] = holm(G.p)
G.to_csv("results/noise_energy_vs_pitch.csv", index=False, float_format="%.5f")
print(G.round(4).to_string(index=False))

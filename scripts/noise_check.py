"""Follow-up to Study 1. Does raised background noise explain the drop under the smooth energy mask?

usage: python scripts/noise_check.py <model> [<model> ...]

Study 1 left two things open. The smooth energy mask hurts wav2vec 2.0 and HuBERT far
more on CREMA-D than on RAVDESS, and CREMA-D is the corpus where energy stays ahead of
pitch. CREMA-D pauses are also about 13 dB noisier relative to speech.

Hypothesis: the mask lifts noisy pauses to the level of speech, and that noise, not the
lost loudness contour of speech, causes most of the extra drop.

Predictions and tests, written before any of the new conditions were run on a model:
  H1  On CREMA-D, lifting the pauses alone costs more UAR than flattening the speech alone,
      for wav2vec 2.0 and HuBERT.               drop(pauses_raised) - drop(speech_flattened) > 0
  H2  Adding CREMA-D-like noise to RAVDESS makes the smooth mask more harmful there.
                                                drop(noisy) - drop(clean) > 0
      In the noisy arm the probe is trained on noisy clips, as a CREMA-D probe is.
If H1 fails the mask acts through speech. If H2 fails noise does not explain the corpus gap.
The other models and H1 on RAVDESS are reported for context. Holm correction covers all tests here.
"""
import sys

import numpy as np
import pandas as pd

from ser_audit.data import INDEX
from ser_audit.features import egemaps, ssl_embeddings
from ser_audit.probes import cross_validate
from ser_audit.stats import bootstrap_uar, ci, holm, p_two_sided

load = lambda d, m, c: egemaps(d, c).values if m == "egemaps" else ssl_embeddings(d, c, m)
U, T = [], []
for dataset in ("ravdess", "crema5"):
    df = INDEX[dataset]()
    y, spk = df["y"].values, df["speaker"].values
    for model in sys.argv[1:]:
        names = ("original", "energy_smooth", "pauses_raised", "speech_flattened")
        P = cross_validate({c: load(dataset, model, c) for c in names}, y, spk)
        if dataset == "ravdess":
            N = cross_validate({"original": load(dataset, model, "noisy"), "smooth": load(dataset, model, "noisy_energy_smooth")}, y, spk)
            P |= {"noisy": N["original"], "noisy_energy_smooth": N["smooth"]}
        np.savez_compressed(f"results/noise_pred_{dataset}_{model}.npz", **{k: p.argmax(1).astype(np.int8) for k, p in P.items()})
        point, draws = bootstrap_uar(y, {k: p.argmax(1) for k, p in P.items()}, spk)
        base = lambda c: "noisy" if c.startswith("noisy") else "original"
        for c in P:
            lo, hi = ci(draws[base(c)] - draws[c])
            U.append(dict(dataset=dataset, model=model, condition=c, uar=point[c], drop=point[base(c)] - point[c], lo=lo, hi=hi))
        tests = {"H1": lambda u: u["speech_flattened"] - u["pauses_raised"]}
        if dataset == "ravdess":
            tests["H2"] = lambda u: (u["noisy"] - u["noisy_energy_smooth"]) - (u["original"] - u["energy_smooth"])
        for name, f in tests.items():
            lo, hi = ci(f(draws))
            T.append(dict(test=name, dataset=dataset, model=model, diff=f(point), lo=lo, hi=hi, p=p_two_sided(f(draws))))

U, T = pd.DataFrame(U), pd.DataFrame(T).sort_values(["test", "dataset"], kind="stable")
T["p_holm"] = holm(T.p)
U.to_csv("results/noise_uar.csv", index=False, float_format="%.4f")
T.to_csv("results/noise_tests.csv", index=False, float_format="%.5f")
print(U.pivot_table(index=["dataset", "model"], columns="condition", values="uar", sort=False).round(3).to_string())
print(U.pivot_table(index=["dataset", "model"], columns="condition", values="drop", sort=False).round(3).to_string())
print(T.round(4).to_string(index=False))

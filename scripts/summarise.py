"""Collect Study 1 across datasets and models. Holm correction runs over every contrast in the table."""
from pathlib import Path

import numpy as np
import pandas as pd

from ser_audit.stats import bootstrap_uar, ci, holm, p_two_sided

R = Path("results")
read = lambda pat: pd.concat([pd.read_csv(f) for f in sorted(R.glob(pat))], ignore_index=True)
C, U, T = read("study1_contrasts_*.csv"), read("study1_uar_*.csv"), read("study1_retrained_*.csv")
C["p_holm"] = holm(C.p)
C.to_csv(R / "summary_contrasts.csv", index=False, float_format="%.5f")

key = ["dataset", "model"]
u = U.pivot(index=key, columns="condition", values="uar")
r = T.pivot(index=key, columns="condition", values="uar")
c = C.pivot(index=key, columns="contrast", values="diff")
S = pd.DataFrame({
    "uar": u["original"],
    "energy_total": u["original"] - u["energy_hilbert"], "energy_side_effect": c["energy, side effect"],
    "energy_cue": c["energy, cue specific"], "energy_smooth_mask": u["original"] - u["energy_smooth"],
    "pitch_total": u["original"] - u["pitch_psola"], "pitch_side_effect": c["pitch, side effect"], "pitch_cue": c["pitch, cue specific"],
    "retrained_on_hilbert": r["energy_hilbert"], "retrained_on_flat_pitch": r["pitch_psola"],
})
S.insert(3, "side_effect_share", S.energy_side_effect / S.energy_total)
S.to_csv(R / "summary_study1.csv", float_format="%.4f")
print(S.round(3).T.to_string())

# Is energy more important than pitch? Asked three times: from the total drops, from the cue-specific parts,
# and with the smooth energy mask (a pure gain, so there is no processing to control for) against flat pitch.
# Added after the contrasts above were seen, so treat it as exploratory.
rows = []
for f in sorted(R.glob("study1_proba_*.npz")):
    dataset, model = f.stem.removeprefix("study1_proba_").split("_")
    z = np.load(f)
    preds = {k: z[k].argmax(1) for k in ("original", "energy_hilbert", "energy_hilbert_restored", "energy_smooth", "pitch_psola", "pitch_psola_sham")}
    pt, dr = bootstrap_uar(z["y"], preds, z["speaker"])
    for kind, g in (("total", lambda u: u["pitch_psola"] - u["energy_hilbert"]),
                    ("cue specific", lambda u: (u["energy_hilbert_restored"] - u["energy_hilbert"]) - (u["pitch_psola_sham"] - u["pitch_psola"])),
                    ("smooth mask", lambda u: (u["original"] - u["energy_smooth"]) - (u["pitch_psola_sham"] - u["pitch_psola"]))):
        lo, hi = ci(g(dr))
        rows.append(dict(dataset=dataset, model=model, kind=kind, energy_minus_pitch=g(pt), lo=lo, hi=hi, p=p_two_sided(g(dr))))
G = pd.DataFrame(rows)
G["p_holm"] = holm(G.p)
G.to_csv(R / "summary_energy_vs_pitch.csv", index=False, float_format="%.5f")
print(G.round(4).to_string(index=False))
print("largest Holm-adjusted p per contrast:", C.groupby("contrast").p_holm.max().round(4).to_dict())

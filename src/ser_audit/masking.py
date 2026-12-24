"""Study 1 analysis, shared by frozen probes and fine-tuned models.

Contrasts (UAR, speaker-clustered bootstrap). Written after a small pilot with eGeMAPS on RAVDESS, before the full runs:
  side effect     original - control                same processing, cue left in place
  cue specific    control - mask                    the part that can be credited to the cue
  hilbert excess  energy_smooth - energy_hilbert    equal mask strength, different side effects
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import stats
from .perturb import CONDITIONS

CONTRASTS = {
    "pitch, side effect": ("original", "pitch_psola_sham"),
    "pitch, cue specific": ("pitch_psola_sham", "pitch_psola"),
    "pitch (WORLD), side effect": ("original", "pitch_world_sham"),
    "pitch (WORLD), cue specific": ("pitch_world_sham", "pitch_world"),
    "energy, side effect": ("original", "energy_hilbert_restored"),
    "energy, cue specific": ("energy_hilbert_restored", "energy_hilbert"),
    "energy, hilbert excess": ("energy_smooth", "energy_hilbert"),
}


def analyse(P: dict[str, np.ndarray], y, speaker, **ids) -> tuple[pd.DataFrame, pd.DataFrame]:
    """UAR per condition and the contrasts above, from class probabilities per condition."""
    preds = {k: p.argmax(1) for k, p in P.items()}
    point, draws = stats.bootstrap_uar(y, preds, speaker)
    rows = []
    for c in [c for c in CONDITIONS if c in P]:
        lo, hi = stats.ci(draws[c])
        dlo, dhi = stats.ci(draws["original"] - draws[c])
        rows.append(dict(**ids, condition=c, uar=point[c], lo=lo, hi=hi, drop=point["original"] - point[c],
                         drop_lo=dlo, drop_hi=dhi, flip_rate=float(np.mean(preds[c] != preds["original"]))))
    contrasts = []
    for name, (a, b) in CONTRASTS.items():
        if a not in P or b not in P:
            continue
        d = draws[a] - draws[b]
        lo, hi = stats.ci(d)
        contrasts.append(dict(**ids, contrast=name, diff=point[a] - point[b], lo=lo, hi=hi, p=stats.p_two_sided(d)))
    return pd.DataFrame(rows), pd.DataFrame(contrasts)


def save(P, y, speaker, dataset: str, model: str, out="results") -> tuple[pd.DataFrame, pd.DataFrame]:
    R, C = analyse(P, y, speaker, dataset=dataset, model=model)
    np.savez_compressed(f"{out}/study1_proba_{dataset}_{model}.npz", y=y, speaker=np.array(list(speaker), str),
                        **{k: p.astype(np.float16) for k, p in P.items()})
    R.to_csv(f"{out}/study1_uar_{dataset}_{model}.csv", index=False, float_format="%.4f")
    C.to_csv(f"{out}/study1_contrasts_{dataset}_{model}.csv", index=False, float_format="%.5f")
    return R, C

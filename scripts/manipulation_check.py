"""What does each mask actually change? usage: python scripts/manipulation_check.py <dataset>

Displacement is the mean absolute change of each eGeMAPS functional in units of
its standard deviation across original clips, averaged within a cue group.
"""
import sys

import numpy as np
import pandas as pd

from ser_audit.features import egemaps, feature_group, perturbed
from ser_audit.perturb import CONDITIONS, loudness_contour_db

dataset = sys.argv[1]
base = egemaps(dataset, "original")
groups = np.array([feature_group(n) for n in base.columns])
_, orig = perturbed(dataset, "original")
speech = [(c := loudness_contour_db(x)) > c.max() - 25 for x in orig]

rows = []
for cond in CONDITIONS:
    z = ((egemaps(dataset, cond) - base).abs() / base.std()).mean()
    _, waves = perturbed(dataset, cond)
    f0 = egemaps(dataset, cond)["F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2"].median()
    rows.append(dict(condition=cond, f0_range_semitones=f0,
                     loudness_sd_db=np.mean([loudness_contour_db(w)[m].std() for w, m in zip(waves, speech)]),
                     **{f"shift_{g}": z[groups == g].mean() for g in dict.fromkeys(groups)}))
T = pd.DataFrame(rows)
T.to_csv(f"results/manipulation_{dataset}.csv", index=False, float_format="%.4f")
print(T.round(2).to_string(index=False))

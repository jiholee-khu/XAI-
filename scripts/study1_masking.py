"""Study 1. What does an accuracy drop under cue masking measure?

usage: python scripts/study1_masking.py <dataset> <model>
"""
import sys

from ser_audit import masking
from ser_audit.data import CACHE, INDEX
from ser_audit.features import egemaps, ssl_embeddings
from ser_audit.perturb import CONDITIONS
from ser_audit.probes import cross_validate

dataset, model = sys.argv[1:3]
df = INDEX[dataset]()
y, spk = df["y"].values, df["speaker"].values
# Frozen encoders are only run on the conditions that were extracted with scripts/extract.py.
ready = [c for c in CONDITIONS if model == "egemaps" or (CACHE / dataset / model / f"{c}.npy").exists()]
X = {c: egemaps(dataset, c).values if model == "egemaps" else ssl_embeddings(dataset, c, model) for c in ready}

R, C = masking.save(cross_validate(X, y, spk), y, spk, dataset, model)
T, _ = masking.analyse(cross_validate(X, y, spk, retrain=True), y, spk, dataset=dataset, model=model)
T.to_csv(f"results/study1_retrained_{dataset}_{model}.csv", index=False, float_format="%.4f")

print(f"\n{dataset} {model}: {len(df)} clips, {len(set(spk))} speakers, chance {1 / len(set(y)):.3f}")
print(R.set_index("condition")[["uar", "lo", "hi", "drop", "flip_rate"]].assign(uar_retrained=T.uar.values).round(3).to_string())
print(C[["contrast", "diff", "lo", "hi", "p"]].round(3).to_string(index=False))

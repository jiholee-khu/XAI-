"""Perturb a dataset and extract features: python scripts/extract.py ravdess egemaps [condition ...]"""
import sys
import time

from ser_audit.features import egemaps, ssl_embeddings
from ser_audit.perturb import CONDITIONS

dataset, model, *conds = sys.argv[1:]
for cond in conds or CONDITIONS:
    t = time.time()
    x = egemaps(dataset, cond) if model == "egemaps" else ssl_embeddings(dataset, cond, model)
    print(f"{dataset} {model} {cond}: {x.shape} in {time.time() - t:.0f}s", flush=True)

"""Perturbed audio cache, eGeMAPS functionals and frozen speech encoder embeddings."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .data import CACHE, INDEX, SR, load_audio
from .perturb import apply

N_JOBS = int(os.environ.get("SER_JOBS", os.cpu_count() or 1))
SSL_MODELS = {
    "wav2vec2": "facebook/wav2vec2-base",
    "hubert": "facebook/hubert-base-ls960",
    "wavlm": "microsoft/wavlm-base-plus",
}
# eGeMAPSv02 functionals by what they measure. First match wins.
GROUPS = [
    ("timing", ("loudnessPeaksPerSec", "VoicedSegmentsPerSec", "MeanVoiced", "StddevVoiced", "MeanUnvoiced", "StddevUnvoiced")),
    ("pitch", ("F0semitone",)),
    ("loudness", ("loudness", "equivalentSoundLevel")),
    ("voice quality", ("jitter", "shimmer", "HNR", "logRelF0")),
    ("spectrum", ("spectralFlux", "mfcc", "alphaRatio", "hammarberg", "slope", "F1", "F2", "F3")),
]


def feature_group(name: str) -> str:
    return next(g for g, prefixes in GROUPS if name.startswith(prefixes))


# ------------------------------------------------------------ audio cache
def _one(path: str, cond: str, sex: str) -> np.ndarray:
    return np.round(apply(cond, load_audio(path), sex) * 32767).astype(np.int16)


def perturbed(dataset: str, cond: str) -> tuple[pd.DataFrame, list[np.ndarray]]:
    """All clips of a dataset under one condition, cached as int16 at 16 kHz."""
    from joblib import Parallel, delayed

    df = INDEX[dataset]()
    f = CACHE / dataset / "audio" / f"{cond}.npz"
    if not f.exists():
        out = Parallel(N_JOBS, batch_size=8)(delayed(_one)(p, cond, s) for p, s in zip(df.path, df.sex))
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, clip=np.array(list(df["clip"]), dtype=str), n=[len(o) for o in out], x=np.concatenate(out))
    z = np.load(f)
    assert list(z["clip"]) == list(df["clip"]), f"stale cache: {f}"
    ends = np.cumsum(z["n"])
    x = z["x"]
    return df, [x[e - n: e].astype(np.float32) / 32767 for n, e in zip(z["n"], ends)]


# ------------------------------------------------------------ eGeMAPS
def _egemaps_chunk(waves: list[np.ndarray]) -> pd.DataFrame:
    import opensmile

    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                            feature_level=opensmile.FeatureLevel.Functionals)
    return pd.concat([smile.process_signal(w, SR) for w in waves], ignore_index=True)


def egemaps(dataset: str, cond: str) -> pd.DataFrame:
    from joblib import Parallel, delayed

    f = CACHE / dataset / "egemaps" / f"{cond}.pkl"
    if not f.exists():
        df, waves = perturbed(dataset, cond)
        chunks = [waves[i: i + 64] for i in range(0, len(waves), 64)]
        out = pd.concat(Parallel(N_JOBS)(delayed(_egemaps_chunk)(c) for c in chunks), ignore_index=True)
        out.index = df["clip"].values
        f.parent.mkdir(parents=True, exist_ok=True)
        out.fillna(0.0).to_pickle(f)
    return pd.read_pickle(f)


# ------------------------------------------------------------ frozen encoders
def load_encoder(name: str, device: str = "cpu"):
    from transformers import AutoFeatureExtractor, AutoModel

    fe = AutoFeatureExtractor.from_pretrained(SSL_MODELS[name])
    return fe, AutoModel.from_pretrained(SSL_MODELS[name]).to(device).eval()


_ENCODERS: dict = {}


def _embed_chunk(name: str, waves: list[np.ndarray], threads: int | None) -> np.ndarray:
    """One clip at a time, so there is no padding and no batch effect."""
    import torch

    if threads:
        torch.set_num_threads(threads)
    if name not in _ENCODERS:
        _ENCODERS[name] = load_encoder(name, "cuda" if torch.cuda.is_available() else "cpu")
    fe, model = _ENCODERS[name]
    device, out = next(model.parameters()).device, []
    with torch.inference_mode():
        for w in waves:
            x = torch.from_numpy(w)
            if fe.do_normalize:
                x = (x - x.mean()) / torch.sqrt(x.var() + 1e-7)
            h = model(x[None].to(device), output_hidden_states=True).hidden_states
            out.append(torch.stack([k[0].mean(0) for k in h]).cpu().numpy().astype(np.float32))
    return np.stack(out)


def ssl_embeddings(dataset: str, cond: str, name: str) -> np.ndarray:
    """Mean-pooled hidden states of a frozen encoder, shape (clips, layers, dims)."""
    from joblib import Parallel, delayed

    f = CACHE / dataset / name / f"{cond}.npy"
    if not f.exists():
        full = CACHE / "crema" / name / "original.npy"
        if dataset == "crema5" and cond == "original" and full.exists():
            keep = set(INDEX["crema5"]()["clip"])
            out = np.load(full)[[c in keep for c in INDEX["crema"]()["clip"]]]
        else:
            import torch

            _, waves = perturbed(dataset, cond)
            jobs = 1 if torch.cuda.is_available() else N_JOBS
            chunks = [waves[i: i + 32] for i in range(0, len(waves), 32)]
            out = np.concatenate(Parallel(jobs)(delayed(_embed_chunk)(name, c, 1 if jobs > 1 else None) for c in chunks))
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, out)
    return np.load(f)

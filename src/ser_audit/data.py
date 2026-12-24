"""Dataset indexes. Both corpora share one six-way label space.

RAVDESS "calm" and "surprised" are dropped because CREMA-D has no counterpart.
Speaker ids are kept so every split and every resample can be done by speaker.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

SR = 16_000
EMOTIONS = ["neutral", "happy", "sad", "angry", "fearful", "disgust"]
DATA = Path(os.environ.get("SER_DATA", "data"))
CACHE = Path(os.environ.get("SER_CACHE", "cache"))

_RAVDESS = {"01": "neutral", "03": "happy", "04": "sad", "05": "angry", "06": "fearful", "07": "disgust"}
_CREMA = {"NEU": "neutral", "HAP": "happy", "SAD": "sad", "ANG": "angry", "FEA": "fearful", "DIS": "disgust"}


def ravdess_index(root: Path | None = None) -> pd.DataFrame:
    rows = []
    for p in sorted((root or DATA / "ravdess").glob("Actor_*/*.wav")):
        _, _, emo, intensity, sent, _, actor = p.stem.split("-")
        if emo in _RAVDESS:
            rows.append(dict(clip=p.stem, path=str(p), label=_RAVDESS[emo], speaker=f"R{actor}",
                             sex="M" if int(actor) % 2 else "F", sentence=sent, intensity=intensity))
    return _finish(rows)


SILENT = {"1076_MTI_SAD_XX"}  # all-zero waveform in the official release


def crema_index(root: Path | None = None) -> pd.DataFrame:
    root = root or DATA / "crema-d"
    sex = pd.read_csv(root / "VideoDemographics.csv").set_index("ActorID")["Sex"].str[0].to_dict()
    rows = []
    for p in sorted((root / "AudioWAV").glob("*.wav")):
        if p.stem in SILENT:
            continue
        actor, sent, emo, intensity = p.stem.split("_")
        rows.append(dict(clip=p.stem, path=str(p), label=_CREMA[emo], speaker=f"C{actor}",
                         sex=sex[int(actor)], sentence=sent, intensity=intensity))
    return _finish(rows)


def _finish(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        raise FileNotFoundError("No audio found. See data instructions in README.md.")
    df = pd.DataFrame(rows)
    df["y"] = df["label"].map(EMOTIONS.index)
    return df


def crema5_index() -> pd.DataFrame:
    """Five sentences (first alphabetically, skipping IEO, the only one with intensity variants), all 91 speakers.

    Used where every clip has to be run under every condition.
    """
    df = crema_index()
    return df[df.sentence.isin(["DFA", "IOM", "ITH", "ITS", "IWL"])].reset_index(drop=True)


INDEX = {"ravdess": ravdess_index, "crema": crema_index, "crema5": crema5_index}


def load_audio(path: str, trim_db: float = 35.0) -> np.ndarray:
    """Mono, 16 kHz, leading and trailing silence removed. Level is left untouched."""
    x, sr = sf.read(path, dtype="float64")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        g = np.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g)
    n = SR // 100
    if len(x) < 20 * n:
        return x
    rms = np.sqrt(np.convolve(x**2, np.ones(4 * n) / (4 * n), mode="same") + 1e-12)
    keep = np.where(20 * np.log10(rms / rms.max()) > -trim_db)[0]
    a, b = max(keep[0] - 5 * n, 0), min(keep[-1] + 5 * n, len(x))
    return x[a:b]

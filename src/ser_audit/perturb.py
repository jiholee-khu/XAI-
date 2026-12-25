"""Acoustic cue masking, plus the controls needed to interpret it.

A masking experiment reads an accuracy drop as "the model used this cue". The
drop also contains whatever damage the masking operation did to the rest of the
signal. Each operation here is therefore paired with a control that applies the
same signal processing but leaves the cue in place:

    cue removed             same processing, cue kept
    ----------------------  --------------------------------
    pitch_psola             pitch_psola_sham
    pitch_world             pitch_world_sham
    energy_hilbert          energy_hilbert_restored

`energy_hilbert` is the operation used in the first version of this project. It
divides by the Hilbert envelope, which also flattens amplitude at the pitch
period and so distorts the waveform. `energy_hilbert_restored` puts the loudness
contour back on that damaged signal. `energy_smooth` removes the same contour
with a slowly varying gain. It is iterated until the leftover variation is about
as small as the Hilbert mask leaves, so the two differ in side effects and not
in mask strength. `energy_smooth_gated` is the same mask with pauses kept quiet.
"""
from __future__ import annotations

import warnings
import zlib

import numpy as np
import parselmouth
from parselmouth.praat import call
from scipy.signal import butter, hilbert, sosfiltfilt

from .data import SR

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import pyworld as pw

F0_MIN, F0_MAX = 75.0, 600.0
ENV_CUTOFF_HZ = 16.0    # loudness contour, well below the pitch rate
SMOOTH_PASSES = 3       # chosen on residual contour SD, not on model accuracy
ENV_FLOOR = 0.05        # never amplify anything below -26 dB re: envelope peak
SEX_F0 = {"M": 130.0, "F": 220.0}
TARGET_RMS = 0.05


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2) + 1e-12))


def match_rms(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    return y * rms(x) / rms(y)


def fit_length(y: np.ndarray, n: int) -> np.ndarray:
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def slow_envelope(x: np.ndarray, cutoff: float = ENV_CUTOFF_HZ) -> np.ndarray:
    sos = butter(2, cutoff, fs=SR, output="sos")
    e = np.sqrt(np.maximum(sosfiltfilt(sos, x**2), 1e-12))
    return np.maximum(e, ENV_FLOOR * e.max())


# ---------------------------------------------------------------- pitch
def _psola(x: np.ndarray, f0: float | str | None) -> np.ndarray:
    """PSOLA resynthesis. f0=None keeps the contour, "mean" or a number flattens it."""
    snd = parselmouth.Sound(x, SR)
    man = call(snd, "To Manipulation", 0.01, F0_MIN, F0_MAX)
    tier = call(man, "Extract pitch tier")
    if call(tier, "Get number of points") == 0:
        return x
    if f0 is not None:
        target = call(tier, "Get mean (curve)", 0, 0) if f0 == "mean" else float(f0)
        call(tier, "Remove points between", 0, snd.duration)
        call(tier, "Add point", snd.duration / 2, target)
    call([tier, man], "Replace pitch tier")
    y = call(man, "Get resynthesis (overlap-add)").values[0]
    return match_rms(fit_length(y, len(x)), x)


def _world(x: np.ndarray, f0_target: str | None) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.float64)
    f0, t = pw.dio(x, SR, f0_floor=F0_MIN, f0_ceil=F0_MAX)
    f0 = pw.stonemask(x, f0, t, SR)
    sp, ap = pw.cheaptrick(x, f0, t, SR), pw.d4c(x, f0, t, SR)
    if f0_target == "mean" and (f0 > 0).any():
        f0 = np.where(f0 > 0, np.exp(np.log(f0[f0 > 0]).mean()), 0.0)
    return match_rms(fit_length(pw.synthesize(f0, sp, ap, SR), len(x)), x)


# ---------------------------------------------------------------- energy
def energy_hilbert(x: np.ndarray, sex: str = "M") -> np.ndarray:
    env = np.maximum(np.abs(hilbert(x)), 1e-6)
    return x / env * env.mean()


def energy_hilbert_restored(x: np.ndarray, sex: str = "M") -> np.ndarray:
    env = np.maximum(np.abs(hilbert(x)), 1e-6)
    return match_rms(x / env * slow_envelope(x), x)


def energy_smooth(x: np.ndarray, sex: str = "M", passes: int = SMOOTH_PASSES) -> np.ndarray:
    y = x
    for _ in range(passes):
        y = y / slow_envelope(y)
    return match_rms(y, x)


def energy_smooth_gated(x: np.ndarray, sex: str = "M") -> np.ndarray:
    return energy_smooth(x, passes=1)


def energy_level(x: np.ndarray, sex: str = "M") -> np.ndarray:
    return x * TARGET_RMS / rms(x)


CONDITIONS = {
    "original": lambda x, sex="M": x,
    "pitch_psola_sham": lambda x, sex="M": _psola(x, None),
    "pitch_psola": lambda x, sex="M": _psola(x, "mean"),
    "pitch_psola_level": lambda x, sex="M": _psola(x, SEX_F0[sex]),
    "pitch_world_sham": lambda x, sex="M": _world(x, None),
    "pitch_world": lambda x, sex="M": _world(x, "mean"),
    "energy_hilbert": energy_hilbert,
    "energy_hilbert_restored": energy_hilbert_restored,
    "energy_smooth": energy_smooth,
    "energy_smooth_gated": energy_smooth_gated,
    "energy_level": energy_level,
    "energy_smooth_level": lambda x, sex="M": energy_level(energy_smooth(x)),
}


# ---------------------------------------------------------------- background noise
# The smooth energy mask flattens speech and also lifts pauses to the level of speech.
# These conditions take the two apart, and add background noise to clean recordings.
NOISE_FLOOR_DB = -22.0     # CREMA-D pauses relative to its speech level (RAVDESS: -35)
NOISE_SLOPE_DB = -5.2      # CREMA-D pause spectrum, dB per octave


def speech_weight(x: np.ndarray) -> np.ndarray:
    """1 in speech, 0 in pauses, with short ramps. A pause sits near the clip's own noise floor."""
    sos = butter(2, ENV_CUTOFF_HZ, fs=SR, output="sos")
    db = 10 * np.log10(np.maximum(sosfiltfilt(sos, x**2), 1e-12))
    level, floor = np.percentile(db, 95), np.percentile(db, 5)
    threshold = min(max(floor + 6, level - 30), level - 15)
    return np.clip(sosfiltfilt(sos, (db > threshold).astype(float)), 0, 1)


def _smooth_at_speech_level(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w, s = speech_weight(x), energy_smooth(x)
    return w, s * rms(x[w > 0.5]) / rms(s[w > 0.5])


def pauses_raised(x: np.ndarray, sex: str = "M") -> np.ndarray:
    """Speech untouched, pauses lifted as the smooth mask lifts them."""
    w, s = _smooth_at_speech_level(x)
    return w * x + (1 - w) * s


def speech_flattened(x: np.ndarray, sex: str = "M") -> np.ndarray:
    """Speech flattened by the smooth mask, pauses untouched."""
    w, s = _smooth_at_speech_level(x)
    return w * s + (1 - w) * x


def noisy(x: np.ndarray, sex: str = "M") -> np.ndarray:
    """Add steady noise with the level and spectral slope of CREMA-D pauses."""
    rng = np.random.default_rng(zlib.crc32(np.asarray(x, np.float32).tobytes()))
    f = np.maximum(np.fft.rfftfreq(len(x), 1 / SR), 60.0)
    n = np.fft.irfft(np.fft.rfft(rng.standard_normal(len(x))) * 10 ** (NOISE_SLOPE_DB * np.log2(f / 60) / 20), len(x))
    level = np.percentile(loudness_contour_db(x), 95) + NOISE_FLOOR_DB
    return x + n * 10 ** (level / 20) / rms(n)


NOISE_CONDITIONS = {
    "pauses_raised": pauses_raised,
    "speech_flattened": speech_flattened,
    "noisy": noisy,
    "noisy_energy_smooth": lambda x, sex="M": energy_smooth(noisy(x)),
}


def loudness_contour_db(x: np.ndarray, win: float = 0.032) -> np.ndarray:
    """Frame RMS in dB. Deliberately not the envelope that the masks divide by."""
    n = int(win * SR)
    m = len(x) // n
    return 20 * np.log10(np.sqrt((x[: m * n].reshape(m, n) ** 2).mean(axis=1)) + 1e-7)


def apply(name: str, x: np.ndarray, sex: str = "M") -> np.ndarray:
    y = {**CONDITIONS, **NOISE_CONDITIONS}[name](x, sex)
    return np.clip(fit_length(np.asarray(y, dtype=np.float64), len(x)), -1.0, 1.0)

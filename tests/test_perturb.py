"""Manipulation checks: every mask must remove its cue, every control must keep it."""
import numpy as np
import parselmouth
import pytest

from ser_audit import perturb as P
from ser_audit.data import SR


@pytest.fixture(scope="module")
def speechlike():
    """Two seconds of a harmonic source with moving pitch, moving loudness and a pause."""
    t = np.arange(2 * SR) / SR
    f0 = 180 + 60 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    x = sum(np.sin(k * phase) / k for k in range(1, 15))
    loud = 0.55 + 0.45 * np.sin(2 * np.pi * 1.5 * t)
    loud[int(0.95 * SR): int(1.1 * SR)] = 0.0
    return 0.1 * x * loud + 1e-5 * np.random.default_rng(0).standard_normal(len(t))


def f0_sd(x):
    f = parselmouth.Sound(x, SR).to_pitch_ac(pitch_floor=75, pitch_ceiling=600).selected_array["frequency"]
    f = f[f > 0]
    return np.std(12 * np.log2(f / np.median(f)))


def loudness_sd(y, reference):
    """Loudness variation inside the stretches that are speech in the reference."""
    ref = P.loudness_contour_db(reference)
    return P.loudness_contour_db(y)[ref > ref.max() - 25].std()


@pytest.mark.parametrize("name", [*P.CONDITIONS, *P.NOISE_CONDITIONS])
def test_length_and_range(name, speechlike):
    y = P.apply(name, speechlike)
    assert y.shape == speechlike.shape and np.isfinite(y).all() and np.abs(y).max() <= 1


@pytest.mark.parametrize("name", ["pitch_psola", "pitch_world", "pitch_psola_level"])
def test_pitch_masks_flatten_pitch_only(name, speechlike):
    y = P.apply(name, speechlike)
    assert f0_sd(y) < 0.25 * f0_sd(speechlike)
    assert loudness_sd(y, speechlike) == pytest.approx(loudness_sd(speechlike, speechlike), rel=0.25)


@pytest.mark.parametrize("name", ["pitch_psola_sham", "pitch_world_sham", "energy_smooth", "energy_level"])
def test_pitch_survives_everything_else(name, speechlike):
    assert f0_sd(P.apply(name, speechlike)) == pytest.approx(f0_sd(speechlike), rel=0.2)


@pytest.mark.parametrize("name", ["energy_hilbert", "energy_smooth", "energy_smooth_gated", "energy_smooth_level"])
def test_energy_masks_flatten_loudness(name, speechlike):
    assert loudness_sd(P.apply(name, speechlike), speechlike) < 0.3 * loudness_sd(speechlike, speechlike)


def test_hilbert_control_restores_loudness(speechlike):
    y = P.apply("energy_hilbert_restored", speechlike)
    assert loudness_sd(y, speechlike) == pytest.approx(loudness_sd(speechlike, speechlike), rel=0.25)


def test_level_mask_equalises_level(speechlike):
    a, b = P.apply("energy_level", speechlike), P.apply("energy_level", 0.2 * speechlike)
    assert P.rms(a) == pytest.approx(P.rms(b), rel=1e-6)


def pause_level(y, x):
    """Level in the middle of the pause, relative to the loud part of speech in the same clip."""
    c = P.loudness_contour_db(y)
    return c[31:33].mean() - np.percentile(c, 95)


def test_pause_and_speech_are_taken_apart(speechlike):
    x = speechlike
    raised, flat = P.apply("pauses_raised", x), P.apply("speech_flattened", x)
    assert pause_level(x, x) < -40 and pause_level(raised, x) > -10 and pause_level(flat, x) < -40
    assert loudness_sd(raised, x) == pytest.approx(loudness_sd(x, x), rel=0.1)
    assert loudness_sd(flat, x) < 0.4 * loudness_sd(x, x)


def test_added_noise_sits_at_the_intended_level(speechlike):
    y = P.apply("noisy", speechlike)
    assert pause_level(y, speechlike) == pytest.approx(P.NOISE_FLOOR_DB, abs=2)
    assert np.array_equal(y, P.apply("noisy", speechlike))

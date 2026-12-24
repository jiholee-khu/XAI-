import numpy as np
from sklearn.metrics import recall_score

from ser_audit import stats
from ser_audit.probes import cross_validate


def test_uar_matches_sklearn_and_bootstrap_point():
    r = np.random.default_rng(0)
    y, p, s = r.integers(0, 4, 400), r.integers(0, 4, 400), r.integers(0, 10, 400)
    ref = recall_score(y, p, average="macro")
    assert np.isclose(stats.uar(y, p), ref)
    point, draws = stats.bootstrap_uar(y, {"a": p}, s, n_boot=500)
    assert np.isclose(point["a"], ref) and abs(draws["a"].mean() - ref) < 0.02


def test_draws_are_paired():
    r = np.random.default_rng(1)
    y, p, s = r.integers(0, 3, 300), r.integers(0, 3, 300), r.integers(0, 8, 300)
    _, d = stats.bootstrap_uar(y, {"a": p, "b": p.copy()}, s, n_boot=200)
    assert np.allclose(d["a"], d["b"])


def test_holm_known_values():
    assert np.allclose(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_cross_validation_never_leaks_speakers():
    """Labels are random per speaker, features identify the speaker: only leakage beats chance."""
    r = np.random.default_rng(0)
    spk = np.repeat(np.arange(24), 12)
    y = np.tile(np.arange(3), 96)
    y = np.concatenate([r.permutation(y[spk == k]) for k in range(24)])
    X = np.eye(24)[spk] + 0.01 * r.standard_normal((288, 24))
    P = cross_validate({"original": X}, y, spk)["original"]
    assert np.allclose(P.sum(1), 1) and abs(stats.uar(y, P.argmax(1)) - 1 / 3) < 0.12

import numpy as np

from ser_audit import human


def test_vote_share_and_residual():
    P = human.vote_share([np.array([0, 0, 1, 5]), np.array([2, 2])])
    assert np.allclose(P.sum(1), 1) and P[0, 0] == 0.5 and P[1, 2] == 1
    y = np.array([0, 0])
    assert np.allclose(human.residualise(P, y).mean(0), 0)


def test_reliability_tracks_signal():
    r = np.random.default_rng(0)
    noise = [r.integers(0, 6, 10) for _ in range(400)]
    agree = [np.full(10, r.integers(0, 6)) for _ in range(400)]
    assert abs(human.reliability(noise, n=5)) < 0.1 and human.reliability(agree, n=5) > 0.99

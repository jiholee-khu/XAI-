import numpy as np
import pytest

torch = pytest.importorskip("torch")
from ser_audit import fusion as F


def toy(n, rng, text_signal, audio_signal):
    """Signal alternates in sign across dimensions, because LayerNorm removes any shift shared by all of them."""
    y = rng.integers(0, 2, n)
    dt, da = np.array([1, -1, 1, -1, 1, -1], "f4"), np.array([1, -1, 1, -1, 0], "f4")
    T = [rng.standard_normal((rng.integers(3, 8), 6)).astype("f4") + text_signal * (2 * c - 1) * dt for c in y]
    A = [rng.standard_normal((rng.integers(10, 30), 5)).astype("f4") + audio_signal * (2 * c - 1) * da for c in y]
    return T, A, y


def test_attention_is_a_distribution_over_real_frames_only():
    r = np.random.default_rng(0)
    T, A, _ = toy(9, r, 0, 0)
    P, W = F.predict(F.CrossAttentionFusion(6, 5, 2), T, A, batch=4, attention=True)
    assert [len(w) for w in W] == [len(a) for a in A]
    assert np.allclose([w.sum() for w in W], 1, atol=1e-5) and np.allclose(P.sum(1), 1, atol=1e-5)


@pytest.mark.parametrize("text,audio,follows", [(1.0, 0.0, "text"), (0.0, 1.0, "audio")])
def test_swap_test_recovers_the_modality_that_carries_signal(text, audio, follows):
    r = np.random.default_rng(1)
    train, dev, test = (toy(n, r, text, audio) for n in (300, 80, 200))
    model, _ = F.fit(*train, *dev, epochs=5)
    T, A, y = test
    j = F.swap_partners(y, r, conflict=True)
    pred = F.predict(model, T, [A[k] for k in j]).argmax(1)
    followed = {"text": (pred == y).mean(), "audio": (pred == y[j]).mean()}
    assert followed[follows] > 0.9


def test_swap_partners():
    r = np.random.default_rng(0)
    y = r.integers(0, 4, 200)
    assert (y[F.swap_partners(y, r, True)] != y).all()
    same = F.swap_partners(y, r, False)
    assert (y[same] == y).all() and (same != np.arange(200)).all()

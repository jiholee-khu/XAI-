"""Runs the GPU script end to end on CPU with a tiny random encoder and synthetic audio."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

spec = importlib.util.spec_from_file_location("finetune_gpu", Path(__file__).parents[1] / "scripts" / "finetune_gpu.py")
ft = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ft)


def tiny_encoder():
    cfg = transformers.Wav2Vec2Config(hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16,
                                      conv_dim=(16, 16), conv_stride=(10, 8), conv_kernel=(10, 8),
                                      num_feat_extract_layers=2, num_conv_pos_embeddings=16,
                                      num_conv_pos_embedding_groups=2, mask_time_prob=0.0)
    return transformers.Wav2Vec2Model(cfg)


def test_padding_does_not_change_predictions():
    r = np.random.default_rng(0)
    model = ft.Classifier(tiny_encoder(), 3)
    short, long = r.standard_normal(4000).astype("f4"), r.standard_normal(9000).astype("f4")
    alone = ft.predict(model, [short], "cpu")[0]
    assert np.allclose(alone, ft.predict(model, [short, long], "cpu")[0], atol=0.02)


def test_end_to_end(tmp_path, monkeypatch):
    r = np.random.default_rng(0)
    df = pd.DataFrame(dict(y=np.tile([0, 1], 12), speaker=np.repeat([f"s{i}" for i in range(6)], 4)))
    t = np.arange(4000) / 16000
    waves = [(np.sin(2 * np.pi * (200 if k else 2000) * t) + 0.1 * r.standard_normal(4000)).astype("f4") for k in df.y]
    monkeypatch.setitem(ft.INDEX, "ravdess", lambda: df)
    monkeypatch.setattr(ft, "perturbed", lambda d, c: (df, waves))
    args = ft.parse(["--epochs", "2", "--folds", "2", "--batch", "4"])
    R, C = ft.run(args, tiny_encoder, "cpu", out=str(tmp_path))
    assert R.uar.nunique() == 1 and np.allclose(C["diff"], 0)      # identical audio, identical scores
    assert (tmp_path / "study1_uar_ravdess_wavlm-ft.csv").exists()

"""Token and frame features for Study 3 (MELD). usage: python scripts/meld_features.py

Classes match the first version of this project (neutral, joy, sadness, anger).
Splits are the official ones, capped per class so the frozen encoder runs on CPU.
"""
import numpy as np
import pandas as pd
import parselmouth
from joblib import Parallel, delayed

from ser_audit.data import CACHE, DATA, SR, load_audio

CLASSES = ["neutral", "joy", "sadness", "anger"]
CAP = {"train": 900, "dev": 111, "test": 345}
HOP = 4                      # four 20 ms encoder frames per step, so 80 ms
STEP = 320 * HOP


def index() -> pd.DataFrame:
    out = []
    for split, cap in CAP.items():
        d = pd.read_csv(DATA / "meld" / f"{split}.csv")
        d["path"] = [str(DATA / "meld" / split / f"dia{a}_utt{b}.flac") for a, b in zip(d.Dialogue_ID, d.Utterance_ID)]
        d = d[d.Emotion.isin(CLASSES)]
        d = d.sample(frac=1, random_state=0).groupby("Emotion").head(int(cap * 1.1))
        out.append(d.assign(split=split, y=d.Emotion.map(CLASSES.index), dialogue=split + d.Dialogue_ID.astype(str)))
    return pd.concat(out, ignore_index=True)[["path", "Utterance", "split", "y", "dialogue"]]


def pool(h: np.ndarray) -> np.ndarray:
    n = len(h) // HOP
    return h[: n * HOP].reshape(n, HOP, -1).mean(1)


_ENC = {}


def encode_audio(paths):
    import torch
    from ser_audit.features import load_encoder

    torch.set_num_threads(1)
    fe, model = _ENC.setdefault("wavlm", load_encoder("wavlm"))
    out = []
    for p in paths:
        try:
            x = np.zeros(12 * SR) if p == "silence" else load_audio(p)
        except Exception:             # a few MELD clips are missing or unreadable
            out.append(None)
            continue
        if p != "silence" and not 0.5 * SR <= len(x) <= 12 * SR:
            out.append(None)
            continue
        with torch.inference_mode():
            h = model(torch.from_numpy(x.astype(np.float32))[None], output_hidden_states=True).hidden_states
        a = pool(torch.stack(h).mean(0)[0].numpy())
        n = len(a)
        rms = np.array([np.sqrt((x[i * STEP:(i + 1) * STEP] ** 2).mean() + 1e-12) for i in range(n)])
        f = parselmouth.Sound(x, SR).to_pitch_ac(0.01, pitch_floor=75, pitch_ceiling=600) if p != "silence" else None
        f0 = np.full(n, np.nan)
        if f is not None:
            hz, t = f.selected_array["frequency"], f.xs()
            for i in range(n):
                v = hz[(t >= i * STEP / SR) & (t < (i + 1) * STEP / SR)]
                if (v > 0).any():
                    f0[i] = 12 * np.log2(v[v > 0].mean() / 100)
        out.append((a.astype(np.float16), 20 * np.log10(rms), f0))
    return out


def encode_text(texts):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("FacebookAI/roberta-base")
    model = AutoModel.from_pretrained("FacebookAI/roberta-base").eval()
    out = []
    with torch.inference_mode():
        for s in texts:
            ids = tok(s, truncation=True, max_length=64, return_tensors="pt")
            out.append(torch.stack(model(**ids, output_hidden_states=True).hidden_states[-4:]).mean(0)[0].numpy().astype(np.float16))
        ids["input_ids"] = torch.tensor([[tok.bos_token_id] + [tok.mask_token_id] * 10 + [tok.eos_token_id]])
        ids["attention_mask"] = torch.ones_like(ids["input_ids"])
        masked = torch.stack(model(**ids, output_hidden_states=True).hidden_states[-4:]).mean(0)[0].numpy()
    return out, masked


def ragged(seqs):
    return np.concatenate(seqs), np.array([len(s) for s in seqs])


if __name__ == "__main__":
    d = index()
    paths = list(d.path) + ["silence"]
    res = sum(Parallel(4)(delayed(encode_audio)(paths[i: i + 32]) for i in range(0, len(paths), 32)), [])
    silence, res = res[-1][0], res[:-1]
    ok = np.array([r is not None for r in res])
    d = d.assign(ok=ok)
    d["rank"] = d[d.ok].groupby(["split", "y"]).cumcount()
    ok &= (d["rank"] < d.split.map(CAP)).values
    d, res = d[ok].reset_index(drop=True), [r for r, k in zip(res, ok) if k]
    text, masked = encode_text(list(d.Utterance))
    a, an = ragged([r[0] for r in res])
    t, tn = ragged(text)
    (CACHE / "meld").mkdir(parents=True, exist_ok=True)
    np.savez(CACHE / "meld" / "features.npz", audio=a, audio_n=an, text=t, text_n=tn, silence=silence, masked_text=masked,
             rms=np.concatenate([r[1] for r in res]), f0=np.concatenate([r[2] for r in res]), y=d.y.values,
             split=np.array(list(d.split), str), dialogue=np.array(list(d.dialogue), str))
    print(d.groupby(["split", "y"]).size().unstack())

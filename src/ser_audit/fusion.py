"""Text-queries-audio cross-attention fusion on frozen encoders, as in the first version of this project."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .stats import uar


class CrossAttentionFusion(nn.Module):
    def __init__(self, d_text: int, d_audio: int, n_classes: int, d: int = 128, heads: int = 4, dropout: float = 0.3):
        super().__init__()
        self.text = nn.Sequential(nn.LayerNorm(d_text), nn.Linear(d_text, d))
        self.audio = nn.Sequential(nn.LayerNorm(d_audio), nn.Linear(d_audio, d))
        self.attn = nn.MultiheadAttention(d, heads, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, n_classes))

    def forward(self, t, t_mask, a, a_mask, need_weights=False):
        q, k = self.text(t), self.audio(a)
        ctx, w = self.attn(q, k, k, key_padding_mask=~a_mask, need_weights=need_weights)
        m = t_mask.unsqueeze(-1).float()
        pool = lambda h: (h * m).sum(1) / m.sum(1).clamp(min=1)
        logits = self.head(torch.cat([pool(self.norm(q)), pool(self.norm(ctx))], -1))
        if not need_weights:
            return logits
        return logits, (w * m).sum(1) / m.sum(1).clamp(min=1)  # (batch, frames), sums to 1


def pad(seqs: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    n = max(len(s) for s in seqs)
    x = torch.zeros(len(seqs), n, seqs[0].shape[1])
    mask = torch.zeros(len(seqs), n, dtype=torch.bool)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.from_numpy(np.asarray(s, dtype=np.float32))
        mask[i, : len(s)] = True
    return x, mask


@torch.inference_mode()
def predict(model, T, A, batch=64, attention=False):
    """T and A are lists of (steps, dims) arrays. Any text can be paired with any audio."""
    model.eval()
    P, W = [], []
    for i in range(0, len(T), batch):
        t, tm = pad(T[i: i + batch])
        a, am = pad(A[i: i + batch])
        if attention:
            z, w = model(t, tm, a, am, need_weights=True)
            W += [w[j, : len(A[i + j])].numpy() for j in range(len(w))]
        else:
            z = model(t, tm, a, am)
        P.append(z.softmax(-1).numpy())
    P = np.concatenate(P)
    return (P, W) if attention else P


def fit(T, A, y, T_dev, A_dev, y_dev, seed=0, epochs=12, batch=32, lr=5e-4):
    torch.manual_seed(seed)
    rng, k = np.random.default_rng(seed), int(y.max()) + 1
    model = CrossAttentionFusion(T[0].shape[1], A[0].shape[1], k)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    w = torch.tensor(len(y) / (k * np.bincount(y, minlength=k)), dtype=torch.float32)
    best, state, wait = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        # Batches of similar length keep padding, and so CPU time, small.
        order = rng.permutation(len(y))
        order = np.concatenate([c[np.argsort([len(A[i]) for i in c], kind="stable")] for c in np.array_split(order, max(1, len(y) // (batch * 20)))])
        for b in rng.permutation(np.arange(0, len(y), batch)):
            idx = order[b: b + batch]
            loss = nn.functional.cross_entropy(model(*pad([T[i] for i in idx]), *pad([A[i] for i in idx])), torch.as_tensor(y[idx]), weight=w)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        dev = uar(y_dev, predict(model, T_dev, A_dev).argmax(1), k)
        if dev > best:
            best, wait, state = dev, 0, {n: v.clone() for n, v in model.state_dict().items()}
        elif (wait := wait + 1) >= 3:
            break
    model.load_state_dict(state)
    return model, best


def swap_partners(y: np.ndarray, rng: np.random.Generator, conflict: bool) -> np.ndarray:
    """For each clip, another clip with a different label (conflict) or with the same label (control)."""
    classes = np.unique(y)
    out = np.empty(len(y), int)
    for i, c in enumerate(y):
        target = rng.choice(classes[classes != c]) if conflict else c
        pool = np.where(y == target)[0]
        pool = pool[pool != i]
        out[i] = rng.choice(pool)
    return out

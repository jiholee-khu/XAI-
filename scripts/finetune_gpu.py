"""Fine-tune a speech encoder end to end, then run the Study 1 audit on it. Needs a GPU.

usage: python scripts/finetune_gpu.py --dataset ravdess --model wavlm
       python scripts/finetune_gpu.py --dataset crema5 --model hubert --epochs 12

Writes results/study1_*_<dataset>_<model>-ft.*, the same files the frozen probes write.
"""
import argparse

import numpy as np
import torch
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from torch import nn

from ser_audit import masking
from ser_audit.data import INDEX, SR
from ser_audit.features import SSL_MODELS, perturbed
from ser_audit.perturb import CONDITIONS
from ser_audit.stats import uar


class Classifier(nn.Module):
    """Speech encoder, masked mean pooling, linear head."""

    def __init__(self, encoder, n_classes: int, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(encoder.config.hidden_size, n_classes))

    def forward(self, x, mask):
        h = self.encoder(x, attention_mask=mask).last_hidden_state
        m = self.encoder._get_feature_vector_attention_mask(h.shape[1], mask).unsqueeze(-1).to(h.dtype)
        return self.head((h * m).sum(1) / m.sum(1).clamp(min=1))


def collate(waves, device, max_s=6.0):
    waves = [(w - w.mean()) / (w.std() + 1e-4) for w in (w[: int(max_s * SR)] for w in waves)]
    n = max(map(len, waves))
    x = torch.zeros(len(waves), n)
    mask = torch.zeros(len(waves), n, dtype=torch.long)
    for i, w in enumerate(waves):
        x[i, : len(w)] = torch.from_numpy(w)
        mask[i, : len(w)] = 1
    return x.to(device), mask.to(device)


@torch.inference_mode()
def predict(model, waves, device, batch=16):
    model.eval()
    return torch.cat([model(*collate(waves[i: i + batch], device)).float().softmax(-1).cpu()
                      for i in range(0, len(waves), batch)]).numpy()


def train(make_encoder, waves, y, tr, va, args, device):
    n_classes = int(y.max()) + 1
    model = Classifier(make_encoder(), n_classes).to(device)
    if hasattr(model.encoder, "freeze_feature_encoder"):
        model.encoder.freeze_feature_encoder()
    opt = torch.optim.AdamW([{"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": args.lr},
                             {"params": model.head.parameters(), "lr": args.lr * 20}], weight_decay=0.01)
    steps = args.epochs * int(np.ceil(len(tr) / args.batch))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / max(1, steps // 10), max(0.0, (steps - s) / steps)))
    w = torch.tensor(len(tr) / (n_classes * np.bincount(y[tr], minlength=n_classes)), dtype=torch.float32, device=device)
    amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    best, state, rng = -1.0, None, np.random.default_rng(args.seed)
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(tr)
        for i in range(0, len(order), args.batch):
            b = order[i: i + args.batch]
            with torch.autocast(device, enabled=amp):
                loss = nn.functional.cross_entropy(model(*collate([waves[k] for k in b], device)),
                                                   torch.as_tensor(y[b], device=device), weight=w)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
        val = uar(y[va], predict(model, [waves[k] for k in va], device).argmax(1), n_classes)
        print(f"  epoch {epoch + 1}: dev UAR {val:.3f}", flush=True)
        if val > best:
            best, state = val, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model


def run(args, make_encoder, device, out="results"):
    df = INDEX[args.dataset]()
    y, spk = df["y"].values, df["speaker"].values
    audio = {c: perturbed(args.dataset, c)[1] for c in CONDITIONS}
    P = {c: np.zeros((len(y), int(y.max()) + 1)) for c in CONDITIONS}
    for f, (rest, te) in enumerate(GroupKFold(args.folds).split(y, y, spk)):
        torch.manual_seed(args.seed + f)
        a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=args.seed).split(rest, y[rest], spk[rest]))
        print(f"fold {f + 1}/{args.folds}", flush=True)
        model = train(make_encoder, audio["original"], y, rest[a], rest[b], args, device)
        for c in CONDITIONS:
            P[c][te] = predict(model, [audio[c][k] for k in te], device)
    return masking.save(P, y, spk, args.dataset, f"{args.model}-ft", out)


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="ravdess", choices=["ravdess", "crema5"])
    p.add_argument("--model", default="wavlm", choices=list(SSL_MODELS))
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--folds", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


if __name__ == "__main__":
    from transformers import AutoModel

    args = parse()
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU found. Use scripts/study1_masking.py for the CPU version.")
    R, C = run(args, lambda: AutoModel.from_pretrained(SSL_MODELS[args.model]), "cuda")
    print(R[["condition", "uar", "lo", "hi", "drop"]].round(3).to_string(index=False))
    print(C[["contrast", "diff", "lo", "hi", "p"]].round(3).to_string(index=False))

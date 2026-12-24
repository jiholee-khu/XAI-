"""Build every figure from the CSV files in results/. usage: python scripts/make_figures.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
MODELS = {"egemaps": "eGeMAPS", "wav2vec2": "wav2vec 2.0", "hubert": "HuBERT", "wavlm": "WavLM"}
DATASETS = {"ravdess": "RAVDESS", "crema5": "CREMA-D"}
R = Path("results")
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "ytick.left": False, "axes.titlesize": 9.5,
                     "axes.titleweight": "semibold", "axes.titlelocation": "left", "savefig.dpi": 200, "savefig.bbox": "tight"})


def load(pattern):
    return pd.concat([pd.read_csv(f) for f in sorted(R.glob(pattern))], ignore_index=True)


def dots(ax, y, x, lo, hi, color, label=None):
    ax.hlines(y, lo, hi, color=color, lw=2, zorder=2)
    ax.plot(x, y, "o", ms=7, color=color, mec="white", mew=1.4, zorder=3, label=label)


def rows(ax, labels, zero=True):
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    if zero:
        ax.axvline(0, color=MUTED, lw=1)


def save(fig, name):
    fig.savefig(f"figures/{name}.png")
    plt.close(fig)
    print(name)


def fig_masking():
    """Total drop under the usual masks, split into the control drop and what is left for the cue."""
    U, C = load("study1_uar_*.csv"), load("study1_contrasts_*.csv")
    cues = {"energy": ("energy_hilbert", "Energy mask (Hilbert)"), "pitch": ("pitch_psola", "Pitch mask (PSOLA)")}
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.9), sharex=True, sharey=True, layout="constrained")
    for r, (d, dname) in enumerate(DATASETS.items()):
        for k, (cue, (mask, title)) in enumerate(cues.items()):
            ax = axes[r, k]
            for i, m in enumerate(MODELS):
                t = U[(U.dataset == d) & (U.model == m) & (U.condition == mask)].iloc[0]
                c = C[(C.dataset == d) & (C.model == m)].set_index("contrast")
                for off, col, lab, v in ((-0.24, BLUE, "Total drop (what masking reports)", (t["drop"], t.drop_lo, t.drop_hi)),
                                         (0.0, ORANGE, "Side effect (cue left in place)", tuple(c.loc[f"{cue}, side effect", ["diff", "lo", "hi"]])),
                                         (0.24, AQUA, "Cue specific (remainder)", tuple(c.loc[f"{cue}, cue specific", ["diff", "lo", "hi"]]))):
                    dots(ax, i + off, *v, col, lab if i == 0 else None)
            rows(ax, list(MODELS.values()))
            ax.set_title(f"{dname}: {title}")
            if r == 1:
                ax.set_xlabel("Drop in unweighted average recall")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper left", ncols=3, frameon=False, handletextpad=0.3, columnspacing=1.4)
    save(fig, "fig1_masking")


def fig_manipulation():
    """How far each operation moves each group of acoustic features."""
    names = {"pitch_psola_sham": "PSOLA, pitch kept", "pitch_psola": "PSOLA, pitch flat", "pitch_world_sham": "WORLD, pitch kept",
             "pitch_world": "WORLD, pitch flat", "energy_hilbert_restored": "Hilbert, loudness restored",
             "energy_hilbert": "Hilbert, loudness flat", "energy_smooth": "Smooth gain, loudness flat", "energy_level": "Level equalised"}
    cols = ["pitch", "loudness", "spectrum", "voice quality", "timing"]
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#9cc6f5", BLUE, "#0d3f7a"])
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=True, layout="constrained")
    for ax, (d, dname) in zip(axes, DATASETS.items()):
        M = pd.read_csv(R / f"manipulation_{d}.csv").set_index("condition").loc[list(names), [f"shift_{c}" for c in cols]].values
        ax.imshow(M, cmap=cmap, vmin=0, vmax=1.8, aspect="auto")
        ax.set_xticks(range(5), ["pitch", "loud-\nness", "spec-\ntrum", "voice\nquality", "timing"])
        ax.set_yticks(range(len(names)), list(names.values()))
        ax.tick_params(length=0)
        ax.set_xticks(np.arange(-0.5, 5), minor=True)
        ax.set_yticks(np.arange(-0.5, len(names)), minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="minor", length=0)
        for i, j in np.ndindex(M.shape):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=8, color="white" if M[i, j] > 0.85 else INK)
        ax.set_title(dname + ", mean shift in SD")
        ax.spines["bottom"].set_visible(False)
    save(fig, "fig2_manipulation")


def fig_humans():
    U = pd.read_csv(R / "study2_cue_use.csv")
    who = {"listeners": "Listeners", **{m: n for m, n in MODELS.items() if m in set(U.responder)}}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.6), sharey=True, layout="constrained")
    for ax, (kind, title) in zip(axes, (("alone", "Cue group on its own"), ("unique", "Added to all other cues"))):
        for off, col, g in ((-0.15, BLUE, "pitch"), (0.15, ORANGE, "loudness")):
            for i, r in enumerate(who):
                v = U[(U.responder == r) & (U.kind == kind) & (U.group == g)].iloc[0]
                dots(ax, i + off, v.r2, v.lo, v.hi, col, g.capitalize() if i == 0 else None)
        rows(ax, list(who.values()))
        ax.set_title(title)
        ax.set_xlabel("Variance in responses explained (R²)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper left", ncols=2, frameon=False, handletextpad=0.3)
    save(fig, "fig3_listeners")


def fig_fusion():
    D = pd.read_csv(R / "study3_removal.csv").set_index("condition")
    A = pd.read_csv(R / "study3_attention.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), layout="constrained", width_ratios=[1.15, 1])
    ax = axes[0]
    ops = {"retrained": "Retrained without it", "random clip": "Random other clip", "mean vector": "Mean vector", "zero vector": "Zero vector",
           "native": "Silence / mask tokens"}
    for off, col, m, other in ((-0.15, BLUE, "text", "audio"), (0.15, ORANGE, "audio", "text")):
        for i, op in enumerate(ops):
            key = f"{other} only, retrained" if op == "retrained" else f"{m} removed: " + ({"text": "mask tokens", "audio": "silence"}[m] if op == "native" else op)
            v = D.loc[key]
            dots(ax, i + off, v["drop"], v.drop_lo, v.drop_hi, col, f"{m.capitalize()} removed" if i == 0 else None)
    rows(ax, list(ops.values()))
    ax.set_title("Importance depends on how you remove it", pad=20)
    ax.set_xlabel("Drop in unweighted average recall")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 0.98), ncols=2, frameon=False, handletextpad=0.3, borderpad=0.1)
    ax = axes[1]
    cues = ["loudness", "pitch", "pitch change"]
    for off, col, k in ((-0.22, BLUE, "trained"), (0.0, ORANGE, "untrained"), (0.22, AQUA, "shifted")):
        for i, c in enumerate(cues):
            v = A[(A.cue == c) & (A.attention == k)].iloc[0]
            dots(ax, i + off, v.rho, v.lo, v.hi, col, {"trained": "Trained", "untrained": "Untrained", "shifted": "Time shifted"}[k] if i == 0 else None)
    rows(ax, [c.capitalize() for c in cues])
    ax.set_title("Attention against acoustic cues", pad=20)
    ax.set_xlabel("Rank correlation within a clip")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 0.98), ncols=3, frameon=False, handletextpad=0.3, columnspacing=1.0, borderpad=0.1)
    save(fig, "fig4_fusion")


if __name__ == "__main__":
    Path("figures").mkdir(exist_ok=True)
    for f in (fig_masking, fig_manipulation, fig_humans, fig_fusion):
        f()

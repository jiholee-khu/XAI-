"""Fill the result tables in README.md and report/report.md from results/, then render report/report.pdf.

Tables sit between <!-- table:name --> and <!-- /table --> so no number is copied by hand.
"""
import os
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd

R = Path("results")
MODELS = {"egemaps": "eGeMAPS + LR", "wav2vec2": "wav2vec 2.0", "hubert": "HuBERT", "wavlm": "WavLM"}
DATA = {"ravdess": "RAVDESS", "crema5": "CREMA-D"}
f2 = lambda v: f"{v:.2f}".replace("-0.00", "0.00")
f3 = lambda v: f"{v:.3f}".replace("-0.000", "0.000")


def md(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join([":--"] + ["--:"] * (len(head) - 1)) + "|"]
                     + ["| " + " | ".join(r) + " |" for r in rows])


def study1():
    S = pd.read_csv(R / "summary_study1.csv").set_index(["dataset", "model"])
    rows = []
    for d, dn in DATA.items():
        for m, mn in MODELS.items():
            if (d, m) in S.index:
                s = S.loc[(d, m)]
                rows.append([f"{dn}, {mn}", f2(s.uar), f3(s.energy_total), f"{f3(s.energy_side_effect)} ({s.side_effect_share:.0%})",
                             f3(s.energy_cue), f3(s.energy_smooth_mask), f3(s.pitch_total), f3(s.pitch_side_effect), f3(s.pitch_cue)])
    return md(["", "UAR", "Energy: total", "Energy: side effect", "Energy: cue", "Energy: smooth mask", "Pitch: total", "Pitch: side effect", "Pitch: cue"], rows)


def study1_short():
    S = pd.read_csv(R / "summary_study1.csv").set_index(["dataset", "model"])
    return md(["", "UAR", "Energy mask: total drop", "of which side effect", "Energy: cue-specific", "Pitch: cue-specific"],
              [[f"{dn}, {mn}", f2(s.uar), f3(s.energy_total), f"{s.side_effect_share:.0%}", f3(s.energy_cue), f3(s.pitch_cue)]
               for d, dn in DATA.items() for m, mn in MODELS.items() for s in [S.loc[(d, m)]]])


def verdict():
    G = pd.read_csv(R / "summary_energy_vs_pitch.csv")
    cell = lambda g: "{} / {} / {}".format(*(int(c.sum()) for c in (
        (g.p_holm < 0.05) & (g.energy_minus_pitch > 0), (g.p_holm < 0.05) & (g.energy_minus_pitch < 0), g.p_holm >= 0.05)))
    kinds = {"total": "Total drops (usual practice)", "cue specific": "Cue-specific parts", "smooth mask": "Smooth energy mask against flat pitch"}
    return md(["Models where energy / pitch / neither is reliably ahead", *DATA.values()],
              [[n] + [cell(G[(G.dataset == d) & (G.kind == k)]) for d in DATA] for k, n in kinds.items()])


def noise():
    U = pd.read_csv(R / "noise_uar.csv").set_index(["dataset", "model", "condition"])["drop"]
    T = pd.read_csv(R / "noise_tests.csv").set_index(["test", "dataset", "model"])
    test = lambda *k: "{:+.3f}\u00a0[{:.3f},\u00a0{:.3f}]".format(*T.loc[k, ["diff", "lo", "hi"]]) + ("*" if T.loc[k, "p_holm"] < 0.05 else "")
    return md(["", "Whole mask", "Pauses only", "Speech only", "H1: pauses minus speech", "H2: extra drop with added noise"],
              [[f"{dn}, {mn}", *(f3(U[(d, m, c)]) for c in ("energy_smooth", "pauses_raised", "speech_flattened")),
                test("H1", d, m), test("H2", d, m) if d == "ravdess" else ""] for d, dn in DATA.items() for m, mn in MODELS.items()])


def study2():
    U = pd.read_csv(R / "study2_cue_use.csv").set_index(["responder", "group", "kind"])
    A = pd.read_csv(R / "study2_alignment.csv").set_index("responder")
    names = {"listeners": "Listeners", **MODELS}
    v = lambda r, g, k: f3(U.loc[(r, g, k), "r2"])
    return md(["", "UAR", "Pitch alone", "Loudness alone", "Pitch unique", "Loudness unique", "Agreement with listeners", "Same, within emotion"],
              [[names[r], f2(A.loc[r, "uar"]), v(r, "pitch", "alone"), v(r, "loudness", "alone"), v(r, "pitch", "unique"), v(r, "loudness", "unique"),
                "" if r == "listeners" else f2(A.loc[r, "r_corrected"]), "" if r == "listeners" else f2(A.loc[r, "r_within_corrected"])]
               for r in names if r in A.index])


def study3():
    D = pd.read_csv(R / "study3_removal.csv").set_index("condition")
    v = lambda k: f"{D.loc[k, 'drop']:.3f} [{D.loc[k, 'drop_lo']:.3f}, {D.loc[k, 'drop_hi']:.3f}]"
    ops = [("Retrained without the modality", "text only, retrained", "audio only, retrained")]
    ops += [(n, f"audio removed: {k}", f"text removed: {k}") for n, k in (("Mean training vector", "mean vector"), ("Random other clip", "random clip"), ("Zero vector", "zero vector"))]
    ops += [("Silence / mask tokens", "audio removed: silence", "text removed: mask tokens")]
    return md(["How the modality is removed", "Audio importance", "Text importance"], [[n, v(a), v(t)] for n, a, t in ops])


TABLES = {"study1": study1, "study1_short": study1_short, "verdict": verdict, "noise": noise, "study2": study2, "study3": study3}
for doc in (Path("README.md"), Path("report/report.md")):
    s = re.sub(r"(<!-- table:(\w+) -->\n).*?(<!-- /table -->)", lambda m: m[1] + "\n" + TABLES[m[2]]() + "\n\n" + m[3], doc.read_text(), flags=re.S)
    doc.write_text(s)

subprocess.run(["pandoc", "report.md", "-f", "gfm+tex_math_dollars", "-t", "html5", "-s", "--mathml", "--embed-resources", "--css", "style.css",
                "--metadata", "pagetitle=What does a masking drop measure?", "-o", "report.html"], cwd="report", check=True)
chrome = os.environ.get("CHROME") or next((c for c in map(shutil.which, ("google-chrome", "chromium", "chromium-browser")) if c), None)
if chrome:
    subprocess.run([chrome, "--headless", "--no-sandbox", "--no-pdf-header-footer", "--print-to-pdf=report/report.pdf",
                    Path("report/report.html").resolve().as_uri()], check=True, stderr=subprocess.DEVNULL)
else:
    print("No Chrome found (set CHROME to its path), so report.pdf was not rebuilt. report/report.html is up to date.")

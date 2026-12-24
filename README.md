# What does a masking drop measure?

Auditing perturbation-based explanations of speech emotion recognition.

A common way to explain a speech emotion model is to mask an acoustic cue, such as pitch or loudness, and read the accuracy drop as "the model relied on this cue". This project tests that reading. Every mask is paired with a control that applies the same signal processing but **leaves the cue in place**.

**[Read the report (PDF)](report/report.pdf)** · [Markdown version](report/report.md)

![Accuracy drop under energy and pitch masks, split into side effect and cue-specific part](figures/fig1_masking.png)

## Findings

1. **Most of the "energy" effect is a side effect.** With loudness put back, the Hilbert-envelope mask still causes 61% to 72% of its drop, across 2 corpora and 4 model families. The pitch mask (PSOLA) has almost no side effect.
2. **Controls change the conclusion.** By total drops, energy beats pitch for every model on both corpora. With controls, that advantage disappears on RAVDESS and shrinks on CREMA-D, where it remains for some models.
3. **Listeners do not favour pitch where models favour loudness.** On 7,441 clips with about 10 listener votes each, loudness explains more of the votes than pitch does (R² 0.24 against 0.11), as it does for the models.
4. **Modality importance has the same flaw.** In a text-audio model, the importance of audio is 0.03 or 0.23 UAR depending on how the audio is removed. When text and audio conflict, the model follows the text 52% of the time and the audio 22%.

## Results at a glance

Drop in unweighted average recall (UAR), six emotions, chance 0.17. The total drop is the sum of the side effect and the cue-specific part.

<!-- table:study1 -->

|  | UAR | Energy: total | Energy: side effect | Energy: cue | Energy: smooth mask | Pitch: total | Pitch: side effect | Pitch: cue |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| RAVDESS, eGeMAPS + LR | 0.54 | 0.240 | 0.147 (61%) | 0.094 | 0.082 | 0.174 | -0.012 | 0.187 |
| RAVDESS, wav2vec 2.0 | 0.78 | 0.457 | 0.330 (72%) | 0.128 | 0.185 | 0.169 | -0.007 | 0.176 |
| RAVDESS, HuBERT | 0.77 | 0.387 | 0.249 (64%) | 0.138 | 0.150 | 0.147 | 0.009 | 0.138 |
| RAVDESS, WavLM | 0.81 | 0.421 | 0.283 (67%) | 0.138 | 0.135 | 0.170 | 0.009 | 0.162 |
| CREMA-D, eGeMAPS + LR | 0.54 | 0.222 | 0.155 (70%) | 0.068 | 0.121 | 0.065 | -0.006 | 0.072 |
| CREMA-D, wav2vec 2.0 | 0.72 | 0.503 | 0.315 (63%) | 0.188 | 0.405 | 0.130 | 0.008 | 0.122 |
| CREMA-D, HuBERT | 0.72 | 0.510 | 0.359 (70%) | 0.151 | 0.432 | 0.100 | 0.011 | 0.089 |
| CREMA-D, WavLM | 0.75 | 0.538 | 0.359 (67%) | 0.180 | 0.217 | 0.149 | 0.003 | 0.146 |

<!-- /table -->

<!-- table:verdict -->

| Models where energy / pitch / neither is reliably ahead | RAVDESS | CREMA-D |
|:--|--:|--:|
| Total drops (usual practice) | 4 / 0 / 0 | 4 / 0 / 0 |
| Cue-specific parts | 0 / 1 / 3 | 2 / 0 / 2 |
| Smooth energy mask against flat pitch | 0 / 1 / 3 | 4 / 0 / 0 |

<!-- /table -->

Confidence intervals, corrected p-values and all other conditions are in [`results/`](results) and in the report.

## Method in brief

| Mask | What it does | Control: same processing, cue kept |
|:--|:--|:--|
| Pitch (PSOLA, WORLD) | Resynthesise with a flat F0 contour | Resynthesise with the original contour |
| Energy (Hilbert) | Divide by the Hilbert envelope | Divide, then multiply the loudness contour back |
| Energy (smooth) | Divide by a 16 Hz envelope until as flat as the Hilbert mask | None: a plain gain with no resynthesis, compared with Hilbert at equal strength |

- **Data:** RAVDESS (1,056 clips, 24 speakers), CREMA-D (7,441 clips, 91 speakers, about 10 voice-only listener responses per clip), MELD (text and audio, 4 emotions).
- **Models:** eGeMAPS functionals and frozen wav2vec 2.0, HuBERT and WavLM, each with a linear probe; a cross-attention text-audio fusion model for MELD.
- **Evaluation:** speaker-independent folds, layer and regularisation chosen on training speakers only, 10,000-draw speaker-clustered bootstrap, Holm correction over all Study 1 contrasts.
- **Checks:** unit tests confirm on synthetic speech that every mask removes its cue and every control keeps it.

## Reproduce

```bash
pip install -e ".[ssl,dev]" && pytest

python scripts/get_data.py ravdess crema meld       # needs git-lfs, about 2.5 GB, nothing is redistributed here
for d in ravdess crema5; do for m in egemaps wav2vec2 hubert wavlm; do
  python scripts/extract.py $d $m && python scripts/study1_masking.py $d $m
done; done
python scripts/manipulation_check.py ravdess && python scripts/manipulation_check.py crema5
python scripts/sensitivity.py && python scripts/summarise.py
for m in egemaps wav2vec2 hubert wavlm; do python scripts/extract.py crema $m original; done
python scripts/study2_humans.py egemaps wav2vec2 hubert wavlm
python scripts/meld_features.py && python scripts/study3_conflict.py
python scripts/make_figures.py && python scripts/build_report.py   # needs pandoc, and Chrome for the PDF
```

Everything above runs on a 4-core CPU in a few hours. With a GPU, the same audit can be run on encoders fine-tuned end to end:

```bash
python scripts/finetune_gpu.py --dataset ravdess --model wavlm
```

The fine-tuning script is covered by an end-to-end test with a tiny encoder. Fine-tuned results are not part of the report yet.

## Layout

```
src/ser_audit/   perturb.py (masks and controls), features.py, probes.py, stats.py, masking.py, human.py, fusion.py
scripts/         one script per study, plus data download, figures and report
tests/           manipulation checks, statistics, leakage, padding, modality-swap recovery
results/         every number in the report as CSV
```

## Background

This started as a two-person course project on explainable AI. That version concluded that its model relied on energy rather than pitch, from 50 test clips and a Hilbert-envelope mask. The present version is a rewrite that re-tests those conclusions on public data with controls.

RAVDESS is licensed CC BY-NC-SA 4.0, CREMA-D under ODbL and MELD under GPL-3.0. The CREMA-D authors ask users to [register](https://github.com/CheyneyComputerScience/CREMA-D#access).

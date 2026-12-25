# What does a masking drop measure?

**Auditing perturbation-based explanations of speech emotion recognition**

A common way to explain a speech emotion model is to mask an acoustic cue, such as pitch or loudness, and read the accuracy drop as "the model relied on this cue". But masking also damages the rest of the signal. This project pairs each mask with a control that applies the same processing and **leaves the cue in place**, then asks how much of the drop is left to explain.

> **Takeaway:** an accuracy drop under masking is not evidence that a model used the cue until the same processing has been tested with the cue left in place.

📄 **[Report (PDF)](report/report.pdf)** · [Markdown](report/report.md)

![Accuracy drop under energy and pitch masks, split into side effect and cue-specific part](figures/fig1_masking.png)

*Drop in unweighted average recall (UAR) with 95% intervals. Blue is what a masking study would report. Orange is the drop that remains when the cue is put back.*

## Findings

1. **Most of the "energy" effect is a side effect.** With loudness restored, a Hilbert-envelope energy mask still causes 61% to 72% of its drop, across 2 corpora and 4 models. The pitch mask has almost no side effect.
2. **Controls change the conclusion.** By total drops, energy beats pitch in 8 of 8 comparisons. With controls, energy is not reliably ahead for any model on RAVDESS. On CREMA-D it is ahead for two or four of the four models, depending on the control.
3. **Noise is only part of the reason the corpora differ.** Relative to speech, CREMA-D is 13 dB noisier, and the smooth energy mask amplifies that noise. Two predictions were [committed before the test](https://github.com/jiholee-khu/XAI-/commit/474479b), and each held for only one of two models.
4. **Listeners do not rely on pitch where models rely on loudness.** Over 7,441 clips with about 10 listeners each, loudness explains more of the listeners' votes than pitch does (R² 0.24 against 0.11). The models show the same order.
5. **Modality importance has the same flaw.** In a text-audio model, removing the audio costs 0.03 or 0.23 UAR depending only on how it is removed.

<!-- table:study1_short -->

|  | UAR | Energy mask: total drop | of which side effect | Energy: cue-specific | Pitch: cue-specific |
|:--|--:|--:|--:|--:|--:|
| RAVDESS, eGeMAPS + LR | 0.54 | 0.240 | 61% | 0.094 | 0.187 |
| RAVDESS, wav2vec 2.0 | 0.78 | 0.457 | 72% | 0.128 | 0.176 |
| RAVDESS, HuBERT | 0.77 | 0.387 | 64% | 0.138 | 0.138 |
| RAVDESS, WavLM | 0.81 | 0.421 | 67% | 0.138 | 0.162 |
| CREMA-D, eGeMAPS + LR | 0.54 | 0.222 | 70% | 0.068 | 0.072 |
| CREMA-D, wav2vec 2.0 | 0.72 | 0.503 | 63% | 0.188 | 0.122 |
| CREMA-D, HuBERT | 0.72 | 0.510 | 70% | 0.151 | 0.089 |
| CREMA-D, WavLM | 0.75 | 0.538 | 67% | 0.180 | 0.146 |

<!-- /table -->

*Six emotions, chance UAR 0.17. The [report](report/report.md) has every contrast with intervals and corrected p-values.*

## Method

| Mask | Operation | Control with the cue kept |
|:--|:--|:--|
| Pitch (PSOLA or WORLD) | Resynthesise with a flat F0 contour | Resynthesise with the original contour |
| Energy (Hilbert) | Divide by the Hilbert envelope | The same, then multiply the loudness contour back |
| Energy (smooth) | Divide by a slow 16 Hz envelope | None. A plain gain, matched to the Hilbert mask in strength |

- **Data:** RAVDESS (1,056 clips, 24 speakers), CREMA-D (7,441 clips, 91 speakers), MELD (text and audio).
- **Models:** eGeMAPS features and frozen wav2vec 2.0, HuBERT and WavLM encoders, each with a linear probe. A cross-attention fusion model for MELD.
- **Statistics:** speaker-independent nested cross-validation, speaker-clustered paired bootstrap, Holm correction.

## Limitations

- The encoders are frozen. A fine-tuning script is included, but its results are not reported yet.
- Neither energy mask is free of side effects, so the two energy estimates are best read as a range.
- Most of the disagreement between the two corpora is still unexplained.
- The listener analysis is correlational. Listeners heard only the original clips.

## Reproduce

```bash
pip install -e ".[ssl,dev]"
pytest                               # masks remove their cue, controls keep it, no speaker leakage
python scripts/get_data.py           # RAVDESS, CREMA-D and MELD, about 2.5 GB, needs git-lfs
bash scripts/run_all.sh              # every result, table and figure, several hours on a 4-core CPU
```

To run the same audit on an encoder fine-tuned end to end (GPU):

```bash
python scripts/finetune_gpu.py --dataset ravdess --model wavlm
```

```
src/ser_audit/   masks and controls, features, probes, statistics, one module per study
scripts/         data download, feature extraction, studies, figures, report
tests/           manipulation checks, statistics, leakage, fusion model
results/         the numbers behind every table and figure
report/          the write-up
```

## Background and data

This began as a two-person course project on explainable AI, which concluded from 50 test clips that its model relied on energy rather than pitch. This version is a rewrite that puts that conclusion to the test.

Audio files are not included. The download script fetches them from their original sources. RAVDESS is licensed CC BY-NC-SA 4.0, CREMA-D under ODbL and MELD under GPL-3.0. The CREMA-D authors ask users to [fill in a short form](https://github.com/CheyneyComputerScience/CREMA-D#access).

# What Does a Masking Drop Measure? Auditing Perturbation-Based Explanations of Speech Emotion Recognition

Jiho Lee · December 2026

## Abstract

Masking an acoustic cue and reading the accuracy drop as reliance on that cue is a common way to explain speech emotion recognition models. The drop also contains whatever damage the masking operation does to the rest of the signal. This report pairs each mask with a control that applies the same signal processing but leaves the cue in place. Across two corpora and four model families, 61% to 72% of the drop caused by a Hilbert-envelope energy mask remains when the loudness contour is put back. Judged by total drops, energy matters more than pitch in all eight comparisons. With controls, that advantage disappears on RAVDESS and shrinks on CREMA-D, where it remains for some models. A follow-up experiment with predictions stated in advance finds that background noise raised by the mask explains this difference between corpora only in part, and only for one model. The same problem appears one level up: in a text-audio fusion model, the estimated importance of audio ranges from 0.03 to 0.23 in unweighted average recall depending only on how the audio is removed. Listener data from CREMA-D do not support the idea that people rely on pitch where models rely on loudness. Masking results should be reported together with a cue-preserving control.

## 1. Introduction

Perturbation is an intuitive way to explain a speech model. Flatten the pitch contour, flatten the loudness, see which one hurts. Pastor et al. (2024) use perturbations of this kind to explain speech classifiers at the level of words and paralinguistic features. The general weakness of the approach is well known outside speech: removing a feature also moves the input off the training distribution, so the drop mixes lost information with model surprise (Hooker et al., 2019; Covert et al., 2021).

This project began as a course project that ran into exactly this weakness without noticing it. That version fine-tuned a RoBERTa and wav2vec 2.0 fusion model and drew three conclusions:

1. The model relies on energy more than on pitch, because masking energy hurt more.
2. The model therefore differs from people, who rely on pitch.
3. Cross-attention concentrates where pitch changes sharply.

The first came from 50 test clips, the second from no listener data, and the third from two example plots. The three studies below re-test them with controls, public data and uncertainty estimates.

## 2. Methods

### 2.1 Data

**RAVDESS** (Livingstone and Russo, 2018): 1,056 clips from 24 actors. **CREMA-D** (Cao et al., 2014): 7,441 clips from 91 actors, each rated by about 10 people who heard the audio alone. One clip with an all-zero waveform is excluded. Both corpora are reduced to the six emotions they share (neutral, happy, sad, angry, fearful, disgust). Study 1 needs every clip under every condition, so it uses five of the twelve CREMA-D sentences (2,723 clips, all 91 speakers). **MELD** (Poria et al., 2019) supplies text and audio for Study 3, with the four classes of the first version (neutral, joy, sadness, anger) and the official splits capped per class: 3,366 training, 436 development and 1,219 test clips.

### 2.2 Models

Study 1 and Study 2 use four feature sets, each with a logistic regression probe: the 88 eGeMAPS functionals (Eyben et al., 2016), and mean-pooled hidden states of frozen wav2vec 2.0, HuBERT and WavLM base encoders (Baevski et al., 2020; Hsu et al., 2021; S. Chen et al., 2022). Folds are split by speaker (six folds). The encoder layer and the regularisation strength are chosen by inner cross-validation on training speakers, on original audio only.

### 2.3 Masks and controls

| Mask | Operation | Control |
|:--|:--|:--|
| Pitch, PSOLA | Resynthesise with F0 fixed at the clip mean | Resynthesise with the original F0 |
| Pitch, WORLD | Vocode with F0 fixed at the clip mean | Vocode with the original F0 |
| Energy, Hilbert | Divide by the Hilbert envelope (used in the first version) | The same, then multiply by the original 16 Hz loudness contour |
| Energy, smooth | Divide by a 16 Hz envelope, three passes | None. Compared with Hilbert at equal mask strength |

For each pair, the total drop splits exactly into two parts:

$$\underbrace{\mathrm{UAR}_{\text{original}}-\mathrm{UAR}_{\text{mask}}}_{\text{total}}=\underbrace{\mathrm{UAR}_{\text{original}}-\mathrm{UAR}_{\text{control}}}_{\text{side effect}}+\underbrace{\mathrm{UAR}_{\text{control}}-\mathrm{UAR}_{\text{mask}}}_{\text{cue specific}}$$

The number of passes in the smooth mask was set by how much loudness variation it leaves, not by model accuracy. Within speech, the frame-level loudness contour varies by about 6.2 dB in original clips, 0.2 to 0.3 dB after the Hilbert mask and 0.4 to 0.6 dB after the smooth mask.

### 2.4 Statistics

The metric is unweighted average recall (UAR, chance 0.167). Intervals are 95% percentile intervals from 10,000 bootstrap draws that resample speakers. All conditions share the same draws, so differences are paired. The Study 1 contrasts were written after a small pilot (eGeMAPS on RAVDESS) and before the full runs. The pilot showed that the smooth mask was weaker than the Hilbert mask, which is why its strength is matched here. The study was not preregistered. Holm correction runs over all contrasts in Study 1, and analyses added later are labelled exploratory. For the follow-up in Section 3.2, the hypothesis, predictions and tests were committed to the repository before any model was run on the new conditions.

## 3. Results

### 3.1 Most of the "energy" effect is not about energy

*The energy mask is mostly a distortion.* With loudness restored, the Hilbert operation still costs 0.147 to 0.359 UAR, which is 61% to 72% of its total effect (Holm-adjusted p ≤ 0.01 for every model and corpus). PSOLA is close to neutral: with pitch kept, UAR changes by 0.012 or less. Comparing the two total drops therefore compares a cue plus a large distortion with a cue alone.

![Total drop, side effect and cue-specific part](../figures/fig1_masking.png)

**Figure 1.** Drop in UAR under the energy mask (left) and the pitch mask (right). Bars are 95% intervals.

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

**Table 1.** Drops in UAR. "Side effect" is the drop with the cue still present, with its share of the total in brackets.

*The features confirm it.* Figure 2 shows how far each operation moves each group of eGeMAPS features. The Hilbert mask shifts voice quality, spectrum and timing at least as much as loudness. The smooth mask moves loudness by about the same amount and the rest less.

![Feature displacement per condition](../figures/fig2_manipulation.png)

**Figure 2.** Mean absolute shift of eGeMAPS features, in standard deviations of the original clips.

*The ranking of cues depends on the control and on the corpus.* By total drops, energy beats pitch for every model on both corpora. Two controlled estimates tell a different story (Table 2). On RAVDESS neither gives energy an advantage for any model, and for eGeMAPS pitch is ahead. On CREMA-D energy stays ahead, reliably for two or four of the four models depending on the estimate, though by a smaller margin than the total drops suggest.

<!-- table:verdict -->

| Models where energy / pitch / neither is reliably ahead | RAVDESS | CREMA-D |
|:--|--:|--:|
| Total drops (usual practice) | 4 / 0 / 0 | 4 / 0 / 0 |
| Cue-specific parts | 0 / 1 / 3 | 2 / 0 / 2 |
| Smooth energy mask against flat pitch | 0 / 1 / 3 | 4 / 0 / 0 |

<!-- /table -->

**Table 2.** Number of models for which one cue is reliably more important than the other (Holm-adjusted p < 0.05). This comparison was added after the contrasts in Table 1 were seen and is exploratory.

*The two controlled estimates do not always agree.* The smooth mask is a pure gain, so it involves no resynthesis to control for. On RAVDESS it gives about the same answer as the cue-specific part of the Hilbert mask (0.08 to 0.19 against 0.09 to 0.14). On CREMA-D it gives 0.40 for wav2vec 2.0 and 0.43 for HuBERT, two to three times the cue-specific part. Applying the gain once instead of three times, which amplifies pauses less, recovers only about 0.03. WavLM, which was pre-trained on speech mixed with noise, loses only 0.22. This suggested that background noise plays a part, which Section 3.2 tests.

*Vocoder choice matters too.* WORLD resynthesis with the original pitch costs up to 0.120 UAR, against 0.012 or less for PSOLA. A pitch result from WORLD alone would be overstated. (WORLD was run for all models on RAVDESS and for eGeMAPS on CREMA-D.)

*Masked is not the same as gone.* When probes are trained and tested on Hilbert-masked audio, UAR recovers to 0.57 to 0.71 for the encoders, against 0.72 to 0.81 on original audio. Most of the emotion information survives the mask. The test-time drop says more about a mismatch with the training data than about information that was only in that cue.

*Sensitivity.* On RAVDESS with eGeMAPS, varying the contour cutoff (8, 16, 32 Hz) and the classifier (logistic regression, RBF SVM) moves the side-effect share between 33% and 74%. It never reaches zero, but its exact size depends on these choices.

### 3.2 Is it background noise? Only in part

Flattening loudness lifts pauses to the level of speech, and any background noise with them. CREMA-D is the noisier corpus: its quietest frames lie 21 dB below speech level, against 35 dB on RAVDESS. This could explain why the smooth mask hurts wav2vec 2.0 and HuBERT so much more on CREMA-D. The hypothesis led to two predictions for these two models:

- **H1.** On CREMA-D, raising the pauses alone, with speech untouched, costs more than flattening the speech alone, with pauses untouched.
- **H2.** Adding noise with the level and spectral slope of CREMA-D pauses to RAVDESS makes the smooth mask more harmful there. The probe is trained on noisy clips in this case, as a CREMA-D probe is.

<!-- table:noise -->

|  | Whole mask | Pauses only | Speech only | H1: pauses minus speech | H2: extra drop with added noise |
|:--|--:|--:|--:|--:|--:|
| RAVDESS, eGeMAPS + LR | 0.082 | 0.034 | 0.043 | -0.010 [-0.044, 0.026] | -0.003 [-0.045, 0.041] |
| RAVDESS, wav2vec 2.0 | 0.185 | 0.141 | 0.101 | +0.041 [0.008, 0.076] | -0.013 [-0.063, 0.037] |
| RAVDESS, HuBERT | 0.150 | 0.093 | 0.075 | +0.017 [-0.015, 0.050] | +0.081 [0.039, 0.121]* |
| RAVDESS, WavLM | 0.135 | 0.098 | 0.088 | +0.010 [-0.016, 0.036] | +0.018 [-0.010, 0.045] |
| CREMA-D, eGeMAPS + LR | 0.121 | 0.101 | 0.079 | +0.022 [0.002, 0.044] |  |
| CREMA-D, wav2vec 2.0 | 0.405 | 0.281 | 0.219 | +0.062 [0.036, 0.089]* |  |
| CREMA-D, HuBERT | 0.432 | 0.288 | 0.268 | +0.020 [-0.003, 0.044] |  |
| CREMA-D, WavLM | 0.217 | 0.166 | 0.140 | +0.026 [0.008, 0.044]* |  |

<!-- /table -->

**Table 3.** Drop in UAR under the smooth mask and its two halves, and the two tests with 95% intervals. An asterisk marks Holm-adjusted p < 0.05 over all twelve tests.

*Each prediction held for one of the two models.* H1 held for wav2vec 2.0 but not clearly for HuBERT, where the two halves cost about the same. H2 held for HuBERT but not for wav2vec 2.0, where added noise changed nothing. Even for HuBERT, the noise accounts for 0.081 of a 0.282 gap between the corpora. Noise is therefore a partial explanation at best, and most of the gap remains open.

*Pauses still matter.* Raising the pauses alone gives 42% to 83% of the whole drop in every model and corpus, although the loudness contour of speech is intact. A smooth energy mask is thus not a measure of how loudness varies in speech. It is not a pure side effect either, because the contrast between speech and pause is itself part of the loudness contour. The two halves also overlap: in seven of eight cases they add up to more than the drop of the whole mask.

*The ranking once more.* With pauses left alone, flat speech can be compared with flat pitch (exploratory, Holm-corrected over eight comparisons). Pitch is then ahead for all four models on RAVDESS. On CREMA-D energy is ahead for wav2vec 2.0 and HuBERT, and the other two models show no difference. This agrees with the cue-specific parts in Table 2 on which models favour energy.

### 3.3 Listeners do not rely on pitch more than models do

![Variance explained by pitch and loudness](../figures/fig3_listeners.png)

**Figure 3.** Cross-validated variance in responses explained by pitch or loudness features, alone (left) and on top of all other cues (right).

<!-- table:study2 -->

|  | UAR | Pitch alone | Loudness alone | Pitch unique | Loudness unique | Agreement with listeners | Same, within emotion |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Listeners | 0.40 | 0.111 | 0.241 | 0.009 | 0.011 |  |  |
| eGeMAPS + LR | 0.52 | 0.153 | 0.429 | 0.029 | 0.075 | 0.54 | 0.32 |
| wav2vec 2.0 | 0.71 | 0.080 | 0.240 | 0.011 | 0.033 | 0.63 | 0.35 |
| HuBERT | 0.71 | 0.074 | 0.224 | 0.007 | 0.031 | 0.62 | 0.33 |
| WavLM | 0.74 | 0.072 | 0.213 | 0.012 | 0.034 | 0.64 | 0.35 |

<!-- /table -->

**Table 4.** Listener votes and model probabilities on the same 7,441 clips. Agreement is the correlation with listener votes, corrected for listener reliability.

Loudness explains more of the listeners' votes than pitch does (R² 0.24 against 0.11). The encoders show the same ordering. On top of all other cues, pitch and loudness add about equally little for listeners (difference -0.002, 95% interval -0.009 to 0.008), while for every model loudness adds more. There is no sign that people lean on pitch where models lean on loudness.

Models also differ from listeners in a way that accuracy hides. They recover the intended emotion more often (0.52 to 0.74, against 0.40 for single listeners and 0.44 for their majority vote). That comparison favours the models, which were trained on labelled clips from the same corpus. Once the intended emotion is accounted for, their agreement with listeners is weak (0.32 to 0.35). Matching acted labels is not the same as hearing what listeners hear.

These are associations, not interventions. The wav2vec 2.0 and HuBERT inputs are normalised to unit variance, so those models cannot see overall level at all, and yet loudness features still explain their output. Loudness travels with other properties of the voice.

### 3.4 The same problem in text-audio fusion

![Modality importance and attention](../figures/fig4_fusion.png)

**Figure 4.** Left: importance of each modality under five ways of removing it. Right: how attention relates to acoustic cues within a clip.

A cross-attention model (RoBERTa text features query WavLM audio features) was trained on MELD with five seeds and reaches 0.614 UAR (chance 0.25).

<!-- table:study3 -->

| How the modality is removed | Audio importance | Text importance |
|:--|--:|--:|
| Retrained without the modality | 0.028 [0.012, 0.044] | 0.139 [0.116, 0.163] |
| Mean training vector | 0.060 [0.043, 0.076] | 0.214 [0.191, 0.239] |
| Random other clip | 0.082 [0.067, 0.096] | 0.288 [0.266, 0.313] |
| Zero vector | 0.127 [0.108, 0.145] | 0.305 [0.282, 0.330] |
| Silence / mask tokens | 0.230 [0.211, 0.248] | 0.359 [0.334, 0.385] |

<!-- /table -->

**Table 5.** Drop in UAR when a modality is removed, with 95% intervals from resampling 264 dialogues.

*Removal method.* Replacing the audio with silence, as the first version did, makes audio look eight times as important as retraining without it (0.230 against 0.028). Text ranks above audio under every method, so the ordering is safe here but the magnitudes are not.

*Conflict.* To see which modality wins, the text of one clip was paired with the audio of another clip with a different label. The model followed the text in 52% of cases, the audio in 22% and neither in 26%. The control here is a swap between clips with the same label, which did not hurt accuracy (0.654 against 0.631), so swapping by itself is harmless. The preference for text is weakest when the text says sadness: 53% of followed cases, against 79% when it says neutral. This fits recent reports of text dominance in audio language models (J. Chen et al., 2026), here in a small model where both modalities are trained together.

*Attention.* Attention does track pitch level (rank correlation 0.126) and loudness (0.185) within a clip. For loudness, an untrained attention layer already reaches 0.111, so more than half of that needs no learning. The correlation with pitch *change*, which the first version reported, is 0.034: above chance, but too small to describe what the model does. Attention is not meaningless, though. Deleting the most attended fifth of the frames moves the predicted probability by 0.092, against 0.025 for random frames.

## 4. What changed from the first version

| First version | This version |
|:--|:--|
| Energy matters more than pitch | Always true of total drops. With controls, not on RAVDESS, and on CREMA-D by a smaller margin |
| People rely on pitch, the model on energy | Not supported. Listener votes follow loudness more closely than pitch, as model outputs do |
| Attention peaks where pitch changes | Correlation 0.03. Attention follows loudness and pitch level more than pitch change |
| Audio importance measured with silent audio | In the new fusion model, silence gives eight times the drop that retraining gives |

## 5. Limitations

- **Frozen encoders.** The probes sit on frozen encoders, while the first version fine-tuned its model. A script for the same audit on fine-tuned encoders is included and tested, but it needs a GPU and its results are not reported here.
- **No clean energy mask.** Side effects and cue effects need not add up independently. On CREMA-D the Hilbert mask brings encoders close to chance (0.21), which can compress the cue-specific part, while the smooth mask also raises pauses and the noise in them (Section 3.2). The estimates are best read as a range.
- **Two corpora disagree.** Background noise explains part of the difference for HuBERT and none for wav2vec 2.0. The corpora also differ in sentences, actors, recording and the share of pauses (33% of CREMA-D audio against 17%), none of which was isolated.
- **Added noise is synthetic.** It matches the level and slope of CREMA-D pauses, not their full character.
- **Listeners heard original audio only.** Study 2 is correlational for people. A causal comparison would need listeners to rate the masked clips.
- **Acted speech.** RAVDESS and CREMA-D use fixed sentences spoken by actors. MELD is scripted television.
- **Related work.** The literature search behind this report was brief and is not a systematic review.

## 6. Recommendations

1. Report a cue-preserving control next to every mask, and subtract it.
2. Check what the mask does to other features before looking at the model.
3. Use at least two operations for the same cue. If they disagree, the result is about the operation.
4. For whole modalities, include a retrained unimodal baseline.

## References

- Baevski, A., Zhou, H., Mohamed, A., and Auli, M. (2020). wav2vec 2.0: A framework for self-supervised learning of speech representations. *NeurIPS*.
- Cao, H., Cooper, D. G., Keutmann, M. K., Gur, R. C., Nenkova, A., and Verma, R. (2014). CREMA-D: Crowd-sourced emotional multimodal actors dataset. *IEEE Transactions on Affective Computing*, 5(4), 377-390.
- Chen, J., Guo, Z., Chun, J., Wang, P., Perrault, A., and Elsner, M. (2026). Do audio LLMs really LISTEN, or just transcribe? Measuring lexical vs. acoustic emotion cues reliance. *EACL*.
- Chen, S., et al. (2022). WavLM: Large-scale self-supervised pre-training for full stack speech processing. *IEEE Journal of Selected Topics in Signal Processing*, 16(6), 1505-1518.
- Covert, I., Lundberg, S., and Lee, S.-I. (2021). Explaining by removing: A unified framework for model explanation. *Journal of Machine Learning Research*, 22(209), 1-90.
- Eyben, F., et al. (2016). The Geneva minimalistic acoustic parameter set (GeMAPS) for voice research and affective computing. *IEEE Transactions on Affective Computing*, 7(2), 190-202.
- Hooker, S., Erhan, D., Kindermans, P.-J., and Kim, B. (2019). A benchmark for interpretability methods in deep neural networks. *NeurIPS*.
- Hsu, W.-N., et al. (2021). HuBERT: Self-supervised speech representation learning by masked prediction of hidden units. *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, 29, 3451-3460.
- Livingstone, S. R., and Russo, F. A. (2018). The Ryerson audio-visual database of emotional speech and song (RAVDESS). *PLoS ONE*, 13(5), e0196391.
- Pastor, E., Koudounas, A., Attanasio, G., Hovy, D., and Baralis, E. (2024). Explaining speech classification models via word-level audio segments and paralinguistic features. *EACL*.
- Poria, S., Hazarika, D., Majumder, N., Naik, G., Cambria, E., and Mihalcea, R. (2019). MELD: A multimodal multi-party dataset for emotion recognition in conversations. *ACL*.

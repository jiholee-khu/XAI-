#!/usr/bin/env bash
# Rebuild every result, table and figure. Run scripts/get_data.py first.
# Features are cached in cache/, so an interrupted run picks up where it stopped.
set -euo pipefail
cd "$(dirname "$0")/.."

encoders="wav2vec2 hubert wavlm"
masks="original pitch_psola_sham pitch_psola energy_hilbert energy_hilbert_restored energy_smooth energy_smooth_gated"
world="pitch_world_sham pitch_world"      # for the encoders, on RAVDESS only

# features
for d in ravdess crema5; do python scripts/extract.py $d egemaps; done
python scripts/extract.py crema egemaps original
for m in $encoders; do
  python scripts/extract.py crema $m original
  python scripts/extract.py ravdess $m $masks $world
  python scripts/extract.py crema5 $m $masks
done
for m in egemaps $encoders; do        # noise follow-up
  python scripts/extract.py ravdess $m pauses_raised speech_flattened noisy noisy_energy_smooth
  python scripts/extract.py crema5 $m pauses_raised speech_flattened
done
python scripts/meld_features.py

# studies
for d in ravdess crema5; do
  python scripts/manipulation_check.py $d
  for m in egemaps $encoders; do python scripts/study1_masking.py $d $m; done
done
python scripts/sensitivity.py
python scripts/noise_check.py egemaps $encoders
python scripts/noise_context.py
python scripts/study2_humans.py egemaps $encoders
python scripts/study3_conflict.py

# tables, figures, report (needs pandoc, and Chrome for the PDF)
python scripts/summarise.py
python scripts/make_figures.py
python scripts/build_report.py

# Speech Emotion Recognition

Engineering thesis project: automatic emotion recognition from speech audio,
based on hand-engineered acoustic features and classical / deep learning
models. Six emotions: angry, disgust, fear, happy, neutral, sad.

## Project scope

1. Custom acoustic feature extraction (231 features: MFCC, pitch/F0, energy,
   spectral descriptors, jitter/shimmer) — `src/features/`
2. Classical baselines (SVM, Random Forest) and a CNN on mel-spectrograms
   (with and without SpecAugment) — `src/models/`
3. Speaker-independent evaluation, bootstrap confidence intervals, error
   analysis, cross-lingual tests — `src/evaluation/`
4. A Gradio demo for uploading or recording audio — `app/`

## Datasets

| dataset | language | role |
|---|---|---|
| RAVDESS | English | training / validation / test (speaker-independent split) |
| CREMA-D | English | training / validation / test (split by actor, stratified by gender) |
| EMO-DB | German | cross-lingual test only, never used for training or tuning |
| nEMO | Polish | cross-lingual test only (5 classes: no disgust in the corpus) |

Two training setups are compared: RAVDESS only, and RAVDESS + CREMA-D. The
RAVDESS actors keep the same split in both, so the RAVDESS test actors never
enter training.

## Results (macro F1)

CNN rows are mean ± std over 3 seeds. Test CIs are 95% bootstrap intervals over
actors (whole actors are resampled). The RAVDESS test set has only 4 actors, so
its intervals are only indicative. "–": not evaluated.

| Trained on | Model | Validation | Test RAVDESS [95% CI] | Test CREMA-D [95% CI] | EMO-DB | nEMO |
|---|---|---|---|---|---|---|
| RAVDESS | SVM | 0.472 | 0.560 [0.459; 0.609] | – | 0.359 | 0.118 |
| RAVDESS | Random Forest | 0.466 | 0.512 [0.409; 0.585] | – | 0.384 | 0.149 |
| RAVDESS | CNN | 0.593 ± 0.003 | 0.607 [0.583; 0.614] | – | 0.363 ± 0.031 | 0.185 ± 0.009 |
| RAVDESS | CNN + SpecAugment | 0.579 ± 0.046 | 0.625 [0.578; 0.648] | – | 0.388 ± 0.007 | 0.200 ± 0.024 |
| RAVDESS + CREMA-D | SVM | 0.536 | 0.402 [0.326; 0.473] | 0.547 [0.493; 0.595] | 0.321 | 0.282 |
| RAVDESS + CREMA-D | Random Forest | 0.484 | 0.357 [0.284; 0.405] | 0.521 [0.479; 0.562] | 0.225 | 0.186 |
| RAVDESS + CREMA-D | CNN | 0.576 ± 0.002 | 0.566 [0.507; 0.625] | 0.577 [0.536; 0.615] | 0.359 ± 0.034 | 0.337 ± 0.029 |
| RAVDESS + CREMA-D | CNN + SpecAugment | 0.595 ± 0.003 | 0.651 [0.593; 0.705] | 0.607 [0.562; 0.646] | 0.421 ± 0.067 | 0.318 ± 0.010 |

Main findings: on the CREMA-D test (14 actors) the CNN with SpecAugment is
better than SVM, Random Forest and the plain CNN; on RAVDESS (4 actors) the
differences between models are not conclusive. All models lose a lot on German
and Polish speech (chance is 0.17 for EMO-DB and 0.20 for nEMO), and adding
CREMA-D hurts SVM and RF on RAVDESS but helps the CNN on nEMO. Details:
`results/summary_final.md`, `results/f1_per_class_comparison.png`,
`results/f1_per_class_cremad.png`, `results/confusion_grid.png`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

Put the datasets in `data/raw/ravdess`, `data/raw/cremad` (with
`VideoDemographics.csv`), `data/raw/emodb` and `data/raw/nemo` (the `samples`
folder).

## Running

Scripts are run as modules from the project root.

RAVDESS only:

```bash
python -m src.data.build_index --datasets ravdess
python -m src.data.splits
python -m src.data.preprocess
python -m src.features.build_features
python -m src.models.baseline
python -m src.models.train_cnn --run-name cnn_noaug               # add --augment, --seed N
python -m src.evaluation.test_eval                                # test set: once!
```

RAVDESS + CREMA-D (separate files with the `_combined` suffix):

```bash
python -m src.data.build_index --datasets ravdess cremad --output data/metadata/index_combined.csv
python -m src.data.splits --combined
python -m src.data.preprocess --index data/metadata/index_combined.csv
python -m src.features.build_features --index data/metadata/index_combined.csv --output-dir data/features_combined
python -m src.models.baseline --dataset combined
python -m src.models.train_cnn --dataset combined --run-name cnn_noaug_combined
python -m src.evaluation.test_eval --dataset combined
```

Cross-lingual tests (`--target emodb` or `nemo`):

```bash
python -m src.data.build_index --datasets emodb --output data/metadata/index_emodb.csv
python -m src.data.preprocess --index data/metadata/index_emodb.csv
python -m src.features.build_features --index data/metadata/index_emodb.csv --output-dir data/features_emodb
python -m src.evaluation.cross_lingual --target emodb
```

Tables and figures, error analysis, demo:

```bash
python -m src.evaluation.bootstrap [--dataset combined --subset ravdess]
python -m src.evaluation.test_report [--dataset combined]
python -m src.evaluation.error_analysis [--dataset combined]
python -m src.evaluation.report
python -m app.demo
```

## Repository layout

```
data/
  raw/         # original datasets (not tracked in git)
  processed/   # resampled/normalized audio (not tracked)
  features*/   # feature tables and mel-spectrograms (not tracked)
  metadata/    # index and split CSVs (tracked — small, needed for repro)
src/
  data/        # filename parsers, index building, preprocessing, splits
  features/    # feature extraction
  models/      # SVM/RF, CNN, training, predictors
  evaluation/  # test evaluation, bootstrap, error analysis, final report
app/           # Gradio demo
notebooks/     # exploratory data analysis
results/       # tables, plots, experiment logs (tracked)
models/        # trained models (not tracked)
tests/
```

## Limitations

- Test sets are small in actors (4 in RAVDESS, 14 in CREMA-D), so differences of
  a few hundredths in F1 are not reliable.
- All clips are cut or padded to 3 s; all corpora are acted speech.
- The causes of the drop on German and Polish speech (language, recording
  conditions, acting style) were not separated.

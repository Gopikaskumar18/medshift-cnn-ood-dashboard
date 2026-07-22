# Explainable CNN for Medical Image Shift Detection (ISIC 2019)

Detects when a skin-lesion classifier is looking at out-of-distribution (OOD)
input — a different scanner, different lighting — so those predictions can be
flagged as unreliable instead of silently trusted.

**Dashboard:** https://public.tableau.com/views/MedshiftDashboardCNN/AverageOODScoreNormalvsShiftedImages

---

## Headline finding

Under simulated acquisition shift, the classifier's accuracy fell **27 points**
while its confidence fell only **6**.

| | ID (normal) | Shifted | change |
|---|---|---|---|
| Accuracy | 75.6% | **48.3%** | −27.4 pts |
| Mean confidence | 85.2% | 79.5% | −5.7 pts |
| Mean OOD score | 22.3 | 31.1 | +8.9 |

The majority-class baseline is 50.8% — predicting NV every time. **On shifted
images the model scores below that baseline**, meaning it has essentially no
useful skill, while still reporting 79.5% average confidence.

Measured as a calibration gap (confidence minus accuracy), the model is
overconfident by 9.6 points on normal images and **31.2 points** on shifted
ones — the gap more than triples.

Softmax confidence gives almost no warning. The Mahalanobis OOD score does.

---

## Problem

CNNs trained on medical images fail *silently*. When acquisition conditions
change, the model keeps producing confident predictions, and that confidence
looks identical to confidence on data it actually understands. In a clinical
setting, a confident-but-wrong prediction nobody checks can cause harm.

> Can we detect when the classifier is seeing shifted images, and treat those
> predictions as unreliable?

The deliverable is not a better classifier. It is a **safety layer that knows
when the classifier should not be trusted.**

---

## Data and model

**Dataset.** ISIC 2019 skin lesion classification, 8 diagnostic classes
(AK, BCC, BKL, DF, MEL, NV, SCC, VASC), 25,331 images.

Heavily imbalanced — NV is 50.8% of the data while DF is 0.94% and VASC 1.0%,
a 54:1 ratio between most and least common class. All splits are stratified;
class proportions match to four decimal places across train, ID and OOD.

**Model.** ResNet-18 with ImageNet-pretrained weights, final FC layer replaced
with an 8-class head and fine-tuned. Transfer learning is what makes this
feasible — the dataset is far too small to train a CNN from scratch.

**Splits.** 17,731 train / 3,800 ID test / 3,800 OOD test. Training further
splits its own pool into 14,184 fit / 3,547 validation, never touching the test
sets.

**Training.** 5 epochs, Adam at 1e-4, batch size 32, cross-entropy.
Best validation accuracy 77.1%.

Worth noting in the training curve: validation loss bottomed at epoch 3 (0.6702)
and rose through epochs 4 and 5 while accuracy kept improving. Rising loss
alongside rising accuracy means confidence is drifting away from correctness —
the model is becoming miscalibrated even as it gets more accurate. That is the
same failure mode this project exists to detect, visible before any shift is
applied.

---

## Method

### Simulated distribution shift

ID and OOD test sets are drawn from the same pool. What makes one "OOD" is the
transform applied at feature-extraction time: fixed brightness ×1.4, contrast
×1.4, and Gaussian blur at sigma 2.0. Same lesions, shifted appearance.

The shift is **deterministic** by design. A real scanner change is a systematic
difference, not a random one, so applying a fixed transform is more faithful to
the premise than sampling a random jitter per image — and it makes every
reported score reproducible across runs.

Shift strength is exposed as CLI flags, so sensitivity to shift magnitude can be
tested deliberately rather than left implicit.

### Mahalanobis OOD score

1. Pass each image through the trained ResNet and take the 512-dim penultimate
   feature vector — the model's own compressed representation.
2. Fit a Gaussian to the **ID features only** (mean μ, covariance Σ). OOD data
   never informs the definition of "normal", or the evaluation is circular.
3. Score each feature vector by its distance from that distribution:

   ```
   OOD_score(z) = sqrt( (z − μ)ᵀ Σ⁻¹ (z − μ) )
   ```

Mahalanobis distance measures distance *relative to the shape of the data*: a
small step in a direction where normal data is tight counts as far; a large step
along a naturally spread direction counts as near.

Distance is measured in **feature space, not pixel space** — that is where the
model's actual perception lives. Pixel distance would flag every brightness
change as strange whether or not it troubles the model.

**Fit check.** The mean ID Mahalanobis distance is 22.28 against √512 = 22.63.
For a well-fit Gaussian in *d* dimensions the mean distance should sit near √d,
confirming the covariance estimate is not degenerate.

---

## Results

| | value |
|---|---|
| Mean OOD score, ID split | 22.28 (sd 3.98) |
| Mean OOD score, shifted split | 31.15 (sd 6.82) |
| **OOD-detection AUROC** | **0.888** |
| Threshold at ID 95th percentile | 29.59 |
| Flag rate at that threshold | 53.0% of shifted, 5.0% of normal |

AUROC 0.888 means that given one normal and one shifted image, the score ranks
them correctly about 89% of the time. At a 5% false-alarm rate the detector
catches just over half of shifted images.

### Density model comparison

| Density model | AUROC |
|---|---|
| Single pooled Gaussian, empirical covariance | 0.888 |
| Per-class Gaussians, shared covariance (Lee et al., 2018) | 0.891 |

Per-class Gaussians — the standard methodological refinement — move AUROC by
0.003. The simpler pooled model is used as the default since the added
complexity buys nothing measurable here.

What *does* move the result is shift magnitude. Separation is highly sensitive
to how strongly the input is perturbed, which is the main caveat on any single
AUROC figure reported for a simulated shift.

---

## Dashboard

`results/medshift_results_with_preds.csv` feeds the Tableau views.

**Average OOD Score: ID vs Shifted.** Shifted images sit clearly higher
(31.1 vs 22.3), confirming the detector registers the shift.

**Confidence vs OOD Score.** Scatter of every image — x: OOD score, y: softmax
confidence, colour: correct/incorrect. Confidence stays high across the whole
range while the density of incorrect points rises with the score. High OOD score
is a warning that a confident prediction may still be wrong.

**Accuracy by split.** 75.6% vs 48.3% against a 50.8% majority baseline — the
clearest single view of the silent-failure problem.

Read these as a **trend, not a clean cutoff**. There are correct predictions at
high OOD scores and errors at low ones; the score shifts the odds, it does not
partition the data.

### Output columns

| column | meaning |
|---|---|
| `image` | filename |
| `true_label` | ground-truth class ID (0–7) |
| `split` | `id` or `ood_shifted` |
| `ood_score` | Mahalanobis distance from the ID distribution |
| `pred_label` | predicted class ID |
| `pred_conf` | softmax probability of the predicted class |
| `correct` | 1 if prediction matches truth |

---

## Running it

```bash
pip install -r requirements.txt

# 1. Consolidate class folders -> images/ + isic_labels.csv
python -m src.preprocess_isic_from_folders \
    --raw_dir data/raw/isic2019 --out_dir data/processed/isic2019

# 2. Partition train / ID / OOD  -- must run before training
python -m src.split_id_ood

# 3. Fine-tune ResNet-18 (reads train_labels.csv, never touches test splits)
python -m src.train --epochs 5 --batch_size 32

# 4. Extract 512-dim features; OOD split gets the shift
python -m src.extract_features

# 5. Mahalanobis scores + AUROC
python -m src.compute_mahalanobis
python -m src.compute_mahalanobis --per_class   # compare density models

# 6. Attach predictions, confidence, correctness
python -m src.add_predictions
```

Then open `results/medshift_results_with_preds.csv` in Tableau.

### Three constraints

**Step 2 must precede step 3.** `split_id_ood.py` owns the partition and
`train.py` reads it, so the model never sees a test image. `train.py` raises an
error if any training image appears in a held-out split.

**Steps 4 and 6 must use identical shift parameters** (`--brightness`,
`--contrast`, `--blur_sigma`), or OOD scores and predictions would describe
different versions of the same image. Defaults match, and both scripts route
through `src/transforms.py` so the preprocessing is defined exactly once.

**`--per_class` overwrites `medshift_results.csv`.** Re-run step 5 without the
flag before step 6 if you want the pooled-Gaussian scores in the dashboard.

Useful flags: `--class_weights` on `train.py` weights the loss inversely to
class frequency, which helps with the NV imbalance. On Apple Silicon, the device
line in `train.py`, `extract_features.py` and `add_predictions.py` can be
pointed at MPS for a substantial speedup.

---

## Known limitations

- **The shift is simulated.** The method transfers, but a real new scanner may
  move features in ways brightness and blur do not capture. Validating on a
  genuinely different acquisition source is the necessary next step — and
  because separation is sensitive to shift magnitude, any AUROC from a simulated
  shift should be read as indicative rather than definitive.
- **"Explainable" is operational, not pixel-level.** A stakeholder can see *why*
  a case was flagged (its score, and where it falls relative to normal), but
  there is no Grad-CAM showing *which regions* drove the decision.
- **Class imbalance is not corrected by default.** Splits are stratified, but
  training uses unweighted loss unless `--class_weights` is passed. Rare classes
  are under-served, and the ID Gaussian is skewed toward NV.
- **Half of shifted images still slip through** at a 5% false-alarm threshold.
  In a clinical deployment the threshold would move to favour sensitivity and
  accept more false alarms, since a missed unreliable prediction costs more than
  an unnecessary human check.

---

## Repo layout

```
src/
  preprocess_isic_from_folders.py   raw folders -> images/ + labels CSV
  split_id_ood.py                   train / ID / OOD partition (run first)
  datasets.py                       ISICDataset
  models.py                         ResNet-18 with 8-class head
  transforms.py                     all preprocessing, shared across scripts
  train.py                          fine-tuning loop
  extract_features.py               512-dim penultimate features
  compute_mahalanobis.py            OOD scores + AUROC
  add_predictions.py                predictions, confidence, correctness
results/                            output CSVs for Tableau
```

All image preprocessing lives in `src/transforms.py` and is routed through a
single `get_transform_for_split()` call, so the ID and OOD pipelines cannot
diverge between scripts.
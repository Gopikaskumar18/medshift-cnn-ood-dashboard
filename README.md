# Explainable CNN for Medical Image Shift Detection (ISIC 2019)

Detects when a skin-lesion classifier is looking at out-of-distribution (OOD)
input — a different scanner, different lighting — so those predictions can be
flagged as unreliable instead of silently trusted.

**Dashboard:** https://public.tableau.com/views/MedshiftDashboardCNN/AverageOODScoreNormalvsShiftedImages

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
(AK, BCC, BKL, DF, MEL, NV, SCC, VASC), ~25k images.

Heavily imbalanced: NV is roughly half the data, while DF and VASC have only
tens of images. All splits are stratified to preserve class proportions.

**Model.** ResNet-18 with ImageNet-pretrained weights, final FC layer replaced
with an 8-class head and fine-tuned. Transfer learning is what makes this
feasible — the dataset is far too small to train a CNN from scratch.

**Splits.** 70% train / 15% ID test / 15% OOD test (3,800 images each test split).

---

## Method

### Simulated distribution shift

The ID and OOD test sets are drawn from the same pool. What makes one "OOD" is
the transform applied at feature-extraction time: fixed brightness ×1.4,
contrast ×1.4, and Gaussian blur at sigma 2.0. Same lesions, shifted appearance.

The shift is **deterministic**. A scanner change is a systematic difference, so
modelling it with a fixed transform is both more faithful and reproducible than
sampling a random jitter per image.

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

---

## Results

| | value |
|---|---|
| Mean OOD score, ID split | 22.3 |
| Mean OOD score, shifted split | 25.6 |
| OOD-detection AUROC | **0.688** |
| Flag rate at ID 95th-percentile threshold | 20.7% of shifted, 5.0% of normal |

Shifted images do score higher, but the distributions overlap substantially.
AUROC ≈ 0.69 means that given one normal and one shifted image, the score ranks
them correctly about 69% of the time — real signal, modest separation.

### The density model is not the bottleneck

| Density model | AUROC |
|---|---|
| Single pooled Gaussian, empirical covariance | 0.688 |
| Per-class Gaussians, shared covariance (Lee et al., 2018) | 0.690 |
| Single Gaussian, Ledoit–Wolf shrinkage | 0.681 |

The obvious "next step" — per-class Gaussians — changes nothing. That is the
useful finding: the limit is not the density estimate. A ResNet trained with
augmentation is already fairly robust to brightness and blur, so the simulated
shift barely moves the representation. Raising separation requires a shift that
actually changes the features: a different real acquisition source, a held-out
class, or a stronger corruption.

---

## Dashboard

`results/medshift_results_with_preds.csv` feeds two Tableau views.

**Average OOD Score: ID vs Shifted.** Shifted images sit measurably higher,
confirming the detector registers the shift.

**Confidence vs OOD Score.** Scatter of every image — x: OOD score, y: softmax
confidence, colour: correct/incorrect. The model stays confident across the
range, and errors become relatively more common as the score rises. High OOD
score is a warning that a confident prediction may still be wrong.

Note the honest reading: this is a **trend, not a clean cutoff.** There are
correct predictions at high scores and errors at low ones.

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

# 2. Partition train / ID / OOD  -- MUST run before training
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

### Two constraints

**Step 2 must precede step 3.** `split_id_ood.py` owns the partition;
`train.py` reads it. Training first would leak test images into training.
`train.py` raises an error if that happens.

**Steps 4 and 6 must use identical shift parameters** (`--brightness`,
`--contrast`, `--blur_sigma`) or scores and predictions will describe different
images. Defaults match; both route through `src/transforms.py`.

Useful flags: `--class_weights` on `train.py` weights the loss inversely to
class frequency, which helps with the NV imbalance.

---

## Known limitations

- **The shift is simulated.** The method transfers, but a real new scanner may
  move features in ways ColorJitter and blur do not capture. Validating on a
  genuinely different acquisition source is the necessary next step.
- **"Explainable" is operational, not pixel-level.** A stakeholder can see *why*
  a case was flagged (its score, and where it falls relative to normal), but
  there is no Grad-CAM showing *which regions* drove the decision.
- **Class imbalance is not corrected by default.** Splits are stratified, but
  training uses unweighted loss unless `--class_weights` is passed. Rare classes
  are under-served, and the ID Gaussian is skewed toward NV.
- **Separation is modest.** AUROC 0.688. See the density-model table above for
  why, and what would actually move it.

See `CHANGES.md` for the bugs fixed in this version and their effect on the
earlier reported numbers.

---

## Repo layout

```
src/
  preprocess_isic_from_folders.py   raw folders -> images/ + labels CSV
  split_id_ood.py                   train / ID / OOD partition (run first)
  datasets.py                       ISICDataset
  models.py                         ResNet-18 with 8-class head
  transforms.py                     ALL preprocessing, shared across scripts
  train.py                          fine-tuning loop
  extract_features.py               512-dim penultimate features
  compute_mahalanobis.py            OOD scores + AUROC
  add_predictions.py                predictions, confidence, correctness
results/                            output CSVs for Tableau
```

`transforms.py` exists because the ID/OOD preprocessing was previously defined
twice and drifted. Defining it once makes that class of bug impossible.

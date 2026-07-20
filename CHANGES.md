# Fixes applied

Five issues, ranked by impact on the conclusions.

---

## 1. `add_predictions.py` never applied the simulated shift — CRITICAL

**Before.** One clean transform was defined and used for both splits:

```python
id_logits  = get_logits_for_split(id_csv,  img_dir, model)
ood_logits = get_logits_for_split(ood_csv, img_dir, model)   # clean images
```

Feature extraction *did* apply the shift, so every OOD row in
`medshift_results_with_preds.csv` carried an `ood_score` from a **shifted**
image but a `pred_conf` and `correct` from the **clean** version of that same
image.

**Why it matters.** The project's headline finding — the model stays confident
on shifted inputs, and errors rise with OOD score — was not supported by the
data, because the model never saw a shifted image when those predictions were
made. The "Confidence vs OOD Score" chart plotted two different images per point.

**After.** Both scripts route through `src/transforms.get_transform_for_split()`,
so the score and the prediction always describe the same image. **The dashboard
must be rebuilt from the regenerated CSV.**

---

## 2. Test-set leakage between `train.py` and `split_id_ood.py`

**Before.** Both scripts wrote `train_labels.csv`. `train.py` ran its own 80/20
split of the *full* dataset; `split_id_ood.py` wrote a 70/15/15 split. In README
order (train → split), the model trained on 80% of everything and the test sets
were later carved from that same pool.

**Why it matters.** A large share of "test" images were seen during training,
inflating accuracy and the dense high-confidence cluster in the scatter plot.

**After.** `split_id_ood.py` owns the partition and runs first. `train.py` reads
`train_labels.csv`, splits only *within* it for validation (writing
`train_fit_labels.csv` / `train_val_labels.csv`), and raises an error if any
training image appears in a test split.

---

## 3. `.squeeze()` could silently corrupt the feature matrix

**Before.** `feats = feats.squeeze()` on a `(B, 512, 1, 1)` tensor.

`squeeze()` with no argument drops *every* size-1 dimension. Verified behaviour:

| batch | raw shape | `flatten(1)` | old `squeeze()` |
|---|---|---|---|
| 1 | (1, 512, 1, 1) | (1, 512) | **(512,)** |
| 24 | (24, 512, 1, 1) | (24, 512) | (24, 512) |
| 64 | (64, 512, 1, 1) | (64, 512) | (64, 512) |

3,800 images at batch size 64 leaves a final batch of 24, so this never fired —
luck, not design. Any split size leaving a final batch of one would break the
concatenation.

**After.** `feats.flatten(1)`, plus assertions that the feature count matches the
CSV row count and the width is 512.

---

## 4. The simulated shift was random and unseeded

**Before.** `ColorJitter(brightness=0.4, contrast=0.4)` samples a factor per
image, and `GaussianBlur(kernel_size=5)` samples sigma from 0.1–2.0 by default.
Every rerun produced different features and different OOD scores.

**After.** `DeterministicShift` applies fixed brightness 1.4, contrast 1.4 and
sigma 2.0. A scanner change is a *systematic* difference, so a fixed transform
is both more faithful to the premise and reproducible. Strength is exposed as
CLI flags so shift magnitude can be varied deliberately.

---

## 5. Reporting and repo hygiene

- `compute_mahalanobis.py` now reports **AUROC** and a candidate operating
  threshold, not just group means. Means overlap heavily; AUROC is what tells
  you whether a *single* image can be classified.
- Added `--per_class` (Lee et al., 2018) and `--covariance ledoit` so the
  density-model choice is testable rather than asserted.
- Fail-loud checks: merge completeness, duplicate `(image, split)` keys,
  feature/CSV alignment.
- `.gitignore` for `.DS_Store`, `.idea/`, `__pycache__`, large artifacts.
- `requirements.txt` added.
- `torch.load(..., weights_only=True)`.

---

## Measured: the density model is not the bottleneck

Run against the existing feature files:

| Density model | AUROC |
|---|---|
| Single pooled Gaussian, empirical covariance (original) | 0.688 |
| Per-class Gaussians, shared covariance (Lee et al., 2018) | 0.690 |
| Single Gaussian, Ledoit–Wolf shrinkage | 0.681 |

The per-class variant — the obvious "next step" — changes nothing. That is the
useful finding: the limit is not the density estimate, it is that a ResNet
trained with augmentation is already robust to brightness and blur, so the
simulated shift barely moves the features. Raising separation requires a shift
that actually changes the representation: a different real acquisition source,
a held-out class, or a stronger corruption.

At an ID 95th-percentile threshold (29.66), the detector flags 20.7% of shifted
images and 5.0% of normal ones.

---

## Run order

```bash
python -m src.preprocess_isic_from_folders --raw_dir data/raw/isic2019 --out_dir data/processed/isic2019
python -m src.split_id_ood                 # must run BEFORE train
python -m src.train --epochs 5
python -m src.extract_features
python -m src.compute_mahalanobis          # add --per_class to compare
python -m src.add_predictions
```

`extract_features.py` and `add_predictions.py` must be given the **same**
`--brightness`, `--contrast` and `--blur_sigma`, or scores and predictions will
again describe different images. Defaults match.

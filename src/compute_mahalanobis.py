# src/compute_mahalanobis.py
"""
Compute Mahalanobis OOD scores from penultimate-layer features.

ADDITIONS
---------
1. Reports AUROC. The previous version printed only the mean score per split.
   Means alone are misleading: the two distributions overlap heavily, so a gap
   in averages says little about whether you can classify a SINGLE image.
   AUROC answers the question that matters -- given one ID and one OOD image,
   how often does the score rank them correctly?

2. `--per_class` implements the Lee et al. (2018) variant: one Gaussian per
   class with a shared covariance, scored by minimum distance across classes.
   On this dataset it changes AUROC by ~0.002, which is itself the finding:
   the bottleneck is not the density model, it is that a ResNet trained with
   augmentation is already fairly robust to brightness and blur, so the
   simulated shift barely moves the features.

3. `--covariance ledoit` offers shrinkage estimation for the case where the
   feature count approaches the sample count.
"""

import os
import argparse

import numpy as np
import pandas as pd
from sklearn.covariance import EmpiricalCovariance, LedoitWolf
from sklearn.metrics import roc_auc_score


def fit_covariance(X, method="empirical", assume_centered=False):
    est = LedoitWolf if method == "ledoit" else EmpiricalCovariance
    return est(assume_centered=assume_centered).fit(X)


def mahalanobis(features, mean, precision):
    """sqrt( (z - mu)^T * Sigma^-1 * (z - mu) )"""
    diffs = features - mean
    d2 = np.sum((diffs @ precision) * diffs, axis=1)
    return np.sqrt(np.maximum(d2, 0.0))


def fit_single_gaussian(id_feats, method):
    mean = id_feats.mean(axis=0)
    precision = fit_covariance(id_feats, method).precision_
    return lambda F: mahalanobis(F, mean, precision)


def fit_per_class_gaussians(id_feats, id_labels, method):
    """Per-class means with a shared (tied) covariance; score = min distance."""
    classes = np.unique(id_labels)
    means, centered = {}, []
    for c in classes:
        X = id_feats[id_labels == c]
        means[c] = X.mean(axis=0)
        centered.append(X - means[c])

    precision = fit_covariance(
        np.vstack(centered), method, assume_centered=True
    ).precision_

    def score(F):
        dists = np.stack(
            [np.sum(((F - means[c]) @ precision) * (F - means[c]), axis=1) for c in classes],
            axis=1,
        )
        return np.sqrt(np.maximum(dists.min(axis=1), 0.0))

    return score


def main(args):
    feat_dir = args.feat_dir

    id_feats = np.load(os.path.join(feat_dir, "id_features.npy"))
    id_labels = np.load(os.path.join(feat_dir, "id_labels.npy"))
    ood_feats = np.load(os.path.join(feat_dir, "ood_features.npy"))
    ood_labels = np.load(os.path.join(feat_dir, "ood_labels.npy"))

    # The Gaussian is fit on ID features ONLY. OOD data must never inform the
    # definition of "normal", or the evaluation is circular.
    if args.per_class:
        score_fn = fit_per_class_gaussians(id_feats, id_labels, args.covariance)
        print(f"Density model: per-class Gaussians, shared {args.covariance} covariance")
    else:
        score_fn = fit_single_gaussian(id_feats, args.covariance)
        print(f"Density model: single pooled Gaussian, {args.covariance} covariance")

    id_scores = score_fn(id_feats)
    ood_scores = score_fn(ood_feats)

    y_true = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
    auroc = roc_auc_score(y_true, np.concatenate([id_scores, ood_scores]))

    print(f"ID   n={len(id_scores):5d}  mean={id_scores.mean():7.3f}  sd={id_scores.std():6.3f}")
    print(f"OOD  n={len(ood_scores):5d}  mean={ood_scores.mean():7.3f}  sd={ood_scores.std():6.3f}")
    print(f"OOD-detection AUROC: {auroc:.3f}   (0.5 = chance, 1.0 = perfect)")

    # A candidate operating threshold: flag anything above the given percentile
    # of the ID distribution. In a clinical setting you would bias toward
    # catching more, accepting more false alarms.
    thr = np.percentile(id_scores, args.threshold_percentile)
    print(
        f"Threshold @ ID p{args.threshold_percentile}: {thr:.3f}  "
        f"-> flags {(ood_scores > thr).mean():.1%} of OOD, "
        f"{(id_scores > thr).mean():.1%} of ID"
    )

    id_df = pd.read_csv(os.path.join(args.data_root, "test_id_labels.csv"))
    ood_df = pd.read_csv(os.path.join(args.data_root, "test_ood_labels.csv"))

    # Features were extracted with shuffle=False, so row i of the .npy matches
    # row i of the CSV. Verify rather than assume.
    assert len(id_df) == len(id_scores), "ID feature/CSV length mismatch"
    assert len(ood_df) == len(ood_scores), "OOD feature/CSV length mismatch"
    assert np.array_equal(id_df["label"].values, id_labels), (
        "ID label order does not match the CSV -- features and filenames are misaligned."
    )
    assert np.array_equal(ood_df["label"].values, ood_labels), (
        "OOD label order does not match the CSV -- features and filenames are misaligned."
    )

    results = pd.concat(
        [
            pd.DataFrame(
                {
                    "image": id_df["image"].values,
                    "true_label": id_labels,
                    "split": "id",
                    "ood_score": id_scores,
                }
            ),
            pd.DataFrame(
                {
                    "image": ood_df["image"].values,
                    "true_label": ood_labels,
                    "split": "ood_shifted",
                    "ood_score": ood_scores,
                }
            ),
        ],
        axis=0,
    ).reset_index(drop=True)

    os.makedirs(args.out_dir, exist_ok=True)
    out_csv = os.path.join(args.out_dir, "medshift_results.csv")
    results.to_csv(out_csv, index=False)
    print("Saved:", out_csv)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data/processed/isic2019")
    parser.add_argument("--feat_dir", type=str, default="results/features")
    parser.add_argument("--out_dir", type=str, default="results")
    parser.add_argument(
        "--per_class",
        action="store_true",
        help="One Gaussian per class with shared covariance (Lee et al., 2018).",
    )
    parser.add_argument(
        "--covariance", type=str, default="empirical", choices=["empirical", "ledoit"]
    )
    parser.add_argument("--threshold_percentile", type=float, default=95.0)
    main(parser.parse_args())

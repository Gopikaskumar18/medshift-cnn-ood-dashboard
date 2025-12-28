import os
import argparse
import numpy as np
import pandas as pd
from sklearn.covariance import EmpiricalCovariance

def mahalanobis_scores(features, mean, cov_inv):
    diffs = features - mean
    # squared Mahalanobis distance
    left = diffs @ cov_inv
    d2 = np.sum(left * diffs, axis=1)
    return np.sqrt(d2)

def main(args):
    data_root = args.data_root
    feat_dir = args.feat_dir

    # Load features
    id_feats = np.load(os.path.join(feat_dir, "id_features.npy"))
    id_labels = np.load(os.path.join(feat_dir, "id_labels.npy"))
    ood_feats = np.load(os.path.join(feat_dir, "ood_features.npy"))
    ood_labels = np.load(os.path.join(feat_dir, "ood_labels.npy"))

    # For simplicity, fit a single Gaussian on ID features (all classes mixed)
    mean = id_feats.mean(axis=0)
    # Covariance & inverse
    cov_est = EmpiricalCovariance().fit(id_feats)
    cov_inv = cov_est.precision_

    # Compute scores
    id_scores = mahalanobis_scores(id_feats, mean, cov_inv)
    ood_scores = mahalanobis_scores(ood_feats, mean, cov_inv)

    # Load label CSVs for image names
    id_df = pd.read_csv(os.path.join(data_root, "test_id_labels.csv"))
    ood_df = pd.read_csv(os.path.join(data_root, "test_ood_labels.csv"))

    # Build combined results DataFrame
    id_res = pd.DataFrame({
        "image": id_df["image"].values,
        "true_label": id_labels,
        "split": "id",
        "ood_score": id_scores,
    })
    ood_res = pd.DataFrame({
        "image": ood_df["image"].values,
        "true_label": ood_labels,
        "split": "ood_shifted",
        "ood_score": ood_scores,
    })

    results = pd.concat([id_res, ood_res], axis=0).reset_index(drop=True)

    os.makedirs(args.out_dir, exist_ok=True)
    out_csv = os.path.join(args.out_dir, "medshift_results.csv")
    results.to_csv(out_csv, index=False)
    print("Saved:", out_csv)
    print(results.head())

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data/processed/isic2019")
    parser.add_argument("--feat_dir", type=str, default="results/features")
    parser.add_argument("--out_dir", type=str, default="results")
    args = parser.parse_args()
    main(args)

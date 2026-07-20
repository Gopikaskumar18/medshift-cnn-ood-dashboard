# src/split_id_ood.py
"""
Partition the dataset into train / ID-test / OOD-test.

This script OWNS the partition and must run BEFORE train.py. The ID and OOD
test sets contain the same kind of images drawn from the same pool -- what
makes one "OOD" is the transform applied later at feature-extraction time.
That is deliberate: it isolates distribution shift as the only variable.
"""

import os
import argparse

import pandas as pd
from sklearn.model_selection import train_test_split


def main(args):
    labels_path = os.path.join(args.data_root, "isic_labels.csv")
    df = pd.read_csv(labels_path)

    # Stratified so every split preserves class proportions. Necessary here:
    # NV is roughly half the dataset while DF and VASC have only tens of images,
    # so an unstratified split could leave a rare class nearly absent from a
    # test set and make the evaluation meaningless.
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=args.seed
    )
    id_df, ood_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=args.seed
    )

    # The partition must be disjoint or every downstream metric is inflated.
    sets = {"train": set(train_df["image"]), "id": set(id_df["image"]), "ood": set(ood_df["image"])}
    for a in ("train", "id"):
        for b in ("id", "ood"):
            if a < b and sets[a] & sets[b]:
                raise RuntimeError(f"{a} and {b} splits overlap by {len(sets[a] & sets[b])} images")

    train_df.to_csv(os.path.join(args.data_root, "train_labels.csv"), index=False)
    id_df.to_csv(os.path.join(args.data_root, "test_id_labels.csv"), index=False)
    ood_df.to_csv(os.path.join(args.data_root, "test_ood_labels.csv"), index=False)

    print(f"Train: {len(train_df)}   ID test: {len(id_df)}   OOD test: {len(ood_df)}")
    print("\nClass distribution (proportion of each split):")
    dist = pd.DataFrame(
        {
            "train": train_df["label"].value_counts(normalize=True),
            "id": id_df["label"].value_counts(normalize=True),
            "ood": ood_df["label"].value_counts(normalize=True),
        }
    ).sort_index()
    print(dist.round(4))
    print("\nNext step: python -m src.train  (train.py now reads train_labels.csv)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data/processed/isic2019")
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args())

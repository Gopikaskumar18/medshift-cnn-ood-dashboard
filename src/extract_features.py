# src/extract_features.py
"""
Extract 512-dim penultimate-layer features for the ID and OOD test splits.

FIXES
-----
1. `feats.squeeze()` -> `feats.flatten(1)`.
   squeeze() with no argument drops EVERY size-1 dimension. The backbone
   outputs (B, 512, 1, 1); if a final batch ever contains exactly one image
   the old code returned (512,) instead of (1, 512), which silently corrupts
   the concatenation. flatten(1) always yields (B, 512).

2. Transforms now come from src/transforms.py, shared with add_predictions.py,
   so the ID/OOD preprocessing cannot diverge between the two scripts.

3. The OOD shift is deterministic, so features and OOD scores are reproducible
   across runs.
"""

import os
import argparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.datasets import ISICDataset
from src.models import create_resnet18
from src.transforms import get_transform_for_split

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def build_backbone(model):
    """ResNet-18 minus its classification head -> (B, 512, 1, 1)."""
    return torch.nn.Sequential(*list(model.children())[:-1])


@torch.no_grad()
def extract_features(backbone, loader):
    backbone.eval()
    feats_list, labels_list = [], []
    for imgs, labels in loader:
        imgs = imgs.to(DEVICE)
        feats = backbone(imgs)          # (B, 512, 1, 1)
        feats = feats.flatten(1)        # (B, 512)  <- was .squeeze()
        feats_list.append(feats.cpu().numpy())
        labels_list.append(labels.numpy())
    return (
        np.concatenate(feats_list, axis=0),
        np.concatenate(labels_list, axis=0),
    )


def main(args):
    img_dir = os.path.join(args.data_root, "images")

    splits = {
        "id": os.path.join(args.data_root, "test_id_labels.csv"),
        "ood_shifted": os.path.join(args.data_root, "test_ood_labels.csv"),
    }

    all_df = pd.read_csv(os.path.join(args.data_root, "isic_labels.csv"))
    num_classes = all_df["label"].nunique()

    model = create_resnet18(num_classes=num_classes, pretrained=False)
    state = torch.load(args.model_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.to(DEVICE)

    backbone = build_backbone(model)

    os.makedirs(args.out_dir, exist_ok=True)

    for split, csv_path in splits.items():
        tf = get_transform_for_split(
            split,
            **(
                {}
                if split == "id"
                else dict(
                    brightness=args.brightness,
                    contrast=args.contrast,
                    blur_sigma=args.blur_sigma,
                )
            ),
        )
        print(f"[{split}] transform: {tf}")

        # shuffle=False is REQUIRED: row order here must match the CSV order so
        # that compute_mahalanobis.py can align features with image filenames.
        loader = DataLoader(
            ISICDataset(csv_path, img_dir, tf),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )

        feats, labels = extract_features(backbone, loader)

        n_rows = len(pd.read_csv(csv_path))
        assert feats.shape[0] == n_rows, (
            f"{split}: extracted {feats.shape[0]} features but the CSV has "
            f"{n_rows} rows -- ordering/alignment is broken."
        )
        assert feats.shape[1] == 512, f"{split}: expected 512 dims, got {feats.shape[1]}"

        prefix = "id" if split == "id" else "ood"
        np.save(os.path.join(args.out_dir, f"{prefix}_features.npy"), feats)
        np.save(os.path.join(args.out_dir, f"{prefix}_labels.npy"), labels)
        print(f"[{split}] saved features {feats.shape}")

    print("Saved features to", args.out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data/processed/isic2019")
    parser.add_argument("--model_path", type=str, default="models/resnet_isic_best.pt")
    parser.add_argument("--out_dir", type=str, default="results/features")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    # Shift strength -- exposed so you can test how separation responds.
    parser.add_argument("--brightness", type=float, default=1.4)
    parser.add_argument("--contrast", type=float, default=1.4)
    parser.add_argument("--blur_sigma", type=float, default=2.0)
    main(parser.parse_args())

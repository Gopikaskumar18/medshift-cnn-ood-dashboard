# src/add_predictions.py
"""
Attach model prediction, confidence and correctness to the OOD-score table.

CRITICAL FIX
------------
The previous version defined a single clean `get_eval_transform()` and applied
it to BOTH splits:

    id_logits  = get_logits_for_split(id_csv,  img_dir, model)
    ood_logits = get_logits_for_split(ood_csv, img_dir, model)   # <- clean!

So every OOD row ended up with an `ood_score` derived from the SHIFTED image
but a `pred_conf` / `correct` derived from the CLEAN image. The headline claim
-- "the model stays confident on shifted inputs" -- was not actually supported,
because the model never saw the shifted inputs when those predictions were made.

Now each split is routed through src/transforms.get_transform_for_split(), the
same function feature extraction uses, so scores and predictions always describe
the same image.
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


@torch.no_grad()
def get_logits(csv_path, img_dir, model, transform, batch_size, num_workers):
    ds = ISICDataset(csv_path, img_dir, transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model.eval()
    logits_list = []
    for imgs, _ in loader:
        imgs = imgs.to(DEVICE)
        logits_list.append(model(imgs).cpu().numpy())
    return np.concatenate(logits_list, axis=0)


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

    frames = []
    for split, csv_path in splits.items():
        # THE FIX: the OOD split gets the shift, exactly as in feature extraction.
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

        df = pd.read_csv(csv_path)
        logits = get_logits(
            csv_path, img_dir, model, tf, args.batch_size, args.num_workers
        )
        probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()

        frames.append(
            pd.DataFrame(
                {
                    "image": df["image"].values,
                    "split": split,
                    "pred_label": probs.argmax(axis=1),
                    "pred_conf": probs.max(axis=1),
                }
            )
        )

    extra = pd.concat(frames, axis=0, ignore_index=True)

    # Guard against duplicate filenames, which would multiply rows on merge.
    dupes = extra.duplicated(subset=["image", "split"]).sum()
    if dupes:
        raise RuntimeError(
            f"{dupes} duplicate (image, split) pairs -- the merge would fan out rows."
        )

    results_csv = os.path.join(args.results_dir, "medshift_results.csv")
    res_df = pd.read_csv(results_csv)

    merged = res_df.merge(extra, on=["image", "split"], how="left")

    # A silent merge failure would leave pred_label NaN, and the old code would
    # then quietly mark those rows incorrect. Fail loudly instead.
    missing = merged["pred_label"].isna().sum()
    if missing:
        raise RuntimeError(
            f"{missing} rows got no prediction after the merge. "
            "Check that medshift_results.csv and the label CSVs agree."
        )

    merged["pred_label"] = merged["pred_label"].astype(int)
    merged["correct"] = (merged["true_label"] == merged["pred_label"]).astype(int)

    out_csv = os.path.join(args.results_dir, "medshift_results_with_preds.csv")
    merged.to_csv(out_csv, index=False)

    print("Saved:", out_csv)
    summary = merged.groupby("split").agg(
        n=("image", "size"),
        accuracy=("correct", "mean"),
        mean_conf=("pred_conf", "mean"),
        mean_ood_score=("ood_score", "mean"),
    )
    print(summary.round(4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data/processed/isic2019")
    parser.add_argument("--model_path", type=str, default="models/resnet_isic_best.pt")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    # These MUST match the values used in extract_features.py.
    parser.add_argument("--brightness", type=float, default=1.4)
    parser.add_argument("--contrast", type=float, default=1.4)
    parser.add_argument("--blur_sigma", type=float, default=2.0)
    main(parser.parse_args())

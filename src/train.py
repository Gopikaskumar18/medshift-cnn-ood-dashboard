# src/train.py
"""
Fine-tune ResNet-18 on the ISIC training split.

FIX (data leakage)
------------------
The previous version ran its own 80/20 split of the FULL dataset and wrote its
result to train_labels.csv -- the same filename split_id_ood.py writes. Running
the pipeline in README order meant the model trained on 80% of everything, and
the ID/OOD test sets were later carved out of that same pool. A large share of
"test" images had been seen during training, which inflates accuracy and the
high-confidence cluster in the results.

Now:
  * split_id_ood.py runs FIRST and owns the train/id/ood partition.
  * train.py reads train_labels.csv and only ever splits WITHIN it, to make a
    validation set. It never touches the ID or OOD test images.
  * The validation file is named train_val_labels.csv so nothing is overwritten.
"""

import os
import argparse
import random

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.datasets import ISICDataset
from src.models import create_resnet18
from src.transforms import get_train_transform, get_eval_transform

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def eval_one_epoch(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        outputs = model(imgs)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * imgs.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def main(args):
    set_seed(args.seed)

    train_csv = os.path.join(args.data_root, "train_labels.csv")
    if not os.path.exists(train_csv):
        raise FileNotFoundError(
            f"{train_csv} not found.\n"
            "Run split_id_ood.py BEFORE train.py -- it owns the train/id/ood "
            "partition. Training before splitting causes test-set leakage."
        )

    train_pool = pd.read_csv(train_csv)

    # Sanity check: the training pool must not overlap the held-out test sets.
    for name in ("test_id_labels.csv", "test_ood_labels.csv"):
        path = os.path.join(args.data_root, name)
        if os.path.exists(path):
            held_out = set(pd.read_csv(path)["image"])
            overlap = held_out & set(train_pool["image"])
            if overlap:
                raise RuntimeError(
                    f"LEAKAGE: {len(overlap)} images appear in both "
                    f"train_labels.csv and {name}. Re-run split_id_ood.py."
                )

    # Split for validation WITHIN the training pool only.
    tr_df, val_df = train_test_split(
        train_pool,
        test_size=args.val_size,
        stratify=train_pool["label"],
        random_state=args.seed,
    )

    tr_path = os.path.join(args.data_root, "train_fit_labels.csv")
    val_path = os.path.join(args.data_root, "train_val_labels.csv")
    tr_df.to_csv(tr_path, index=False)
    val_df.to_csv(val_path, index=False)

    img_dir = os.path.join(args.data_root, "images")
    train_dataset = ISICDataset(tr_path, img_dir, get_train_transform())
    val_dataset = ISICDataset(val_path, img_dir, get_eval_transform())

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    # Class count comes from the full label file so the head size is stable
    # even if a rare class is absent from a particular split.
    all_df = pd.read_csv(os.path.join(args.data_root, "isic_labels.csv"))
    num_classes = all_df["label"].nunique()

    model = create_resnet18(num_classes=num_classes, pretrained=True).to(DEVICE)

    # Optional: counter the heavy class imbalance (NV is ~half the dataset).
    if args.class_weights:
        counts = tr_df["label"].value_counts().sort_index()
        weights = torch.tensor(
            (len(tr_df) / (num_classes * counts)).values, dtype=torch.float32
        ).to(DEVICE)
        criterion = nn.CrossEntropyLoss(weight=weights)
        print("Using class-weighted loss:", weights.cpu().numpy().round(3))
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path = os.path.join(args.save_dir, "resnet_isic_best.pt")

    print(f"Train: {len(tr_df)}  Val: {len(val_df)}  Classes: {num_classes}")
    print(f"Device: {DEVICE}")

    best_val_acc = 0.0
    for epoch in range(args.epochs):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = eval_one_epoch(model, val_loader, criterion)

        print(
            f"Epoch {epoch + 1}/{args.epochs} "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), ckpt_path)
            print(f"  saved best model (val_acc={val_acc:.4f})")

    print(f"Done. Best val accuracy: {best_val_acc:.4f} -> {ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data/processed/isic2019")
    parser.add_argument("--save_dir", type=str, default="models")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val_size", type=float, default=0.2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--class_weights",
        action="store_true",
        help="Weight the loss inversely to class frequency.",
    )
    main(parser.parse_args())

import os
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from src.datasets import ISICDataset
from src.models import create_resnet18

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def get_eval_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

def get_logits_for_split(csv_path, img_dir, model):
    tf = get_eval_transform()
    ds = ISICDataset(csv_path, img_dir, tf)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4)

    model.eval()
    logits_list = []
    with torch.no_grad():
        for imgs, _ in loader:
            imgs = imgs.to(DEVICE)
            out = model(imgs)          # (B, num_classes)
            logits_list.append(out.cpu().numpy())
    return np.concatenate(logits_list, axis=0)

def main(args):
    data_root = args.data_root
    img_dir = os.path.join(data_root, "images")

    # Load label splits
    id_csv  = os.path.join(data_root, "test_id_labels.csv")
    ood_csv = os.path.join(data_root, "test_ood_labels.csv")
    id_df   = pd.read_csv(id_csv)
    ood_df  = pd.read_csv(ood_csv)

    # Load trained model
    all_df = pd.read_csv(os.path.join(data_root, "isic_labels.csv"))
    num_classes = all_df["label"].nunique()

    model = create_resnet18(num_classes=num_classes, pretrained=False)
    model.load_state_dict(torch.load(args.model_path, map_location=DEVICE))
    model.to(DEVICE)

    # Get logits for both splits
    id_logits  = get_logits_for_split(id_csv,  img_dir, model)
    ood_logits = get_logits_for_split(ood_csv, img_dir, model)

    # Convert logits to probs
    id_probs  = torch.softmax(torch.from_numpy(id_logits),  dim=1).numpy()
    ood_probs = torch.softmax(torch.from_numpy(ood_logits), dim=1).numpy()

    id_pred_label  = id_probs.argmax(axis=1)
    ood_pred_label = ood_probs.argmax(axis=1)

    id_pred_conf  = id_probs.max(axis=1)   # highest class prob
    ood_pred_conf = ood_probs.max(axis=1)

    # Load existing OOD scores
    results_csv = os.path.join(args.results_dir, "medshift_results.csv")
    res_df = pd.read_csv(results_csv)

    # Merge predictions back by image+split
    id_extra = pd.DataFrame({
        "image": id_df["image"],
        "split": "id",
        "pred_label": id_pred_label,
        "pred_conf": id_pred_conf,
    })

    ood_extra = pd.DataFrame({
        "image": ood_df["image"],
        "split": "ood_shifted",
        "pred_label": ood_pred_label,
        "pred_conf": ood_pred_conf,
    })

    extra = pd.concat([id_extra, ood_extra], axis=0)

    merged = res_df.merge(extra, on=["image", "split"], how="left")

    # Add correctness flag
    merged["correct"] = (merged["true_label"] == merged["pred_label"]).astype(int)

    out_csv = os.path.join(args.results_dir, "medshift_results_with_preds.csv")
    merged.to_csv(out_csv, index=False)
    print("Saved:", out_csv)
    print(merged.head())

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data/processed/isic2019")
    parser.add_argument("--model_path", type=str, default="models/resnet_isic_best.pt")
    parser.add_argument("--results_dir", type=str, default="results")
    args = parser.parse_args()
    main(args)

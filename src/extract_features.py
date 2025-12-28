# src/extract_features.py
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

def get_id_ood_transforms():
    id_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    ood_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ColorJitter(brightness=0.4, contrast=0.4),
        transforms.GaussianBlur(kernel_size=5),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    return id_tf, ood_tf

def extract_features(backbone, loader):
    backbone.eval()
    feats_list, labels_list = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(DEVICE)
            feats = backbone(imgs)          # (B, 512, 1, 1)
            feats = feats.squeeze()         # (B, 512)
            feats_list.append(feats.cpu().numpy())
            labels_list.append(labels.numpy())
    return np.concatenate(feats_list, axis=0), np.concatenate(labels_list, axis=0)

def main(args):
    data_root = args.data_root
    img_dir = os.path.join(data_root, "images")

    id_tf, ood_tf = get_id_ood_transforms()

    id_csv = os.path.join(data_root, "test_id_labels.csv")
    ood_csv = os.path.join(data_root, "test_ood_labels.csv")

    id_dataset = ISICDataset(id_csv, img_dir, id_tf)
    ood_dataset = ISICDataset(ood_csv, img_dir, ood_tf)

    id_loader = DataLoader(id_dataset, batch_size=64, shuffle=False, num_workers=4)
    ood_loader = DataLoader(ood_dataset, batch_size=64, shuffle=False, num_workers=4)

    # Load trained classifier
    labels_df = pd.read_csv(os.path.join(data_root, "isic_labels.csv"))
    num_classes = labels_df["label"].nunique()

    model = create_resnet18(num_classes=num_classes, pretrained=False)
    model.load_state_dict(torch.load(args.model_path, map_location=DEVICE))
    model.to(DEVICE)

    # Backbone = all layers except final fc
    backbone = torch.nn.Sequential(*list(model.children())[:-1])

    # Extract features
    id_feats, id_labels = extract_features(backbone, id_loader)
    ood_feats, ood_labels = extract_features(backbone, ood_loader)

    os.makedirs(args.out_dir, exist_ok=True)
    np.save(os.path.join(args.out_dir, "id_features.npy"), id_feats)
    np.save(os.path.join(args.out_dir, "id_labels.npy"), id_labels)
    np.save(os.path.join(args.out_dir, "ood_features.npy"), ood_feats)
    np.save(os.path.join(args.out_dir, "ood_labels.npy"), ood_labels)

    print("Saved features to", args.out_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data/processed/isic2019")
    parser.add_argument("--model_path", type=str, default="models/resnet_isic_best.pt")
    parser.add_argument("--out_dir", type=str, default="results/features")
    args = parser.parse_args()
    main(args)

import os
import argparse
import shutil
import pandas as pd

CLASS_NAMES = ["AK", "BCC", "BKL", "DF", "MEL", "NV", "SCC", "VASC"]

def main(args):
    raw_dir = args.raw_dir        # data/raw/isic2019
    out_dir = args.out_dir        # data/processed/isic2019
    os.makedirs(out_dir, exist_ok=True)
    images_out_dir = os.path.join(out_dir, "images")
    os.makedirs(images_out_dir, exist_ok=True)

    rows = []
    for label_idx, cls in enumerate(CLASS_NAMES):
        cls_dir = os.path.join(raw_dir, cls)
        if not os.path.isdir(cls_dir):
            print(f"Warning: {cls_dir} not found, skipping")
            continue

        for fname in os.listdir(cls_dir):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            src = os.path.join(cls_dir, fname)
            dst = os.path.join(images_out_dir, fname)
            shutil.copyfile(src, dst)
            rows.append({"image": fname, "label": label_idx, "class_name": cls})

    df = pd.DataFrame(rows)
    labels_path = os.path.join(out_dir, "isic_labels.csv")
    df.to_csv(labels_path, index=False)
    print(f"Saved {len(df)} images to {images_out_dir}")
    print(f"Saved labels to {labels_path}")
    print("Label mapping:", {i: c for i, c in enumerate(CLASS_NAMES)})

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", type=str, default="data/raw/isic2019")
    parser.add_argument("--out_dir", type=str, default="data/processed/isic2019")
    args = parser.parse_args()
    main(args)

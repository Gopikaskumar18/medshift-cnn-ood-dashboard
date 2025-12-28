import os
import argparse
import pandas as pd
from sklearn.model_selection import train_test_split

def main(args):
    labels_path = os.path.join(args.data_root, "isic_labels.csv")
    df = pd.read_csv(labels_path)

    # 1) Split into train (70%), id_test (15%), ood_test (15%)
    train_df, temp_df = train_test_split(
        df, test_size=0.3, stratify=df["label"], random_state=42
    )
    id_df, ood_df = train_test_split(
        temp_df, test_size=0.5, stratify=temp_df["label"], random_state=42
    )

    train_df.to_csv(os.path.join(args.data_root, "train_labels.csv"), index=False)
    id_df.to_csv(os.path.join(args.data_root, "test_id_labels.csv"), index=False)
    ood_df.to_csv(os.path.join(args.data_root, "test_ood_labels.csv"), index=False)

    print("Train:", len(train_df), "ID test:", len(id_df), "OOD test:", len(ood_df))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data/processed/isic2019")
    args = parser.parse_args()
    main(args)

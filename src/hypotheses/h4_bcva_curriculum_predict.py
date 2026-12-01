#!/usr/bin/env python3
"""
H4 - export per-image BCVA predictions and aleatoric uncertainty from a
trained h4_bcva_curriculum_train.py checkpoint (thesis Table 4.11). Also used
to score an external cohort (e.g. AREDS) with a UKB-trained checkpoint by
pointing --merged-csv at an AREDS-side merged EyeQC+VA table.

Examples:
  # Use split column if present; otherwise, falls back to reproducible shuffle
  python h4_bcva_curriculum_predict.py \
      --merged-csv /data/results/h4/curr_out_hard_to_easy/ukb_eyeqc_va_merged.csv \
      --image-root /data/EyeQC \
      --checkpoint /data/results/h4/curr_out_hard_to_easy/best_model.pt \
      --out-csv /data/results/h4/curr_out_hard_to_easy/predictions.csv \
      --split val

NOTE ON DATA GOVERNANCE: --merged-csv and the resulting predictions CSV
contain per-participant identifiers derived from UK Biobank / AREDS IDs.
Under those cohorts' data use agreements, do not redistribute these files
outside your approved research environment - only aggregate summaries
(e.g. MAE by curriculum/quality-quartile) should leave that environment.
"""

import argparse
from pathlib import Path
import os
from typing import Optional, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T, models as tv_models


# -----------------------------
# Utilities
# -----------------------------
def filter_existing_images(df: pd.DataFrame, image_root: str) -> pd.DataFrame:
    """Keep only rows whose image_path exists on disk."""
    full_paths = []
    exists = []
    for p in df["image_path"].astype(str):
        fp = p if os.path.isabs(p) else os.path.join(image_root, p)
        full_paths.append(fp)
        exists.append(os.path.exists(fp))
    exists = np.asarray(exists, dtype=bool)
    n_missing = (~exists).sum()
    if n_missing > 0:
        print(f"[WARN] Dropping {n_missing} rows with missing images on disk.")
    df = df[exists].copy().reset_index(drop=True)
    return df


# -----------------------------
# Dataset & Model (same as train)
# -----------------------------
class EyeQCVADataset(Dataset):
    """
    Dataset for Visual Acuity prediction with EyeQC features.

    Expects columns:
      - image_path
      - EyeQC_* columns
      - optionally 'logmar' (if absent, y is NaN and ignored downstream)
    """

    def __init__(
        self,
        df: pd.DataFrame,
        image_root: str = "",
        transform=None,
        eyeqc_cols: Optional[List[str]] = None,
    ):
        super().__init__()
        self.df = df.reset_index(drop=True)
        self.image_root = image_root

        if "EyeQC_composite" not in self.df.columns:
            raise ValueError("DataFrame must contain 'EyeQC_composite' column.")

        if eyeqc_cols is None:
            candidate_cols = [
                "EyeQC_composite",
                "EyeQC_optics",
                "EyeQC_fov",
                "EyeQC_color",
                "EyeQC_artifacts",
                "EyeQC_semantic",
            ]
            eyeqc_cols = [c for c in candidate_cols if c in self.df.columns]
            if len(eyeqc_cols) == 0:
                raise ValueError("No EyeQC_* columns found.")
        self.eyeqc_cols = eyeqc_cols

        if transform is None:
            self.transform = T.Compose(
                [
                    T.Resize((256, 256)),
                    T.CenterCrop(224),
                    T.ToTensor(),
                    T.Normalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225]),
                ]
            )
        else:
            self.transform = transform

        self.has_label = "logmar" in self.df.columns

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = row["image_path"]
        if not os.path.isabs(img_path):
            img_path = os.path.join(self.image_root, img_path)
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image not found: {img_path}")

        with Image.open(img_path) as im:
            img = im.convert("RGB")
        img = self.transform(img)

        y = float(row["logmar"]) if self.has_label else np.nan
        eyeqc_vals = row[self.eyeqc_cols].astype(float).values.astype(np.float32)

        out = {
            "image": img,
            "eyeqc_feats": torch.from_numpy(eyeqc_vals),
            "eyeqc_composite": torch.tensor(float(row["EyeQC_composite"]),
                                            dtype=torch.float32),
        }
        if self.has_label:
            out["logmar"] = torch.tensor(y, dtype=torch.float32)
        return out


class EyeQCVAModel(nn.Module):
    """
    ResNet18 backbone + EyeQC MLP -> heteroscedastic regression head (mu, log_var)
    """

    def __init__(
        self,
        eyeqc_feat_dim: int,
        cnn_backbone: str = "resnet18",
        pretrained: bool = True,
        eyeqc_hidden_dim: int = 32,
        fusion_hidden_dim: int = 128,
    ):
        super().__init__()
        if cnn_backbone != "resnet18":
            raise NotImplementedError(f"Backbone {cnn_backbone} not supported.")

        self.backbone = tv_models.resnet18(
            weights=tv_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        )
        cnn_feature_dim = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.eyeqc_mlp = nn.Sequential(
            nn.Linear(eyeqc_feat_dim, eyeqc_hidden_dim),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(eyeqc_hidden_dim),
            nn.Linear(eyeqc_hidden_dim, eyeqc_hidden_dim),
            nn.ReLU(inplace=True),
        )

        fusion_input_dim = cnn_feature_dim + eyeqc_hidden_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, fusion_hidden_dim),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(fusion_hidden_dim),
            nn.Linear(fusion_hidden_dim, fusion_hidden_dim),
            nn.ReLU(inplace=True),
        )

        self.mu_head = nn.Linear(fusion_hidden_dim, 1)
        self.log_var_head = nn.Linear(fusion_hidden_dim, 1)

    def forward(self, x_img: torch.Tensor, x_eyeqc: torch.Tensor):
        cnn_feats = self.backbone(x_img)
        eyeqc_feats = self.eyeqc_mlp(x_eyeqc)
        fused = torch.cat([cnn_feats, eyeqc_feats], dim=1)
        fused = self.fusion(fused)
        mu = self.mu_head(fused).squeeze(1)
        log_var = self.log_var_head(fused).squeeze(1)
        return mu, log_var


# -----------------------------
# Main
# -----------------------------
def parse_args():
    ap = argparse.ArgumentParser("Export EyeQC-VA predictions with uncertainty")
    ap.add_argument("--merged-csv", type=str, required=True,
                    help="Merged CSV (e.g., ukb_eyeqc_va_merged.csv or AREDS merged)")
    ap.add_argument("--image-root", type=str, default="",
                    help="Root path prepended to image_path if relative")
    ap.add_argument("--checkpoint", type=str, required=True,
                    help="Path to best_model.pt or latest_checkpoint.pt")
    ap.add_argument("--out-csv", type=str, required=True,
                    help="Where to save predictions CSV")
    ap.add_argument("--split", type=str, default="all",
                    choices=["train", "val", "all"],
                    help="If 'split' column exists in CSV, filter by it; otherwise fallback to reproducible shuffle")
    ap.add_argument("--val-split", type=float, default=0.2,
                    help="Used only if CSV lacks a 'split' column (fallback split)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", type=str,
                    default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    print(f"[INFO] Using device: {device}")

    df = pd.read_csv(args.merged_csv)
    print(f"[INFO] Loaded merged CSV: {df.shape[0]} rows, columns={len(df.columns)}")

    # Choose split
    if "split" in df.columns:
        if args.split in ("train", "val"):
            df = df[df["split"] == args.split].reset_index(drop=True)
            print(f"[INFO] Using rows with split='{args.split}': n={df.shape[0]}")
        else:
            print("[INFO] Using all rows (split column present).")
    else:
        # Reproduce a deterministic split if none provided
        df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
        if args.split in ("train", "val"):
            n = len(df)
            n_val = int(args.val_split * n)
            val_df = df.iloc[:n_val].reset_index(drop=True)
            train_df = df.iloc[n_val:].reset_index(drop=True)
            df = train_df if args.split == "train" else val_df
            print(f"[INFO] Fallback split='{args.split}' -> n={df.shape[0]}")
        else:
            print("[INFO] No 'split' column; using all rows.")

    # Ensure images exist
    df = filter_existing_images(df, args.image_root)
    print(f"[INFO] After image existence filter: n={df.shape[0]}")

    # Build dataset/model
    dataset = EyeQCVADataset(df, image_root=args.image_root)
    eyeqc_feat_dim = dataset[0]["eyeqc_feats"].numel()

    model = EyeQCVAModel(
        eyeqc_feat_dim=eyeqc_feat_dim,
        cnn_backbone="resnet18",
        pretrained=False,  # we load weights next
    ).to(device)

    # weights_only=False: this checkpoint is one you trained yourself with
    # h4_bcva_curriculum_train.py (it embeds numpy scalars in "history" that
    # torch>=2.6's default weights_only=True refuses to unpickle) - only
    # point --checkpoint at a file you trust, e.g. one this pipeline produced.
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"[INFO] Loaded checkpoint: {args.checkpoint}")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # Predict
    rows = []
    with torch.no_grad():
        idx0 = 0
        for batch in tqdm(loader, desc="Predict"):
            imgs = batch["image"].to(device)
            eyeqc_feats = batch["eyeqc_feats"].to(device)
            mu, log_var = model(imgs, eyeqc_feats)
            mu = mu.cpu().numpy()
            log_var = log_var.cpu().numpy()
            sigma = np.sqrt(np.exp(log_var))

            sub_df = df.iloc[idx0: idx0 + len(mu)].copy()
            # optional label
            has_label = "logmar" in sub_df.columns
            y_true = sub_df["logmar"].to_numpy() if has_label else np.full(len(mu), np.nan)

            for i in range(len(sub_df)):
                rows.append({
                    "image_id": sub_df.iloc[i].get("image_id", ""),
                    "image_path": sub_df.iloc[i]["image_path"],
                    "logmar_true": float(y_true[i]) if not np.isnan(y_true[i]) else np.nan,
                    "logmar_pred": float(mu[i]),
                    "log_var": float(log_var[i]),
                    "sigma": float(sigma[i]),
                    "EyeQC_composite": float(sub_df.iloc[i]["EyeQC_composite"]),
                })
            idx0 += len(mu)

    out_df = pd.DataFrame(rows)
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"[INFO] Saved predictions to {out_path} (n={len(out_df)})")


if __name__ == "__main__":
    main()

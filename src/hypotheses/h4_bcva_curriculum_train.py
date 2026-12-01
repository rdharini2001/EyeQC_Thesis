#!/usr/bin/env python3
"""
H4 - EyeQC-aware curricula for BCVA prediction robustness (thesis Table 4.11,
Section 3.9/4.4): quality-aware Visual Acuity prediction on UK Biobank (and,
via h4_bcva_curriculum_predict.py, external AREDS evaluation) using EyeQC.

Steps:
1. Merge UKB rows from eyeqc_master_modules.csv with a visual-acuity CSV
   (UK Biobank fields 21015/21016, left/right final logMAR).
2. Build a per-image dataset: image_path, logmar, EyeQC_* features.
3. Train a ResNet18 + EyeQC MLP model with a heteroscedastic Gaussian loss.
4. Use EyeQC_composite as a curriculum hyperparameter via gamma-biased
   sampling, annealed linearly from --gamma-start to --gamma-end over
   training (thesis Section 3.9.4).

The three curricula reported in Table 4.11 share this exact script and only
differ in the gamma schedule:
    Random / quality-agnostic:  --gamma-start 0.0  --gamma-end 0.0
    Easy-to-hard:                --gamma-start 2.0  --gamma-end 0.0
    Hard-to-easy:                --gamma-start -2.0 --gamma-end 0.0

Example:

python h4_bcva_curriculum_train.py \
    --eyeqc-csv /data/eyeqc_master_modules.csv \
    --va-csv /data/ukb_visual_acuity.csv \
    --image-root /data/EyeQC \
    --outdir /data/results/h4/curr_out_hard_to_easy \
    --epochs 40 \
    --gamma-start -2.0 --gamma-end 0.0
"""

import argparse
import os
from pathlib import Path
from typing import Optional, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms as T, models as tv_models


# ---------------------------------------------------------------------
# 1. MERGE UKB VA + EYEQC
# ---------------------------------------------------------------------


def build_merged_ukb_eyeqc_va(
    eyeqc_csv: str,
    va_csv: str,
    out_csv: Optional[str] = None,
) -> pd.DataFrame:
    """
    Merge UK Biobank VA table with EyeQC master modules table.

    Returns:
        merged DataFrame with:
            - dataset == 'UKB'
            - image_id, image_path
            - pid (Participant ID)
            - logmar (mean of final left/right logMAR)
            - EyeQC_* columns
    """
    print(f"[INFO] Loading EyeQC master modules from {eyeqc_csv} ...")
    eye = pd.read_csv(eyeqc_csv, low_memory=False)
    print(f"[INFO] EyeQC table shape: {eye.shape}")

    print(f"[INFO] Loading visual acuity table from {va_csv} ...")
    va = pd.read_csv(va_csv)
    print(f"[INFO] VA table shape: {va.shape}")

    # -----------------------------------------------------------------
    # Filter to UKB subset
    # -----------------------------------------------------------------
    if "dataset" not in eye.columns:
        raise ValueError("Missing 'dataset' column in EyeQC CSV.")
    eye_ukb = eye[eye["dataset"] == "UKB"].copy()
    print(f"[INFO] UKB subset in EyeQC table: {eye_ukb.shape[0]} rows")

    # -----------------------------------------------------------------
    # Parse participant ID from image_id
    # -----------------------------------------------------------------
    eye_ukb["pid"] = (
        eye_ukb["image_id"]
        .astype(str)
        .str.split("_")
        .str[0]
        .astype(int)
    )

    # -----------------------------------------------------------------
    # Prepare VA table
    # -----------------------------------------------------------------
    col_final_l = "logMAR -  final (left) | Instance 0"
    col_final_r = "logMAR -  final (right) | Instance 0"

    for c in [col_final_l, col_final_r]:
        if c not in va.columns:
            raise ValueError(f"Expected column '{c}' not found in VA CSV.")
        va[c] = pd.to_numeric(va[c], errors="coerce")

    va2 = va.copy()
    va2["pid"] = va2["Participant ID"].astype(int)
    va2["logmar_final_mean"] = va2[[col_final_l, col_final_r]].mean(axis=1, skipna=True)

    va2 = va2[~va2["logmar_final_mean"].isna()].copy()
    print(f"[INFO] VA subjects with non-NaN logMAR_final_mean: {va2.shape[0]} out of {va.shape[0]}")

    # -----------------------------------------------------------------
    # Merge EyeQC + VA
    # -----------------------------------------------------------------
    merged = eye_ukb.merge(va2[["pid", "logmar_final_mean"]], on="pid", how="inner")
    print(f"[INFO] Merged UKB EyeQC + VA shape: {merged.shape} (out of {eye_ukb.shape[0]} UKB images)")

    # -----------------------------------------------------------------
    # Check EyeQC columns
    # -----------------------------------------------------------------
    required_eyeqc_cols = [
        "EyeQC_composite",
        "EyeQC_optics",
        "EyeQC_fov",
        "EyeQC_color",
        "EyeQC_artifacts",
        "EyeQC_semantic",
    ]
    for c in required_eyeqc_cols:
        if c not in merged.columns:
            raise ValueError(f"Missing EyeQC column '{c}' in EyeQC CSV.")

    merged = merged.rename(columns={"logmar_final_mean": "logmar"})

    # -----------------------------------------------------------------
    # Standardise UKB image paths (relative to image_root)
    # -----------------------------------------------------------------
    merged["image_path"] = "UKB/images/" + merged["image_id"].astype(str) + ".png"

    # -----------------------------------------------------------------
    # Save merged file if requested
    # -----------------------------------------------------------------
    if out_csv is not None:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(out_csv, index=False)
        print(f"[INFO] Saved merged UKB EyeQC+VA CSV to {out_csv}")

    return merged


# ---------------------------------------------------------------------
# 1b. FILTER OUT ROWS WITH MISSING IMAGES
# ---------------------------------------------------------------------


def filter_existing_images(df: pd.DataFrame, image_root: str) -> pd.DataFrame:
    """
    Keep only rows whose image_path actually exists on disk.

    image_root: same as --image-root (e.g. /data/EyeQC)
    """
    full_paths = []
    exists = []

    for p in df["image_path"].astype(str):
        if os.path.isabs(p):
            fp = p
        else:
            fp = os.path.join(image_root, p)
        full_paths.append(fp)
        exists.append(os.path.exists(fp))

    exists = np.asarray(exists, dtype=bool)
    n_missing = (~exists).sum()
    if n_missing > 0:
        print(f"[WARN] Dropping {n_missing} rows with missing images on disk.")
    else:
        print("[INFO] No missing images detected on disk.")

    df_filtered = df[exists].copy().reset_index(drop=True)
    print(f"[INFO] After filtering: {df_filtered.shape[0]} images remain.")
    return df_filtered


# ---------------------------------------------------------------------
# 2. DATASET + QUALITY-BIASED SAMPLER
# ---------------------------------------------------------------------


class EyeQCVADataset(Dataset):
    """
    Dataset for Visual Acuity prediction with EyeQC features (UKB only).

    Expects a DataFrame with columns:
        - image_path
        - logmar
        - EyeQC_* columns

    image_root: prefix to prepend if image_path is relative.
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

        if "logmar" not in self.df.columns:
            raise ValueError("DataFrame must contain 'logmar' column for targets.")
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
        self.eyeqc_cols = eyeqc_cols

        if transform is None:
            self.transform = T.Compose(
                [
                    T.Resize((256, 256)),
                    T.CenterCrop(224),
                    T.ToTensor(),
                    T.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                    ),
                ]
            )
        else:
            self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]

        img_path = row["image_path"]
        if not os.path.isabs(img_path):
            img_path = os.path.join(self.image_root, img_path)

        if not os.path.exists(img_path):
            # This should not happen if filter_existing_images worked.
            raise FileNotFoundError(f"Image not found on disk: {img_path}")

        try:
            with Image.open(img_path) as im:
                img = im.convert("RGB")
        except Exception as e:
            raise RuntimeError(f"Failed to open image {img_path}: {e}")

        img = self.transform(img)
        y = float(row["logmar"])
        eyeqc_vals = row[self.eyeqc_cols].astype(float).values.astype(np.float32)

        return {
            "image": img,
            "logmar": torch.tensor(y, dtype=torch.float32),
            "eyeqc_feats": torch.from_numpy(eyeqc_vals),
            "eyeqc_composite": torch.tensor(
                float(row["EyeQC_composite"]), dtype=torch.float32
            ),
        }


def make_quality_sampler(df: pd.DataFrame, gamma: float, min_q: float = 1e-4):
    """
    Build a WeightedRandomSampler based on EyeQC_composite^gamma.

    gamma > 0  -> easy-first (high-quality over-sampled)
    gamma = 0  -> uniform
    gamma < 0  -> hard-first (low-quality over-sampled)
    """
    if "EyeQC_composite" not in df.columns:
        raise ValueError("DataFrame must contain 'EyeQC_composite'.")

    q = df["EyeQC_composite"].to_numpy(dtype=np.float32)
    q_min, q_max = np.nanmin(q), np.nanmax(q)
    if q_max > 1.0 or q_min < 0.0:
        q = (q - q_min) / (q_max - q_min + 1e-8)

    q = np.clip(q, min_q, 1.0)
    weights = q ** gamma
    weights = weights / weights.sum()

    weights_t = torch.as_tensor(weights, dtype=torch.double)
    sampler = WeightedRandomSampler(
        weights=weights_t,
        num_samples=len(weights_t),
        replacement=True,
    )
    return sampler


# ---------------------------------------------------------------------
# 3. MODEL: RESNET18 + EYEQC MLP HETEROSCEDASTIC HEAD
# ---------------------------------------------------------------------


class EyeQCVAModel(nn.Module):
    """
    ResNet18 backbone with a heteroscedastic regression head for logMAR,
    conditioned on EyeQC feature vector.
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

        # CNN backbone
        if cnn_backbone == "resnet18":
            self.backbone = tv_models.resnet18(
                weights=tv_models.ResNet18_Weights.IMAGENET1K_V1
                if pretrained
                else None
            )
            cnn_feature_dim = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        else:
            raise NotImplementedError(f"Backbone {cnn_backbone} not supported.")

        self.cnn_feature_dim = cnn_feature_dim

        # EyeQC MLP
        self.eyeqc_mlp = nn.Sequential(
            nn.Linear(eyeqc_feat_dim, eyeqc_hidden_dim),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(eyeqc_hidden_dim),
            nn.Linear(eyeqc_hidden_dim, eyeqc_hidden_dim),
            nn.ReLU(inplace=True),
        )

        # Fusion
        fusion_input_dim = cnn_feature_dim + eyeqc_hidden_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, fusion_hidden_dim),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(fusion_hidden_dim),
            nn.Linear(fusion_hidden_dim, fusion_hidden_dim),
            nn.ReLU(inplace=True),
        )

        # Heteroscedastic head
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


def gaussian_nll_loss(mu: torch.Tensor, log_var: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Negative log-likelihood for Gaussian with mean mu and log variance log_var.
    Constant term dropped.
    """
    var = torch.exp(log_var)
    return 0.5 * (log_var + (y - mu) ** 2 / (var + 1e-8)).mean()


# ---------------------------------------------------------------------
# 4. TRAIN / EVAL LOOPS
# ---------------------------------------------------------------------


def train_one_epoch(
    model: EyeQCVAModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    total_loss, total_mae, n = 0.0, 0.0, 0

    for batch in tqdm(loader, desc="Train", leave=False):
        img = batch["image"].to(device)
        y = batch["logmar"].to(device)
        eyeqc_feats = batch["eyeqc_feats"].to(device)

        optimizer.zero_grad()
        mu, log_var = model(img, eyeqc_feats)
        loss = gaussian_nll_loss(mu, log_var, y)
        loss.backward()
        optimizer.step()

        bs = y.size(0)
        total_loss += loss.item() * bs
        total_mae += (mu.detach() - y).abs().sum().item()
        n += bs

    return total_loss / n, total_mae / n


@torch.no_grad()
def eval_epoch(
    model: EyeQCVAModel,
    loader: DataLoader,
    device: torch.device,
    n_quality_bins: int = 4,
):
    model.eval()
    total_loss, total_mae, n = 0.0, 0.0, 0
    all_y, all_mu, all_q = [], [], []

    for batch in tqdm(loader, desc="Val", leave=False):
        img = batch["image"].to(device)
        y = batch["logmar"].to(device)
        eyeqc_feats = batch["eyeqc_feats"].to(device)

        mu, log_var = model(img, eyeqc_feats)
        loss = gaussian_nll_loss(mu, log_var, y)

        bs = y.size(0)
        total_loss += loss.item() * bs
        total_mae += (mu - y).abs().sum().item()
        n += bs

        all_y.append(y.cpu().numpy())
        all_mu.append(mu.cpu().numpy())
        all_q.append(batch["eyeqc_composite"].cpu().numpy())

    all_y = np.concatenate(all_y)
    all_mu = np.concatenate(all_mu)
    all_q = np.concatenate(all_q)

    q_bins = np.quantile(all_q, np.linspace(0, 1, n_quality_bins + 1))
    bin_mae = []
    for i in range(n_quality_bins):
        if i == n_quality_bins - 1:
            mask = (all_q >= q_bins[i]) & (all_q <= q_bins[i + 1])
        else:
            mask = (all_q >= q_bins[i]) & (all_q < q_bins[i + 1])
        if mask.sum() > 0:
            mae_i = np.abs(all_mu[mask] - all_y[mask]).mean()
        else:
            mae_i = np.nan
        bin_mae.append(mae_i)

    metrics = {
        "val_loss": total_loss / n,
        "val_mae": total_mae / n,
        "val_mae_bins": bin_mae,
        "q_bins": q_bins.tolist(),
    }
    return metrics


# ---------------------------------------------------------------------
# 5. MAIN
# ---------------------------------------------------------------------


def parse_args():
    ap = argparse.ArgumentParser("UKB EyeQC-quality-aware VA training")

    ap.add_argument("--eyeqc-csv", type=str, required=True, help="eyeqc_master_modules.csv")
    ap.add_argument("--va-csv", type=str, required=True, help=
    "visual_acuity.csv")
    ap.add_argument("--image-root", type=str, default="", help="Root path for image_path")
    ap.add_argument("--outdir", type=str, required=True, help="Output directory")

    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)

    ap.add_argument("--gamma-start", type=float, default=0.0,
                    help="Initial gamma for EyeQC-biased sampling")
    ap.add_argument("--gamma-end", type=float, default=0.0,
                    help="Final gamma; linearly interpolated over epochs")

    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--val-split", type=float, default=0.2,
                    help="Fraction of participants for validation")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    ap.add_argument("--resume", type=str, default=None,
                    help="Path to checkpoint (.pt) to resume training from")

    ap.add_argument("--seed", type=int, default=42,
                    help="Random seed for model init and WeightedRandomSampler "
                         "(torch.multinomial-based, so torch's RNG state matters). "
                         "NOTE: the original run(s) behind thesis Table 4.11 did not "
                         "set this - re-running end-to-end without a fixed seed was "
                         "found to change results substantially (UKB MAE roughly 2x "
                         "different, and the AREDS curriculum ranking reversed between "
                         "two from-scratch reruns). Fixing --seed makes THIS script "
                         "reproducible run-to-run; it does not retroactively make it "
                         "match any specific prior unseeded run.")

    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        # torch.manual_seed alone is NOT sufficient for determinism on GPU:
        # cuDNN's convolution algorithm selection is itself non-deterministic
        # by default (verified empirically: same-seeded 3-epoch reruns
        # produced 3 different Val MAE values - 0.1477 / 0.1448 / 0.1416 -
        # even after adding cudnn.deterministic/benchmark flags alone).
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            torch.use_deterministic_algorithms(True)
        except Exception as e:
            print(f"[WARN] Could not enable fully deterministic algorithms: {e}")

    device = torch.device(args.device)
    print(f"[INFO] Using device: {device}")

    # ---------------------------------------------------------
    # Build merged table and drop rows with missing images
    # ---------------------------------------------------------
    merged_csv_path = os.path.join(args.outdir, "ukb_eyeqc_va_merged.csv")
    merged = build_merged_ukb_eyeqc_va(
        eyeqc_csv=args.eyeqc_csv,
        va_csv=args.va_csv,
        out_csv=merged_csv_path,
    )

    merged = filter_existing_images(merged, args.image_root)

    # ---------------------------------------------------------
    # Subject-level split: no pid appears in both train and val
    # ---------------------------------------------------------
    pids = merged["pid"].unique()
    rng = np.random.default_rng(seed=42)
    rng.shuffle(pids)

    n_subj = len(pids)
    n_val_subj = int(args.val_split * n_subj)
    val_pids = set(pids[:n_val_subj])
    train_pids = set(pids[n_val_subj:])

    train_df = merged[merged["pid"].isin(train_pids)].reset_index(drop=True)
    val_df = merged[merged["pid"].isin(val_pids)].reset_index(drop=True)

    # Optional per-split shuffle
    train_df = train_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    val_df = val_df.sample(frac=1.0, random_state=123).reset_index(drop=True)

    print(f"[INFO] Total images (after filtering): {merged.shape[0]}")
    print(f"[INFO] Total participants: {n_subj}")
    print(f"[INFO] Train participants: {len(train_pids)}, Val participants: {len(val_pids)}")
    print(f"[INFO] Train images: {train_df.shape[0]}, Val images: {val_df.shape[0]}")

    # Save merged with split labels for bookkeeping
    merged_with_split = merged.copy()
    merged_with_split["split"] = np.where(
        merged_with_split["pid"].isin(train_pids), "train",
        np.where(merged_with_split["pid"].isin(val_pids), "val", "unused")
    )
    split_csv = os.path.join(args.outdir, "ukb_eyeqc_va_merged_with_split.csv")
    merged_with_split.to_csv(split_csv, index=False)
    print(f"[INFO] Saved merged + split labels to {split_csv}")

    # ---------------------------------------------------------
    # Build datasets and model
    # ---------------------------------------------------------
    train_dataset = EyeQCVADataset(train_df, image_root=args.image_root)
    val_dataset = EyeQCVADataset(
        val_df,
        image_root=args.image_root,
        eyeqc_cols=train_dataset.eyeqc_cols,
        transform=train_dataset.transform,
    )

    eyeqc_feat_dim = train_dataset[0]["eyeqc_feats"].numel()
    print(f"[INFO] EyeQC feature dim: {eyeqc_feat_dim}")

    model = EyeQCVAModel(
        eyeqc_feat_dim=eyeqc_feat_dim,
        cnn_backbone="resnet18",
        pretrained=True,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # ---------------------------------------------------------
    # RESUME FROM CHECKPOINT (if requested)
    # ---------------------------------------------------------
    start_epoch = 0
    history: List[dict] = []
    best_val_mae = float("inf")

    if args.resume is not None:
        ckpt_path = Path(args.resume)
        if ckpt_path.exists():
            print(f"[INFO] Resuming from checkpoint: {ckpt_path}")
            # weights_only=False: this is your own prior run's checkpoint from
            # this same script (embeds numpy scalars in "history" that
            # torch>=2.6's default weights_only=True refuses to unpickle).
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

            if "model_state" in ckpt:
                model.load_state_dict(ckpt["model_state"])
                print("[INFO] Loaded model weights")

            if "optimizer_state" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state"])
                print("[INFO] Loaded optimizer state")

            if "history" in ckpt:
                history = ckpt["history"]
                print(f"[INFO] Loaded history with {len(history)} epochs")

            if "epoch" in ckpt:
                # epoch stored as 0-based index of last completed epoch
                start_epoch = ckpt["epoch"] + 1
                print(f"[INFO] Resuming at epoch index {start_epoch} (1-based epoch {start_epoch + 1})")
            else:
                start_epoch = len(history)

            if len(history) > 0 and "val_mae" in history[0]:
                best_val_mae = min(h["val_mae"] for h in history)
                print(f"[INFO] Best val MAE so far (from history): {best_val_mae:.4f}")
        else:
            print(f"[WARN] Resume checkpoint not found: {ckpt_path}. Starting from scratch.")

    # ---------------------------------------------------------
    # TRAINING LOOP
    # ---------------------------------------------------------
    for epoch in range(start_epoch, args.epochs):
        # gamma schedule
        if args.epochs > 1:
            gamma = args.gamma_start + (args.gamma_end - args.gamma_start) * epoch / (args.epochs - 1)
        else:
            gamma = args.gamma_start

        print(f"\n[Epoch {epoch+1}/{args.epochs}] gamma = {gamma:.3f}")

        sampler = make_quality_sampler(train_df, gamma=gamma)
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )

        train_loss, train_mae = train_one_epoch(model, train_loader, optimizer, device)
        metrics = eval_epoch(model, val_loader, device)

        print(
            f"[Epoch {epoch+1}] "
            f"Train NLL={train_loss:.4f}, Train MAE={train_mae:.4f} | "
            f"Val NLL={metrics['val_loss']:.4f}, Val MAE={metrics['val_mae']:.4f}"
        )
        print(f"    Val MAE by EyeQC quartile: {metrics['val_mae_bins']}")

        epoch_rec = {
            "epoch": epoch,   # 0-based epoch index
            "gamma": gamma,
            "train_loss": train_loss,
            "train_mae": train_mae,
            **metrics,
        }
        history.append(epoch_rec)

        # write training history CSV
        hist_df = pd.DataFrame(history)
        hist_df.to_csv(Path(args.outdir) / "training_history.csv", index=False)

        # save latest checkpoint every epoch
        latest_path = Path(args.outdir) / "latest_checkpoint.pt"
        torch.save(
            {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "args": vars(args),
                "history": history,
                "epoch": epoch,
            },
            latest_path,
        )
        print(f"[INFO] Saved latest checkpoint to {latest_path}")

        # update best model
        if metrics["val_mae"] < best_val_mae:
            best_val_mae = metrics["val_mae"]
            best_path = Path(args.outdir) / "best_model.pt"
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "args": vars(args),
                    "history": history,
                    "epoch": epoch,
                },
                best_path,
            )
            print(f"[INFO] Saved new best model to {best_path}")

    print("[INFO] Training complete.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
EyeQC-aware EyeCLIP retrieval with *internal clinical prompts*.
No text_col is required in the CSV.

You provide:
    - A CSV with EyeQC modules (eyeqc_master_modules.csv) that has:
        * image_path       : full path to each fundus image.
        * EyeQC_composite  : quality score in [0, 1].
        * optional 'dataset' or other metadata for figure overlays.

We provide:
    - A list of clinician-friendly prompts in this script (PROMPTS).
    - For each prompt, we:
        1) Encode the text with EyeCLIP.
        2) Retrieve images via:
            a. Baseline EyeCLIP similarity.
            b. EyeQC-weighted similarity (soft re-ranking).
            c. EyeQC-gated similarity (hard quality filter).
        3) Compute:
            - Mean EyeQC of top-K retrieved images for each method.
        4) Generate qualitative panels:
            - Baseline vs EyeQC-weighted vs EyeQC-gated for each prompt.

This is thesis Hypothesis 7:
    "EyeQC as a general plug-in that upgrades evidence quality and interpretability
     for VQA / retrieval with minimal changes to the backbone."

No label leakage:
    - EyeQC comes from image quality only.
    - Prompts are purely text; no training happens here, only test-time re-ranking.

Requires the EyeCLIP package (https://github.com/Michi-3000/EyeCLIP) importable
on PYTHONPATH, e.g.:
    pip install -e /path/to/EyeCLIP
or:
    PYTHONPATH=/path/to/EyeCLIP python h7_retrieval.py ...
"""

import argparse
from pathlib import Path
from typing import List, Dict

import numpy as np
import pandas as pd
from PIL import Image

import torch
import matplotlib.pyplot as plt

import eyeclip
# ──────────────────────────────────────────────────────────────────────────────
# Configuration: prompts live HERE (no text_col in CSV needed)
# ──────────────────────────────────────────────────────────────────────────────

PROMPTS: List[Dict[str, str]] = [
    {
        "id": "good_quality_macula_centered",
        "text": "Good-quality macula-centered color fundus photograph with clear foveal reflex."
    },
    {
        "id": "poor_quality_blurred",
        "text": "Low-quality blurred fundus image with poor focus and reduced contrast."
    },
    {
        "id": "media_opacity_underexposed",
        "text": "Fundus photograph with media opacity, underexposure, and hazy view of the retina."
    },
    {
        "id": "widefield_periphery",
        "text": "Widefield ultra-widefield fundus image showing peripheral retina."
    },
    {
        "id": "laser_scars_pdr",
        "text": "Fundus image with panretinal photocoagulation laser scars from proliferative diabetic retinopathy."
    },
]


# ──────────────────────────────────────────────────────────────────────────────
# Utilities
# ──────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int = 1337):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_outdir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def configure_matplotlib():
    plt.rcParams.update({
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "figure.dpi": 150,
    })


# ──────────────────────────────────────────────────────────────────────────────
# Data loading
# ──────────────────────────────────────────────────────────────────────────────

def load_eyeqc_csv(
    csv_path: Path,
    image_col: str = "image_path",
    eyeqc_col: str = "EyeQC_composite",
    min_eyeqc: float = 0.0,
) -> pd.DataFrame:
    """
    Load EyeQC master modules CSV that has at least:
        - image_col
        - eyeqc_col

    Optionally filters out rows with missing images / invalid EyeQC.
    """
    df = pd.read_csv(csv_path)
    if image_col not in df.columns:
        raise ValueError(f"Expected column '{image_col}' in {csv_path}")
    if eyeqc_col not in df.columns:
        raise ValueError(f"Expected column '{eyeqc_col}' in {csv_path}")

    df = df.dropna(subset=[image_col, eyeqc_col])
    df = df[df[eyeqc_col] >= min_eyeqc].reset_index(drop=True)

    print(f"[load_eyeqc_csv] Loaded {len(df)} rows with image + EyeQC.")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# EyeCLIP model + encoders
# ──────────────────────────────────────────────────────────────────────────────

def load_eyeclip_model(device: torch.device):
    print("[load_eyeclip_model] Loading EyeCLIP ViT-B/32...")
    model, preprocess = eyeclip.load("ViT-B/32", device=device, jit=False)
    model.eval()
    return model, preprocess


def encode_images(
    model,
    preprocess,
    image_paths: List[str],
    device: torch.device,
    batch_size: int = 64,
) -> torch.Tensor:
    """
    Encode all images into EyeCLIP embeddings.
    Returns (N, D) tensor on device, L2-normalized.
    """
    feats = []
    n = len(image_paths)
    print(f"[encode_images] Encoding {n} images...")
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        paths_batch = image_paths[start:end]
        imgs = []
        for p in paths_batch:
            try:
                img = Image.open(p).convert("RGB")
            except Exception as e:
                print(f"[encode_images] Warning: could not open {p}: {e}")
                img = Image.new("RGB", (224, 224), (0, 0, 0))
            imgs.append(preprocess(img))
        batch = torch.stack(imgs).to(device)
        with torch.no_grad():
            emb = model.encode_image(batch)
            emb = emb / emb.norm(dim=-1, keepdim=True)
        feats.append(emb)
        torch.cuda.empty_cache()
    feats = torch.cat(feats, dim=0)
    print(f"[encode_images] Image features shape: {feats.shape}")
    return feats


def encode_prompt(
    model,
    prompt: str,
    device: torch.device,
) -> torch.Tensor:
    tokens = eyeclip.tokenize(prompt, truncate=True).to(device)
    with torch.no_grad():
        feat = model.encode_text(tokens)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat  # (1, D)


# ──────────────────────────────────────────────────────────────────────────────
# EyeQC weighting / gating
# ──────────────────────────────────────────────────────────────────────────────

def compute_quality_weights(
    eyeqc: np.ndarray,
    alpha: float,
    device: torch.device,
) -> torch.Tensor:
    """
    Convert EyeQC scores into soft weights via z-scored sigmoid.

        q_z = (q - mean) / std
        w   = sigmoid(alpha * q_z)

    Higher EyeQC → higher weight; alpha controls sharpness.
    """
    q = torch.as_tensor(eyeqc, dtype=torch.float32, device=device)
    mean = q.mean()
    std = q.std().clamp_min(1e-6)
    q_z = (q - mean) / std
    w = torch.sigmoid(alpha * q_z)
    return w


def compute_quality_mask(
    eyeqc: np.ndarray,
    threshold: float,
    device: torch.device,
) -> torch.Tensor:
    q = torch.as_tensor(eyeqc, dtype=torch.float32, device=device)
    return q >= threshold


# ──────────────────────────────────────────────────────────────────────────────
# Retrieval core (for a single prompt)
# ──────────────────────────────────────────────────────────────────────────────

def retrieve_for_prompt(
    text_feat: torch.Tensor,          # (1, D)
    img_feats: torch.Tensor,          # (N, D)
    quality_weights: torch.Tensor,    # (N,)
    quality_mask: torch.Tensor,       # (N,)
    ks: List[int],
) -> Dict[str, Dict[int, np.ndarray]]:
    """
    For a given prompt embedding, compute:
        - Baseline rankings
        - EyeQC-weighted rankings
        - EyeQC-gated rankings

    Returns:
        results[method][k] = top-k indices (numpy array)
    """
    with torch.no_grad():
        sim_base = (100.0 * text_feat @ img_feats.T).squeeze(0)  # (N,)

    # Baseline
    _, idx_base = sim_base.topk(k=max(ks))
    idx_base = idx_base.cpu().numpy()

    # EyeQC-weighted
    sim_weighted = sim_base * quality_weights
    _, idx_weighted = sim_weighted.topk(k=max(ks))
    idx_weighted = idx_weighted.cpu().numpy()

    # EyeQC-gated (mask low-quality)
    sim_gated = sim_base.clone()
    sim_gated[~quality_mask] = -1e9
    if (~quality_mask).all().item():
        idx_gated = np.array([], dtype=int)
    else:
        _, idx_gated = sim_gated.topk(k=max(ks))
        idx_gated = idx_gated.cpu().numpy()

    results: Dict[str, Dict[int, np.ndarray]] = {}
    for name, full_idx in [
        ("baseline", idx_base),
        ("eyeqc_weighted", idx_weighted),
        ("eyeqc_gated", idx_gated),
    ]:
        results[name] = {k: full_idx[:k] for k in ks}
    return results


# ──────────────────────────────────────────────────────────────────────────────
# Evaluation: mean EyeQC@K + qualitative grids
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_prompts(
    model,
    df: pd.DataFrame,
    img_feats: torch.Tensor,
    image_col: str,
    eyeqc_col: str,
    quality_alpha: float,
    quality_threshold: float,
    ks: List[int],
    prompts: List[Dict[str, str]],
    device: torch.device,
) -> pd.DataFrame:
    """
    For each prompt, run retrieval and compute:
        - mean EyeQC of top-K images for each method.

    This is *not* semantic accuracy (no labels), but a direct test of:
        "Does EyeQC re-ranking systematically increase the quality of retrieved evidence?"
    """
    eyeqc = df[eyeqc_col].to_numpy()
    eyeqc_tensor = torch.as_tensor(eyeqc, dtype=torch.float32, device=device)

    quality_weights = compute_quality_weights(
        eyeqc=eyeqc, alpha=quality_alpha, device=device
    )
    quality_mask = compute_quality_mask(
        eyeqc=eyeqc, threshold=quality_threshold, device=device
    )

    rows = []
    for prompt_spec in prompts:
        pid = prompt_spec["id"]
        text = prompt_spec["text"]
        print(f"[evaluate_prompts] Prompt '{pid}': {text}")

        text_feat = encode_prompt(model, text, device=device)
        per_method = retrieve_for_prompt(
            text_feat=text_feat,
            img_feats=img_feats,
            quality_weights=quality_weights,
            quality_mask=quality_mask,
            ks=ks,
        )

        for method, idx_dict in per_method.items():
            for k in ks:
                idx = idx_dict[k]
                if len(idx) == 0:
                    mean_q = np.nan
                else:
                    mean_q = float(eyeqc_tensor[idx].mean().cpu().item())
                rows.append({
                    "prompt_id": pid,
                    "prompt_text": text,
                    "method": method,
                    "k": k,
                    "mean_eyeqc_topk": mean_q,
                })

    summary_df = pd.DataFrame(rows)
    return summary_df


def plot_mean_eyeqc(summary_df: pd.DataFrame, outdir: Path):
    """
    Plot mean EyeQC@K per prompt, per method.

    Gives you plots like:
        - For each prompt, EyeQC-weighted/gated consistently higher than baseline.
    """
    ensure_outdir(outdir)
    configure_matplotlib()

    prompts = summary_df["prompt_id"].unique()
    ks = sorted(summary_df["k"].unique())
    methods = summary_df["method"].unique()

    for pid in prompts:
        sub = summary_df[summary_df["prompt_id"] == pid]

        fig, ax = plt.subplots(figsize=(4.0, 3.0))
        for method in methods:
            sub_m = sub[sub["method"] == method].sort_values("k")
            ax.plot(
                sub_m["k"],
                sub_m["mean_eyeqc_topk"],
                marker="o",
                label=method.replace("_", " ").title(),
            )

        ax.set_xlabel("K (top-K)")
        ax.set_ylabel("Mean EyeQC of Top-K")
        ax.set_title(f"Retrieved Evidence Quality – Prompt: {pid}")
        ax.grid(True, alpha=0.3)

        ax.legend(
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            frameon=False,
        )
        fig.tight_layout(rect=[0, 0, 0.78, 1])
        fig.savefig(outdir / f"mean_eyeqc_{pid}.png", bbox_inches="tight")
        plt.close(fig)


def save_qualitative_panels(
    df: pd.DataFrame,
    img_feats: torch.Tensor,
    model,
    image_col: str,
    eyeqc_col: str,
    prompts: List[Dict[str, str]],
    outdir: Path,
    quality_alpha: float,
    quality_threshold: float,
    k: int,
    device: torch.device,
):
    """
    For each prompt, create a 3xK grid:
        Row 1: baseline top-K
        Row 2: EyeQC-weighted top-K
        Row 3: EyeQC-gated top-K

    Perfect for clinician reader study figure.
    """
    ensure_outdir(outdir)
    configure_matplotlib()

    eyeqc = df[eyeqc_col].to_numpy()
    eyeqc_tensor = torch.as_tensor(eyeqc, dtype=torch.float32, device=device)
    quality_weights = compute_quality_weights(
        eyeqc=eyeqc, alpha=quality_alpha, device=device
    )
    quality_mask = compute_quality_mask(
        eyeqc=eyeqc, threshold=quality_threshold, device=device
    )

    for prompt_spec in prompts:
        pid = prompt_spec["id"]
        text = prompt_spec["text"]
        print(f"[save_qualitative_panels] Generating panel for '{pid}'")

        text_feat = encode_prompt(model, text, device=device)
        per_method = retrieve_for_prompt(
            text_feat=text_feat,
            img_feats=img_feats,
            quality_weights=quality_weights,
            quality_mask=quality_mask,
            ks=[k],
        )

        baseline_idx = per_method["baseline"][k]
        weighted_idx = per_method["eyeqc_weighted"][k]
        gated_idx = per_method["eyeqc_gated"][k]

        rows = 3
        cols = k
        fig, axes = plt.subplots(
            rows, cols,
            figsize=(cols * 1.4, rows * 1.4),
        )

        def _plot_row(indices, row, title_prefix):
            for j in range(cols):
                ax = axes[row, j]
                ax.axis("off")
                if j >= len(indices):
                    continue
                idx = indices[j]
                record = df.iloc[idx]
                img_path = record[image_col]
                eyeqc_val = record[eyeqc_col]
                dataset = record.get("dataset", "")

                try:
                    img = Image.open(img_path).convert("RGB")
                except Exception as e:
                    print(f"[save_qualitative_panels] Could not open {img_path}: {e}")
                    img = Image.new("RGB", (224, 224), (0, 0, 0))

                ax.imshow(img)
                title = f"{title_prefix} #{j+1}\nEyeQC={eyeqc_val:.2f}"
                if dataset:
                    title += f"\n{dataset}"
                ax.set_title(title, fontsize=6)

        _plot_row(baseline_idx, 0, "Baseline")
        _plot_row(weighted_idx, 1, "EyeQC-weighted")
        _plot_row(gated_idx, 2, "EyeQC-gated")

        fig.suptitle(f"Prompt: {pid}\n{text}", fontsize=8, y=0.995)
        fig.tight_layout()
        fig.savefig(outdir / f"panel_{pid}.png", bbox_inches="tight")
        plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# CLI / main
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    ap = argparse.ArgumentParser(
        description="EyeQC-aware EyeCLIP retrieval using internal clinical prompts (no text_col needed)."
    )
    ap.add_argument("--csv", type=str, required=True,
                    help="Path to eyeqc_master_modules CSV with image_path + EyeQC_composite.")
    ap.add_argument("--image_col", type=str, default="image_path",
                    help="Column containing full image paths.")
    ap.add_argument("--eyeqc_col", type=str, default="EyeQC_composite",
                    help="Column containing EyeQC composite score.")
    ap.add_argument("--outdir", type=str, required=True,
                    help="Output directory.")
    ap.add_argument("--batch_size", type=int, default=64,
                    help="Batch size for image encoding.")
    ap.add_argument("--quality_alpha", type=float, default=2.0,
                    help="Sharpness of EyeQC weighting.")
    ap.add_argument("--quality_threshold", type=float, default=0.4,
                    help="Hard threshold for EyeQC gating.")
    ap.add_argument("--seed", type=int, default=1337,
                    help="Random seed.")
    ap.add_argument("--dataset_col", type=str, default=None,
                    help="Optional column that indicates dataset name (e.g., 'dataset').")
    ap.add_argument("--dataset_value", type=str, default=None,
                    help="If set, keep only rows where dataset_col == dataset_value.")
    ap.add_argument("--max_images", type=int, default=None,
                    help="If set, randomly subsample this many images after filtering.")
    return ap.parse_args()

def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    print(f"[main] Using device: {device}")

    csv_path = Path(args.csv)
    outdir = Path(args.outdir)
    ensure_outdir(outdir)

    # 1. Load EyeQC CSV
    df = load_eyeqc_csv(
        csv_path=csv_path,
        image_col=args.image_col,
        eyeqc_col=args.eyeqc_col,
    )

    # NEW: filter to a single dataset if requested
    if args.dataset_col is not None and args.dataset_value is not None:
        if args.dataset_col not in df.columns:
            raise ValueError(f"dataset_col='{args.dataset_col}' not found in CSV.")
        before = len(df)
        df = df[df[args.dataset_col] == args.dataset_value].reset_index(drop=True)
        print(f"[main] Filtered to dataset={args.dataset_value}: {before} → {len(df)} rows")

    # NEW: optional random subsample for quick test
    if args.max_images is not None and len(df) > args.max_images:
        df = df.sample(n=args.max_images, random_state=args.seed).reset_index(drop=True)
        print(f"[main] Subsampled to {len(df)} images for quick run.")

    image_paths = df[args.image_col].tolist()

    # 2. Load EyeCLIP + encode images
    model, preprocess = load_eyeclip_model(device=device)
    img_feats = encode_images(
        model=model,
        preprocess=preprocess,
        image_paths=image_paths,
        device=device,
        batch_size=args.batch_size,
    )

    # 3. Evaluate prompts: mean EyeQC@K
    ks = [5, 10, 20]
    summary_df = evaluate_prompts(
        model=model,
        df=df,
        img_feats=img_feats,
        image_col=args.image_col,
        eyeqc_col=args.eyeqc_col,
        quality_alpha=args.quality_alpha,
        quality_threshold=args.quality_threshold,
        ks=ks,
        prompts=PROMPTS,
        device=device,
    )
    summary_csv = outdir / "prompt_retrieval_eyeqc_summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    print(f"[main] Saved summary to {summary_csv}")

    # 4. Plots – mean EyeQC@K per prompt
    plot_mean_eyeqc(summary_df, outdir=outdir)

    # 5. Qualitative panels for each prompt
    panels_dir = outdir / "panels"
    save_qualitative_panels(
        df=df,
        img_feats=img_feats,
        model=model,
        image_col=args.image_col,
        eyeqc_col=args.eyeqc_col,
        prompts=PROMPTS,
        outdir=panels_dir,
        quality_alpha=args.quality_alpha,
        quality_threshold=args.quality_threshold,
        k=5,
        device=device,
    )

    print("[main] Done. You now have:")
    print("  - prompt_retrieval_eyeqc_summary.csv   (mean EyeQC@K per prompt, per method)")
    print("  - mean_eyeqc_*.png                     (per-prompt quality curves)")
    print("  - panels/panel_*.png                   (baseline vs EyeQC-aware grids for reader study)")


if __name__ == "__main__":
    main()

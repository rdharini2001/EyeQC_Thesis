
"""
H2 — EyeQC modules are clinically interpretable quality factors
- Module–metric correlation maps (Pearson & Spearman)
- Face-valid quartile montages per module (Q1 vs Q4)
- Orthogonality of modules (module–module correlation matrix)

Leakage-free notes:
- No task labels are used; only quality modules vs. handcrafted metrics.
- Merges are performed on image basename to avoid absolute-path drift.
- All sampling uses a fixed random seed for reproducibility.

Usage:
    python h2_interpretable_modules.py \
        --modules_csv /data/eyeqc_master_modules.csv \
        --metrics_csv /data/fundus_metrics_all.csv \
        --emb_csv /data/eyeclip_embeddings.csv \
        --outdir /data/results/h2

--emb_csv is optional; if absent or unreadable, it is ignored.
"""

from pathlib import Path
import argparse
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFile, ImageOps
import matplotlib.pyplot as plt
import matplotlib as mpl
import textwrap
import hashlib
import random
import json
import os
import sys

# Tolerate truncated images if any
ImageFile.LOAD_TRUNCATED_IMAGES = True

def log(msg: str):
    print(f"[H2] {msg}", flush=True)

def safe_read_csv(path: Path, **kwargs):
    try:
        df = pd.read_csv(path, **kwargs)
        log(f"Loaded {path} with shape {df.shape}")
        return df
    except Exception as e:
        log(f"WARN: Could not read {path}: {e}")
        return None

def normalize_image_key(df: pd.DataFrame, path_col: str):
    """
    Build a join key that is robust to differing absolute-path roots across
    machines (hence basename, not full path) but SCOPED BY DATASET when a
    'dataset' column is present. Using basename alone is unsafe across a
    multi-dataset corpus: this corpus has 51 confirmed basename collisions
    between FIQS and REAL_FUNDUS alone (e.g. "00001.png" exists in both),
    which previously caused a basename-only join to fan out and inflate the
    merged row count beyond the true corpus size.
    """
    basename = df[path_col].astype(str).apply(lambda p: os.path.basename(p).lower())
    if "dataset" in df.columns:
        return df["dataset"].astype(str).str.lower() + "::" + basename
    return basename

def infer_metric_cols(df: pd.DataFrame, exclude_cols):
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    metric_cols = [c for c in num_cols if c not in exclude_cols]
    return metric_cols

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)
    return p

def annotate_and_save_heatmap(matrix_df: pd.DataFrame, title: str, outpath: Path):
    # Single-plot figure with imshow; do not set explicit colormap per instructions.
    fig = plt.figure(figsize=(max(6, matrix_df.shape[1] * 0.22), max(2.2, matrix_df.shape[0] * 0.4)))
    ax = fig.add_subplot(111)
    im = ax.imshow(matrix_df.values, aspect="auto", interpolation="nearest")
    ax.set_title(title)
    ax.set_yticks(range(matrix_df.shape[0]))
    ax.set_yticklabels(matrix_df.index)
    ax.set_xticks(range(matrix_df.shape[1]))
    ax.set_xticklabels(matrix_df.columns, rotation=60, ha="right")
    # Tight layout with space at bottom for rotated labels
    fig.subplots_adjust(bottom=0.3, left=0.25, right=0.95, top=0.88)
    # Colorbar is not a "legend" and aids interpretability
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)

def draw_montage(image_paths, grid=(4,4), thumb=256, title=None, missing_label="missing"):
    nrows, ncols = grid
    w = ncols * thumb
    h = nrows * thumb + (0 if not title else 30)
    canvas = Image.new("RGB", (w, h), color=(255,255,255))
    draw = ImageDraw.Draw(canvas)
    # Title
    if title:
        draw.text((5,5), title, fill=(0,0,0))
    # Load tiles
    idx = 0
    for r in range(nrows):
        for c in range(ncols):
            x0, y0 = c * thumb, (r * thumb) + (0 if not title else 30)
            tile = None
            if idx < len(image_paths):
                p = image_paths[idx]
                try:
                    with Image.open(p) as im:
                        im = ImageOps.exif_transpose(im.convert("RGB"))
                        im.thumbnail((thumb, thumb))
                        # letterbox to square thumb
                        tile = Image.new("RGB", (thumb, thumb), (240,240,240))
                        off = ((thumb - im.width)//2, (thumb - im.height)//2)
                        tile.paste(im, off)
                except Exception:
                    tile = Image.new("RGB", (thumb, thumb), (240,240,240))
                    d2 = ImageDraw.Draw(tile)
                    d2.text((10, thumb//2 - 7), missing_label, fill=(0,0,0))
            else:
                tile = Image.new("RGB", (thumb, thumb), (240,240,240))
            canvas.paste(tile, (x0, y0))
            idx += 1
    return canvas

def quantile_indices(series: pd.Series, q_low=0.25, q_high=0.75):
    # For Q1 and Q4 we use 0.25 and 0.75 cutpoints on the distribution
    q1 = series.quantile(q_low)
    q4 = series.quantile(q_high)
    idx_q1 = series.index[series <= q1]
    idx_q4 = series.index[series >= q4]
    return idx_q1, idx_q4, q1, q4

def stable_sample(paths, k=16, seed=13):
    # Deterministic sample: hash‑based shuffle to avoid global RNG effect
    random.seed(seed)
    paths = list(paths)
    random.shuffle(paths)
    return paths[:k]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modules_csv", type=str, required=True, help="eyeqc_master_modules.csv from build_master_table.py")
    ap.add_argument("--metrics_csv", type=str, required=True, help="fundus_metrics_all.csv from extract_metrics.py")
    ap.add_argument("--emb_csv", type=str, default=None, help="Optional EyeCLIP embeddings CSV")
    ap.add_argument("--outdir", type=str, required=True)
    ap.add_argument("--image_col_modules", type=str, default="image_path")
    ap.add_argument("--image_col_metrics", type=str, default="image_path")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    outdir = ensure_dir(Path(args.outdir))
    figures = ensure_dir(outdir / "figures")
    tables = ensure_dir(outdir / "tables")
    montages = ensure_dir(outdir / "montages")

    # Load CSVs
    df_mod = safe_read_csv(Path(args.modules_csv))
    if df_mod is None:
        sys.exit(1)
    df_met = safe_read_csv(Path(args.metrics_csv))
    if df_met is None:
        sys.exit(1)
    df_emb = None
    if args.emb_csv:
        df_emb = safe_read_csv(Path(args.emb_csv))

    # Basic sanity on expected module columns
    candidate_mod_cols = [c for c in df_mod.columns if c.lower().startswith("eyeqc_")]
    # Prioritize canonical names if present
    canonical = ["EyeQC_optics","EyeQC_fov","EyeQC_color","EyeQC_artifacts","EyeQC_semantic"]
    modules = [c for c in canonical if c in df_mod.columns]
    if not modules:
        modules = candidate_mod_cols  # fallback to any EyeQC_* columns found
    if not modules:
        log("FATAL: No EyeQC_* module columns found in modules CSV.")
        sys.exit(2)
    log(f"Module columns: {modules}")

    # Merge by basename key
    df_mod = df_mod.copy()
    df_met = df_met.copy()

    df_mod["join_key"] = normalize_image_key(df_mod, args.image_col_modules)
    df_met["join_key"] = normalize_image_key(df_met, args.image_col_metrics)

    n_mod, n_met = len(df_mod), len(df_met)
    df = pd.merge(df_mod, df_met, on="join_key", suffixes=("_mod","_met"), how="inner")
    log(f"Merged modules+metrics: {df.shape} rows (from {n_mod} modules rows, {n_met} metrics rows)")
    if len(df) > max(n_mod, n_met):
        log(f"WARNING: merged row count ({len(df)}) exceeds both input row counts "
            f"({n_mod}, {n_met}) - the join key is still producing a fan-out. "
            f"Check for duplicate (dataset, basename) keys within modules_csv or metrics_csv.")

    if df_emb is not None and args.image_col_modules in df_emb.columns:
        df_emb = df_emb.copy()
        df_emb["join_key"] = normalize_image_key(df_emb, args.image_col_modules)
        # Keep only numeric embedding columns
        emb_cols = df_emb.select_dtypes(include=[np.number]).columns.tolist()
        if emb_cols:
            df = pd.merge(df, df_emb[["join_key"] + emb_cols], on="join_key", how="left")
            log(f"Added embeddings: {len(emb_cols)} cols")
        else:
            log("No numeric embedding columns found; skipping embeddings merge.")

    # Identify handcrafted metric columns by exclusion
    exclude = set(["join_key", args.image_col_modules, args.image_col_metrics] + modules)
    metric_cols = infer_metric_cols(df, exclude_cols=exclude)
    if not metric_cols:
        log("FATAL: No numeric handcrafted metric columns discovered after exclusion.")
        sys.exit(3)
    log(f"Handcrafted metric columns (n={len(metric_cols)}): {metric_cols[:6]}{' ...' if len(metric_cols)>6 else ''}")

    # 1) Module–metric correlations (Pearson & Spearman)
    pearson = pd.DataFrame(index=modules, columns=metric_cols, dtype=float)
    spearman = pd.DataFrame(index=modules, columns=metric_cols, dtype=float)

    # pairwise correlations robust to NaNs
    for m in modules:
        for met in metric_cols:
            sub = df[[m, met]].dropna()
            if len(sub) >= 3:
                pr = sub[m].corr(sub[met], method="pearson")
                sr = sub[m].corr(sub[met], method="spearman")
            else:
                pr, sr = np.nan, np.nan
            pearson.loc[m, met] = pr
            spearman.loc[m, met] = sr

    pearson.to_csv(tables / "module_metric_correlation_pearson.csv", index=True)
    spearman.to_csv(tables / "module_metric_correlation_spearman.csv", index=True)

    # For each module: single-plot heatmap of correlations across metrics
    for corr_name, corr_df in [("Pearson", pearson), ("Spearman", spearman)]:
        for m in modules:
            row = corr_df.loc[[m]]
            title = f"{corr_name} correlations: {m} ↔ handcrafted metrics"
            outp = figures / f"corrmap_{corr_name.lower()}_{m}.png"
            # Use the helper which creates a single imshow plot
            annotate_and_save_heatmap(row, title, outp)

    # 2) Face-valid quartile montages per module
    # Attempt to locate an image path column among the merged df: prefer metrics' path if both present
    image_cols = [c for c in [args.image_col_metrics, args.image_col_modules] if c in df.columns]
    if not image_cols:
        log("WARN: No image path columns present after merge; montages will be skipped.")
    else:
        img_col = image_cols[0]
        # Only keep rows where file may exist; but still gracefully handle missing
        for m in modules:
            series = df[m]
            idx_q1, idx_q4, q1, q4 = quantile_indices(series, 0.25, 0.75)

            q1_paths = df.loc[idx_q1, img_col].dropna().tolist()
            q4_paths = df.loc[idx_q4, img_col].dropna().tolist()

            q1_paths = stable_sample(q1_paths, k=16, seed=13)
            q4_paths = stable_sample(q4_paths, k=16, seed=37)

            title_q1 = f"{m}: Q1 (lowest) examples — n={len(q1_paths)} (≤ {q1:.3f})"
            title_q4 = f"{m}: Q4 (highest) examples — n={len(q4_paths)} (≥ {q4:.3f})"

            montage_q1 = draw_montage(q1_paths, grid=(4,4), thumb=224, title=title_q1)
            montage_q4 = draw_montage(q4_paths, grid=(4,4), thumb=224, title=title_q4)

            m_slug = m.lower()
            montage_q1.save((Path(montages) / f"montage_{m_slug}_Q1.png"))
            montage_q4.save((Path(montages) / f"montage_{m_slug}_Q4.png"))
            log(f"Saved montages for {m}")

    # 3) Orthogonality of modules — module correlation matrix
    mod_df = df[modules].copy()
    mod_corr = mod_df.corr(method="pearson")
    mod_corr.to_csv(tables / "module_module_correlation_pearson.csv", index=True)

    # Plot single heatmap of module-module correlations
    fig = plt.figure(figsize=(max(4, len(modules) * 0.7), max(3.2, len(modules) * 0.7)))
    ax = fig.add_subplot(111)
    im = ax.imshow(mod_corr.values, interpolation="nearest")
    ax.set_title("EyeQC modules — inter-module correlation (Pearson)")
    ax.set_xticks(range(len(modules)))
    ax.set_xticklabels(modules, rotation=45, ha="right")
    ax.set_yticks(range(len(modules)))
    ax.set_yticklabels(modules)
    fig.subplots_adjust(bottom=0.25, left=0.22, right=0.95, top=0.88)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.savefig(figures / "module_module_corrmatrix.png", bbox_inches="tight")
    plt.close(fig)

    # Lightweight report (JSON manifest)
    manifest = {
        "n_rows": int(df.shape[0]),
        "modules_used": modules,
        "n_metrics": int(len(metric_cols)),
        "figures": sorted([p.name for p in Path(figures).glob("*.png")]),
        "tables": sorted([p.name for p in Path(tables).glob("*.csv")]),
        "montages": sorted([p.name for p in Path(montages).glob("*.png")]),
    }
    with open(outdir / "manifest_h2.json", "w") as f:
        json.dump(manifest, f, indent=2)

    log("Done. Outputs written to: " + str(outdir))

if __name__ == "__main__":
    # Matplotlib configuration: single plots, small fonts, no explicit colors.
    mpl.rcParams.update({
        "figure.dpi": 140,
        "savefig.dpi": 200,
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "figure.autolayout": False
    })
    main()
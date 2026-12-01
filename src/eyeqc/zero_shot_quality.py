#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
eyeclip_qc_zero_shot.py

- Load EyeCLIP (or CLIP as fallback).
- Score each image against a set of quality-related prompts aligned to your
  handcrafted metrics (intensity_mean, rms_contrast, tenengrad, etc.).
- Output:
    * per-image probabilities p_<metric> (0..1, "good" for that metric)
    * optional composite EyeCLIP_Q aligned to handcrafted metrics
    * optional image embeddings (one row per image)

Inputs:
    --image_root  : root folder for images (e.g. EyeQC)
    --data_csv    : CSV with 'impath' column (relative to image_root)
    --metrics_csv : OPTIONAL handcrafted metrics CSV with columns:
                    dataset,image_id,image_path,<metrics...>
                    We will auto-detect an ID column:
                      - if 'image_name' exists, use that
                      - else if 'image_path' exists, use that
    --checkpoint  : path to EyeCLIP visual checkpoint (recommended)
"""

import argparse
import warnings
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch

warnings.filterwarnings("ignore")

# ───────────────────────── 1. Import EyeCLIP / CLIP ──────────────────────────
def _import_eyeclip():
    try:
        import eyeclip
        return eyeclip, "eyeclip"
    except Exception:
        try:
            import clip as eyeclip
            return eyeclip, "clip"
        except Exception as e:
            raise RuntimeError("Could not import 'eyeclip' nor 'clip'. "
                               "Install EyeCLIP or OpenAI CLIP.") from e

eyeclip, _SRC = _import_eyeclip()

# ───────────────────────── 2. Prompts per metric ────────────────────────────
# All keys here match EXACT column names in your handcrafted CSV.
PROMPTS_BY_METRIC = {
    "intensity_mean": {
        "good": [
            "retinal fundus photograph with normal global brightness suitable for clinical grading",
            "color fundus photography with balanced mid-tones and no underexposure",
        ],
        "poor": [
            "retinal fundus photograph that is globally too dark or too bright",
            "color fundus photography with abnormal global brightness that hinders evaluation",
        ],
    },
    "intensity_std": {
        "good": [
            "color fundus photography with healthy dynamic range and variation in brightness",
            "retinal fundus photograph with adequate tonal spread across the field",
        ],
        "poor": [
            "retinal fundus photograph with extremely flat brightness distribution",
            "color fundus photography with compressed tonal range and little variation",
        ],
    },
    "rms_contrast": {
        "good": [
            "retinal fundus photograph with high useful overall contrast revealing retinal texture",
            "color fundus photography with rich global contrast and clear lesion boundaries",
        ],
        "poor": [
            "retinal fundus photograph with very low global contrast and muddy textures",
            "color fundus photography with a flat overall appearance and poor structure delineation",
        ],
    },
    "illumination_nonuniformity": {
        "good": [
            "color fundus photography that is uniformly illuminated across the entire field",
            "retinal fundus photograph with even brightness and no vignetting or hotspots",
        ],
        "poor": [
            "retinal fundus photograph with uneven illumination or vignetting",
            "color fundus photography with a central hotspot or peripheral fall-off in brightness",
        ],
    },
    "radial_vignetting": {
        "good": [
            "retinal fundus photograph with minimal radial vignetting and uniform peripheral brightness",
            "color fundus photography where the periphery is as well illuminated as the center",
        ],
        "poor": [
            "retinal fundus photograph with strong radial vignetting and darkened periphery",
            "color fundus photography with heavy peripheral fall-off that reduces visibility",
        ],
    },
    "tenengrad": {
        "good": [
            "retinal fundus photograph with sharp microvasculature and clear nerve fiber layer striations",
            "color fundus photography with strong edge definition and no blur",
        ],
        "poor": [
            "retinal fundus photograph with weak vessel edges due to blur",
            "color fundus photography with indistinct margins and soft texture",
        ],
    },
    "laplacian_var": {
        "good": [
            "color fundus photography that is in focus with crisp optic disc margins and fine vessel detail",
            "retinal fundus photograph showing high microvascular detail and no motion blur",
        ],
        "poor": [
            "retinal fundus photograph that is out of focus with blurred vessel edges",
            "color fundus photography with soft focus that reduces fine detail visibility",
        ],
    },
    "edge_density": {
        "good": [
            "retinal fundus photograph with abundant fine structural edges and detail",
            "color fundus photography showing clear small-caliber vessels and texture lines",
        ],
        "poor": [
            "retinal fundus photograph with sparse or indistinct edges",
            "color fundus photography with few visible fine structures",
        ],
    },
    "saturation_fraction": {
        "good": [
            "retinal fundus photograph without saturation clipping in highlights or shadows",
            "color fundus photography with preserved tonal range and no clipping",
        ],
        "poor": [
            "retinal fundus photograph with saturated highlights or crushed shadows",
            "color fundus photography where severe clipping reduces diagnostic detail",
        ],
    },
    "r_mean": {
        "good": [
            "color fundus photography with physiologic red channel intensity for retina",
            "retinal fundus photograph with natural red fundus background without overemphasis",
        ],
        "poor": [
            "retinal fundus photograph with abnormally low or excessively strong red channel intensity",
            "color fundus photography with unrealistic red channel appearance",
        ],
    },
    "g_mean": {
        "good": [
            "color fundus photography with physiologic green channel intensity that preserves vessels",
            "retinal fundus photograph with natural green channel response for vessel contrast",
        ],
        "poor": [
            "retinal fundus photograph with abnormal green channel intensity",
            "color fundus photography with either excessively weak or overly strong green channel",
        ],
    },
    "b_mean": {
        "good": [
            "color fundus photography with physiologic blue channel intensity for the retina",
            "retinal fundus photograph with natural blue channel contribution without noise dominance",
        ],
        "poor": [
            "retinal fundus photograph with abnormal blue channel intensity or color balance",
            "color fundus photography with unrealistically strong or weak blue channel",
        ],
    },
    "color_cast_rg": {
        "good": [
            "color fundus photography with neutral color balance and no red-green cast",
            "retinal fundus photograph with natural fundus hues and no red-green shift",
        ],
        "poor": [
            "retinal fundus photograph with a strong red-green color cast",
            "color fundus photography with abnormal red-green tint affecting interpretation",
        ],
    },
    "color_cast_rb": {
        "good": [
            "color fundus photography with neutral color balance and no red-blue cast",
            "retinal fundus photograph with natural hues and no blue-red shift",
        ],
        "poor": [
            "retinal fundus photograph with a strong red-blue color cast",
            "color fundus photography with abnormal red-blue tint affecting interpretation",
        ],
    },
    "fundus_fill_ratio": {
        "good": [
            "retinal fundus photograph with full field-of-view coverage by retina",
            "color fundus photography with minimal black borders and adequate retinal extent",
        ],
        "poor": [
            "retinal fundus photograph with poor field coverage or heavy cropping",
            "color fundus photography with large black borders or only partial retina visible",
        ],
    },
    "dark_border_ratio": {
        "good": [
            "retinal fundus photograph with minimal dark border around the field of view",
            "color fundus photography with a narrow, unobtrusive outer border",
        ],
        "poor": [
            "retinal fundus photograph with a thick dark border around the fundus image",
            "color fundus photography where a large dark frame reduces effective retinal area",
        ],
    },
    "entropy": {
        "good": [
            "retinal fundus photograph with rich informative details and diverse texture",
            "color fundus photography showing high information content across the field",
        ],
        "poor": [
            "retinal fundus photograph lacking detail and informative structure",
            "color fundus photography with very little visual information",
        ],
    },
    "glcm_contrast_mean": {
        "good": [
            "retinal fundus photograph with clear local contrast in retinal texture",
            "color fundus photography showing well-defined texture differences between structures",
        ],
        "poor": [
            "retinal fundus photograph with very low local contrast and washed-out texture",
            "color fundus photography where local texture differences are barely visible",
        ],
    },
    "glcm_energy_mean": {
        "good": [
            "retinal fundus photograph with stable, organized textural patterns",
            "color fundus photography with coherent, diagnostic texture",
        ],
        "poor": [
            "retinal fundus photograph with noisy, disorganized texture patterns",
            "color fundus photography where texture appears random and uninformative",
        ],
    },
    "glcm_homogeneity_mean": {
        "good": [
            "retinal fundus photograph with smoothly varying texture and no abrupt artifacts",
            "color fundus photography showing homogeneous background without streak artifacts",
        ],
        "poor": [
            "retinal fundus photograph with patchy texture due to artifacts or noise",
            "color fundus photography with abrupt textural artifacts across the field",
        ],
    },
    "glcm_correlation_mean": {
        "good": [
            "retinal fundus photograph with consistent structural relationships across texture patterns",
            "color fundus photography where neighboring pixels show coherent retinal structure",
        ],
        "poor": [
            "retinal fundus photograph with inconsistent or disrupted texture relationships",
            "color fundus photography with irregular or noisy textural patterns",
        ],
    },
}

# Metrics where "higher = worse" (we flip sign when building classic score)
NEGATIVE_DIRECTION = {
    "illumination_nonuniformity",
    "radial_vignetting",
    "saturation_fraction",
    "color_cast_rg",
    "color_cast_rb",
    "dark_border_ratio",
}

# ───────────────────────── 3. Model + helpers ───────────────────────────────
def load_model(device="cpu", variant="ViT-B/32", checkpoint=""):
    model, preprocess = eyeclip.load(variant, device=device, jit=False)
    model.eval()

    if checkpoint:
        ckpt = torch.load(checkpoint, map_location=device)
        sd = None
        if isinstance(ckpt, dict):
            for k in ["model_state_dict", "state_dict", "model"]:
                if k in ckpt and isinstance(ckpt[k], dict):
                    sd = ckpt[k]
                    break
            if sd is None:
                cand = [v for v in ckpt.values() if isinstance(v, dict)]
                if cand:
                    sd = cand[0]
        else:
            sd = ckpt
        if sd is not None:
            missing, unexpected = model.load_state_dict(sd, strict=False)
            print(f"[CKPT] loaded (missing={len(missing)}, unexpected={len(unexpected)})")
    return model, preprocess

@torch.no_grad()
def encode_prompts_mean(model, device, prompts):
    tok = eyeclip.tokenize(prompts).to(device)
    tfeat = model.encode_text(tok)
    tfeat = tfeat / tfeat.norm(dim=-1, keepdim=True)
    tmean = tfeat.mean(dim=0, keepdim=True)
    tmean = tmean / tmean.norm(dim=-1, keepdim=True)
    return tmean

def list_from_data_csv(data_csv: str):
    df = pd.read_csv(data_csv)
    if "impath" not in df.columns:
        raise RuntimeError("data_csv must contain an 'impath' column.")
    return df["impath"].astype(str).tolist()

def path_from_root(root: Path, impath: str) -> Path:
    p = Path(impath)
    return p if p.is_absolute() else (root / p)

# ───────────────────────── 4. Main ──────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_root", type=str, required=True,
                    help="Root folder where 'impath' from data_csv is resolved (e.g. EyeQC).")
    ap.add_argument("--data_csv", type=str, required=True,
                    help="CSV with at least 'impath' column (relative to image_root).")
    ap.add_argument("--out_csv", type=str, required=True,
                    help="Output CSV with ID column + p_<metric> columns.")
    ap.add_argument("--embeddings_csv", type=str, default="",
                    help="Optional CSV to save image embeddings.")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--variant", type=str, default="ViT-B/32")
    ap.add_argument("--checkpoint", type=str, default="")
    ap.add_argument("--metrics_csv", type=str, default="",
                    help="Optional handcrafted metrics CSV for composite EyeCLIP_Q.")
    args = ap.parse_args()

    device = "cuda" if args.device.lower().startswith("cuda") and torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")

    model, preprocess = load_model(device=device, variant=args.variant, checkpoint=args.checkpoint)

    # Decide which metrics to actually use
    metric_keys = list(PROMPTS_BY_METRIC.keys())
    if args.metrics_csv:
        try:
            mcols = pd.read_csv(args.metrics_csv, nrows=1).columns.tolist()
            metric_keys = [k for k in metric_keys if k in mcols]
            print(f"[INFO] Overlap with metrics_csv: {metric_keys}")
        except Exception as e:
            print(f"[WARN] Could not read metrics_csv for overlap: {e}")
    else:
        print(f"[INFO] Using all defined metrics: {metric_keys}")

    # Pre-encode prompts into "good / poor" embeddings
    pair_feats = {}
    for k in metric_keys:
        gp = PROMPTS_BY_METRIC[k]
        good_mean = encode_prompts_mean(model, device, gp["good"])
        poor_mean = encode_prompts_mean(model, device, gp["poor"])
        pair_feats[k] = torch.cat([good_mean, poor_mean], dim=0)

    root = Path(args.image_root).expanduser().resolve()
    rel_list = list_from_data_csv(args.data_csv)

    id_list = []
    scores = {f"p_{k}": [] for k in metric_keys}
    emb_list = []

    for impath in rel_list:
        full = path_from_root(root, impath)
        if not full.exists():
            print(f"[WARN] missing: {full}")
            continue

        try:
            img = Image.open(full).convert("RGB")
        except Exception as e:
            print(f"[WARN] failed to open {full}: {e}")
            continue

        try:
            with torch.no_grad():
                x = preprocess(img).unsqueeze(0).to(device)
                img_feat = model.encode_image(x)
                img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)

            emb_list.append(img_feat.squeeze(0).cpu().numpy())
            # Use the same ID as data_csv's path (this matches metrics_csv.image_path)
            id_list.append(str(impath))

            for k in metric_keys:
                tf = pair_feats[k]
                logits = 100.0 * (img_feat @ tf.T)
                p_good = logits.softmax(dim=-1)[0, 0].item()
                scores[f"p_{k}"].append(p_good)

        except Exception as e:
            print(f"[WARN] encoding error on {full}: {e}")

    if not id_list:
        raise RuntimeError("No images scored. Check paths.")

    # Build output
    out = pd.DataFrame({"image_path": id_list})
    for k in metric_keys:
        out[f"p_{k}"] = scores[f"p_{k}"]

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"[OK] wrote probabilities to {out_path} (rows={len(out)})")

    # Embeddings
    if args.embeddings_csv:
        emb_arr = np.stack(emb_list, axis=0)
        emb_cols = [f"emb_{i}" for i in range(emb_arr.shape[1])]
        emb_df = pd.DataFrame(emb_arr, columns=emb_cols, dtype=np.float32)
        emb_df.insert(0, "image_path", id_list)
        epath = Path(args.embeddings_csv)
        epath.parent.mkdir(parents=True, exist_ok=True)
        emb_df.to_csv(epath, index=False)
        print(f"[OK] wrote embeddings to {epath} (dim={emb_arr.shape[1]})")

    # Optional: composite EyeCLIP_Q using handcrafted metrics
    if args.metrics_csv:
        try:
            met = pd.read_csv(args.metrics_csv)
            id_col = "image_name" if "image_name" in met.columns else "image_path"
            if id_col not in met.columns:
                raise RuntimeError("metrics_csv must contain 'image_path' or 'image_name' column.")
            met_id = met.rename(columns={id_col: "image_path"})

            merged = pd.merge(met_id, out, on="image_path", how="inner")
            if merged.empty:
                raise RuntimeError("No overlap between metrics_csv and EyeCLIP outputs.")

            aligned = merged.copy()
            # Flip direction of metrics where larger = worse
            for m in metric_keys:
                if m in NEGATIVE_DIRECTION and m in aligned.columns:
                    aligned[m] = -aligned[m]

            use_cols = [m for m in metric_keys if m in aligned.columns]
            if len(use_cols) < 2:
                raise RuntimeError("Not enough metric columns to build Qclassic01.")

            from sklearn.preprocessing import StandardScaler
            from sklearn.decomposition import PCA
            import scipy.stats as st

            X = StandardScaler().fit_transform(aligned[use_cols].values)
            qclassic = PCA(n_components=1, random_state=0).fit_transform(X).ravel()
            qclassic01 = (qclassic - qclassic.min()) / (qclassic.max() - qclassic.min() + 1e-8)
            aligned["Qclassic01"] = qclassic01

            # Non-negative weights based on correlation between p_<metric> and Qclassic01
            weights = {}
            for k in metric_keys:
                col = f"p_{k}"
                if col not in aligned.columns:
                    continue
                r, _ = st.pearsonr(aligned[col], aligned["Qclassic01"])
                weights[col] = max(r, 0.0)

            s = sum(weights.values()) + 1e-8
            weights = {k: v / s for k, v in weights.items() if v > 0}

            if not weights:
                raise RuntimeError("No positive correlations to build EyeCLIP_Q.")

            cols = list(weights.keys())
            wts = np.array([weights[c] for c in cols], dtype=float)
            out["EyeCLIP_Q"] = out[cols].values @ wts
            out.to_csv(out_path, index=False)
            print(f"[OK] added EyeCLIP_Q to {out_path}")

            wpath = Path(out_path.with_suffix("").as_posix() + "_weights_by_metric.json")
            wpath.write_text(json.dumps(weights, indent=2))
            print(f"[OK] saved weights to {wpath}")

        except Exception as e:
            print(f"[WARN] composite EyeCLIP_Q step skipped: {e}")

if __name__ == "__main__":
    main()

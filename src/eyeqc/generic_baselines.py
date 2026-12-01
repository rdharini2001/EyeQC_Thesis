#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generic no-reference IQA baselines (NIQE, optionally BRISQUE) for the H1
comparison against EyeQC_composite. Computed on preprocessed images that
were named via a safe_id() scheme of the form:
    <dataset_tag>__<stem>__<md5(hashed_col)[:10]>_rgb.png
Falls back to matching by filename stem if the safe_id lookup misses.

Requires opencv-contrib-python for cv2.quality (NIQE/BRISQUE); otherwise
those columns are left NaN with a loud warning.
"""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import cv2 as cv
from tqdm import tqdm

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--csv-in", required=True, help="CSV with a column identifying the source image path")
ap.add_argument("--preproc-dir", required=True, help="Directory of preprocessed *_rgb.png images")
ap.add_argument("--brisque-model", default=None, help="Optional path to brisque_model_live.yml")
ap.add_argument("--brisque-range", default=None, help="Optional path to brisque_range_live.yml")
ap.add_argument("--dataset-tag", default="UKB_SUBSET", help="Must match the tag used in preprocessing safe_id()")
ap.add_argument("--hash-from-col", default="source_path", help="Column that was hashed in preprocessing safe_id()")
ap.add_argument("--csv-out", default=None, help="Defaults to <csv-in stem>_with_generic_iqa.csv")
args = ap.parse_args()

CSV_IN = Path(args.csv_in)
PREPROC_DIR = Path(args.preproc_dir)
BRISQUE_MODEL = args.brisque_model
BRISQUE_RANGE = args.brisque_range
DATASET_TAG_FOR_ID = args.dataset_tag
HASH_FROM_COL = args.hash_from_col

# Keep OpenCV from oversubscribing threads in notebooks
try:
    cv.setNumThreads(1)
except Exception:
    pass

# ------------------ Load ------------------
df = pd.read_csv(CSV_IN)
assert HASH_FROM_COL in df.columns, f"CSV missing '{HASH_FROM_COL}'. Found: {df.columns.tolist()}"
print("Loaded:", CSV_IN, "| rows:", len(df))

# ------------------ Check NIQE/BRISQUE availability ------------------
HAS_QUALITY = hasattr(cv, "quality")
HAS_NIQE = HAS_QUALITY and hasattr(cv.quality, "QualityNIQE_compute")
HAS_BRISQUE = HAS_QUALITY and hasattr(cv.quality, "QualityBRISQUE_compute")

print("OpenCV version:", cv.__version__)
print("cv.quality available:", HAS_QUALITY, "| NIQE:", HAS_NIQE, "| BRISQUE:", HAS_BRISQUE)
if not HAS_NIQE:
    print("\n[WARN] NIQE not available (opencv-contrib missing).")
    print("       Install:  pip install -U opencv-contrib-python   OR   conda install -c conda-forge opencv opencv-contrib-python")

# ------------------ Helpers ------------------
def make_eyeqc_id(dataset: str, raw_path: str) -> str:
    raw_path = "" if raw_path is None else str(raw_path)
    h = hashlib.md5(raw_path.encode("utf-8")).hexdigest()[:10]
    base = Path(raw_path).stem
    return f"{dataset}__{base}__{h}"

def read_gray_u8(path: str):
    return cv.imread(path, cv.IMREAD_GRAYSCALE)

def compute_niqe(gray_u8):
    # OpenCV returns an array-like; take first scalar
    return float(cv.quality.QualityNIQE_compute(gray_u8)[0])

def compute_brisque(gray_u8):
    if not (BRISQUE_MODEL and BRISQUE_RANGE):
        return np.nan
    if not Path(BRISQUE_MODEL).exists() or not Path(BRISQUE_RANGE).exists():
        return np.nan
    return float(cv.quality.QualityBRISQUE_compute(gray_u8, str(BRISQUE_MODEL), str(BRISQUE_RANGE))[0])

def minmax_robust(x):
    x = np.asarray(x, dtype=float)
    finite = np.isfinite(x)
    if finite.sum() < 2:
        return np.full_like(x, np.nan, dtype=float)
    lo = np.nanpercentile(x[finite], 1)
    hi = np.nanpercentile(x[finite], 99)
    y = (x - lo) / (hi - lo + 1e-12)
    return np.clip(y, 0, 1)

# Build a fallback index: {stem -> one rgb path}
# (Useful if md5-id mapping doesn't match due to hashing a different column earlier.)
stem_index = {}
for p in PREPROC_DIR.glob("*_rgb.png"):
    name = p.name
    if name.startswith("._") or name == ".DS_Store":
        continue
    # name: <id>_rgb.png ; we want the <stem> inside <dataset>__<stem>__<hash>
    core = name[:-len("_rgb.png")]
    parts = core.split("__")
    if len(parts) >= 3:
        stem = parts[1]
        stem_index.setdefault(stem, str(p))

def find_preproc_rgb(raw_path: str) -> str:
    # First try exact safe_id mapping
    image_id = make_eyeqc_id(DATASET_TAG_FOR_ID, raw_path)
    p = PREPROC_DIR / f"{image_id}_rgb.png"
    if p.exists():
        return str(p)

    # Fallback: match by stem
    stem = Path(str(raw_path)).stem
    return stem_index.get(stem, "")

# ------------------ Map each row -> preprocessed rgb ------------------
df["preproc_rgb_path"] = df[HASH_FROM_COL].apply(find_preproc_rgb)

missing = int((df["preproc_rgb_path"] == "").sum())
print(f"Preproc mapping: missing={missing}/{len(df)}")
if missing > 0:
    cols_show = [c for c in ["image_name", HASH_FROM_COL, "subset_path"] if c in df.columns]
    print("Example missing rows:")
    print(df.loc[df["preproc_rgb_path"]=="", cols_show].head(8).to_string(index=False))

# ------------------ Compute IQA ------------------
niqe_scores = np.full(len(df), np.nan, dtype=float)
brisque_scores = np.full(len(df), np.nan, dtype=float)

for i, p in enumerate(tqdm(df["preproc_rgb_path"].astype(str).tolist(), desc="IQA (NIQE/BRISQUE)")):
    if not p or p == "nan":
        continue
    gray = read_gray_u8(p)
    if gray is None:
        continue

    if HAS_NIQE:
        try:
            niqe_scores[i] = compute_niqe(gray)
        except Exception:
            niqe_scores[i] = np.nan

    if HAS_BRISQUE and BRISQUE_MODEL and BRISQUE_RANGE:
        try:
            brisque_scores[i] = compute_brisque(gray)
        except Exception:
            brisque_scores[i] = np.nan

df["niqe_score"] = niqe_scores
df["brisque_score"] = brisque_scores

# ------------------ Make a single generic score (normalized; higher = worse) ------------------
df["niqe_norm"] = minmax_robust(df["niqe_score"].values)

if HAS_NIQE:
    df["generic_iqa_score"] = df["niqe_norm"]
else:
    df["generic_iqa_score"] = minmax_robust(df["brisque_score"].values)


# has_brisque = np.isfinite(df["brisque_score"].values).any()
# if has_brisque:
#     df["brisque_norm"] = minmax_robust(df["brisque_score"].values)
#     df["generic_iqa_score"] = 0.5 * df["niqe_norm"] + 0.5 * df["brisque_norm"]
# else:
#     df["brisque_norm"] = np.nan
#     df["generic_iqa_score"] = df["niqe_norm"]

# ------------------ Convert generic score -> 3-class label aligned with manual_grade (0/1/2) ------------------
# Lower score = better quality. Use terciles computed on finite values only.
gs = df["generic_iqa_score"].values
finite = np.isfinite(gs)
if finite.sum() >= 3:
    q_good = np.percentile(gs[finite], 33)
    q_bad  = np.percentile(gs[finite], 66)
else:
    q_good, q_bad = np.nan, np.nan

def score_to_label(s):
    if not np.isfinite(s) or not np.isfinite(q_good) or not np.isfinite(q_bad):
        return np.nan
    if s <= q_good:
        return 2  # good
    elif s <= q_bad:
        return 1  # acceptable/usable
    else:
        return 0  # unacceptable

df["generic_iqa_pred_label"] = df["generic_iqa_score"].apply(score_to_label)

# ------------------ Quick checks ------------------
if "manual_grade" in df.columns:
    print("\nConfusion (manual vs generic_iqa_pred_label):")
    print(pd.crosstab(df["manual_grade"], df["generic_iqa_pred_label"], rownames=["manual"], colnames=["generic_iqa"], dropna=False))
    if finite.sum() >= 5:
        sp = pd.DataFrame({"generic_iqa_score": df["generic_iqa_score"], "manual_grade": df["manual_grade"]}).corr(method="spearman").iloc[0,1]
        print("\nSpearman(manual_grade vs generic_iqa_score):", sp)

print("\nNIQE stats:")
print(pd.Series(df["niqe_score"]).describe())

# ------------------ Save ------------------
CSV_OUT = Path(args.csv_out) if args.csv_out else CSV_IN.with_name(CSV_IN.stem + "_with_generic_iqa.csv")
df.to_csv(CSV_OUT, index=False)
print("\nSaved:", CSV_OUT)

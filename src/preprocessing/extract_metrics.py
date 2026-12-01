#!/usr/bin/env python3
"""
Preprocess every fundus image under a dataset root and compute the full
handcrafted quality metric suite (thesis Section 3.2-3.3).

For each dataset in `--datasets-json` (a JSON mapping dataset_name -> one
relative folder or a list of relative folders, all resolved under
--image-root), this script:
  1. loads each image,
  2. runs fundus_prep.process_without_gb (mask, crop, square-pad),
  3. resizes to 800x800,
  4. computes quality_metrics.compute_quality_metrics,
  5. appends a row to --out-csv (dataset, image_id, image_path, <metrics>).

Supports resuming: images already present in --out-csv (by image_path) are
skipped, and results are flushed to disk every 100 images.

Example:
    python extract_metrics.py \\
        --image-root /data/EyeQC \\
        --datasets-json datasets.json \\
        --out-csv metrics/fundus_metrics_all.csv

Where datasets.json looks like:
    {
      "AI_READI": "AI_READI/images",
      "UKB": ["UKB/images"],
      "EYEPACS": ["EyePACS/train", "EyePACS/test"]
    }
"""

import argparse
import glob
import json
import os

import cv2 as cv
import pandas as pd
from PIL import ImageFile
from tqdm import tqdm

from fundus_prep import imread, process_without_gb
from quality_metrics import compute_quality_metrics

ImageFile.LOAD_TRUNCATED_IMAGES = True

IMG_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


def ensure_list(x):
    return x if isinstance(x, list) else [x]


def find_images(folders, image_root):
    paths = []
    for rel_dir in ensure_list(folders):
        img_dir = rel_dir if os.path.isabs(rel_dir) else os.path.join(image_root, rel_dir)
        if not os.path.isdir(img_dir):
            print(f"[WARN] Missing directory: {img_dir}")
            continue
        for ext in IMG_EXTS:
            paths.extend(glob.glob(os.path.join(img_dir, f"*{ext}")))
            paths.extend(glob.glob(os.path.join(img_dir, f"*{ext.upper()}")))
    return sorted(set(paths))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-root", required=True, help="Root directory all relative dataset paths resolve against.")
    ap.add_argument("--datasets-json", required=True,
                     help="JSON file mapping dataset name -> relative folder (or list of folders).")
    ap.add_argument("--out-csv", required=True, help="Output CSV (appended/resumed if it already exists).")
    ap.add_argument("--flush-every", type=int, default=100)
    args = ap.parse_args()

    with open(args.datasets_json, "r") as f:
        datasets = json.load(f)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)

    if os.path.exists(args.out_csv):
        print(f"[INFO] Resuming from existing CSV: {args.out_csv}")
        df_existing = pd.read_csv(args.out_csv)
        processed_paths = set(df_existing["image_path"].tolist())
    else:
        print("[INFO] No existing CSV found - starting fresh.")
        df_existing = pd.DataFrame()
        processed_paths = set()

    all_rows = []

    for dataset_name, folders in datasets.items():
        image_paths = find_images(folders, args.image_root)
        print(f"\n=== Processing dataset: {dataset_name} ===")
        print(f"Found {len(image_paths)} images.")

        for img_path in tqdm(image_paths):
            if img_path in processed_paths:
                continue

            image_id = os.path.splitext(os.path.basename(img_path))[0]

            try:
                img = imread(img_path)
                r_img, borders, mask = process_without_gb(img)

                r_img = cv.resize(r_img, (800, 800), interpolation=cv.INTER_AREA)
                mask_resized = cv.resize(mask, (800, 800), interpolation=cv.INTER_NEAREST)

                metrics = compute_quality_metrics(r_img, mask_resized)

                row = {"dataset": dataset_name, "image_id": image_id, "image_path": img_path}
                row.update(metrics)
                all_rows.append(row)

                if len(all_rows) >= args.flush_every:
                    df_flush = pd.DataFrame(all_rows)
                    df_existing = pd.concat([df_existing, df_flush], ignore_index=True)
                    df_existing.to_csv(args.out_csv, index=False)
                    processed_paths = set(df_existing["image_path"].tolist())
                    all_rows = []

            except Exception as e:
                print(f"[ERROR] Failed on {img_path}: {e}")
                continue

    if all_rows:
        df_flush = pd.DataFrame(all_rows)
        df_existing = pd.concat([df_existing, df_flush], ignore_index=True)
        df_existing.to_csv(args.out_csv, index=False)

    print(f"\n[FINAL] Saved all metrics to: {args.out_csv}")
    print(f"Total images processed: {len(pd.read_csv(args.out_csv))}")


if __name__ == "__main__":
    main()

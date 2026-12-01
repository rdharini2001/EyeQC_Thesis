#!/usr/bin/env python3
"""Build the manifest EyeCLIP expects (columns impath and class) from the handcrafted metrics CSV.

Every image path in --metrics_csv is resolved under --image_root and missing files are reported.
"""

import argparse
from pathlib import Path
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--metrics_csv",
        type=str,
        required=True,
        help="Handcrafted metrics CSV with at least 'image_path' column.",
    )
    ap.add_argument(
        "--image_root",
        type=str,
        required=True,
        help="Root folder that contains dataset subfolders (e.g. EyeQC).",
    )
    ap.add_argument(
        "--out_csv",
        type=str,
        required=True,
        help="Output CSV with 'impath' and 'class' columns for EyeCLIP.",
    )
    args = ap.parse_args()

    metrics = pd.read_csv(args.metrics_csv)
    if "image_path" not in metrics.columns:
        raise RuntimeError("metrics_csv must contain an 'image_path' column.")

    image_root = Path(args.image_root).expanduser().resolve()

    df = pd.DataFrame()
    df["impath"] = metrics["image_path"].astype(str)
    df["class"] = 0

    missing = []
    for imp in df["impath"]:
        full = image_root / imp
        if not full.exists():
            missing.append(str(full))
    if missing:
        print(
            f"[WARN] {len(missing)} image paths do NOT exist under {image_root}. "
            f"First few:\n  " + "\n  ".join(missing[:5])
        )

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"[OK] wrote {len(df)} rows to {out_path}")


if __name__ == "__main__":
    main()

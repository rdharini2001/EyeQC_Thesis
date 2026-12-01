#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fix_impath_prefix.py

Reads a CSV that has either:
  (A) columns: impath, class
  or
  (B) first column is the path, second column is class (no header)

Replaces a long absolute prefix in impath with a short relative prefix like:
  "UKB/images/<filename>"

Example:
  /Users/.../data/UKbiobank/Visit_1_2_3/QC_scans/Bad_quality/1000357_....png
→ UKB/images/1000357_....png

Usage:
  python3 fix_impath_prefix.py \
    --in_csv  "/path/to/eyeclip_manifest.csv" \
    --out_csv "/path/to/eyeclip_manifest_FIXED.csv" \
    --new_prefix "UKB/images" \
    --keep_subdirs 0 \
    --dry_run

Then (remove --dry_run when happy):
  python3 fix_impath_prefix.py --in_csv ... --out_csv ... --new_prefix "UKB/images"
"""

import argparse
from pathlib import Path
import pandas as pd


def detect_headerless_csv(path: str) -> bool:
    """Heuristic: if first row looks like '/Users/...png,0' and no 'impath' column."""
    try:
        df = pd.read_csv(path, nrows=5)
        return "impath" not in df.columns and df.shape[1] >= 2
    except Exception:
        # If parsing fails, we'll assume headerless and read with names
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", type=str, required=True, help="Input CSV (manifest-like).")
    ap.add_argument("--out_csv", type=str, required=True, help="Output CSV path.")
    ap.add_argument("--old_prefix", type=str, default="",
                    help="If provided, only replace when impath starts with this prefix.")
    ap.add_argument("--new_prefix", type=str, required=True,
                    help="Replacement prefix, e.g. 'UKB/images'.")
    ap.add_argument("--keep_subdirs", type=int, default=0,
                    help="Keep the last N subdirectories under the old path before filename. "
                         "0 means only filename is kept.")
    ap.add_argument("--impath_col", type=str, default="impath",
                    help="Name of the path column if your CSV has headers (default: impath).")
    ap.add_argument("--class_col", type=str, default="class",
                    help="Name of class column if your CSV has headers (default: class).")
    ap.add_argument("--dry_run", action="store_true", help="Print changes, don't write output.")
    args = ap.parse_args()

    in_csv = args.in_csv
    out_csv = args.out_csv

    headerless = detect_headerless_csv(in_csv)
    if headerless:
        df = pd.read_csv(in_csv, header=None, names=[args.impath_col, args.class_col])
    else:
        df = pd.read_csv(in_csv)
        if args.impath_col not in df.columns:
            raise RuntimeError(f"Could not find impath column '{args.impath_col}' in {in_csv}")
        if args.class_col not in df.columns:
            # allow missing class; create it
            df[args.class_col] = 0

    # Normalize to strings and strip surrounding quotes/spaces
    imp = df[args.impath_col].astype(str).str.strip().str.strip('"').str.strip("'")

    changed = 0
    new_imps = []

    for p in imp.tolist():
        pp = Path(p)

        # If old_prefix is provided, only transform those
        if args.old_prefix:
            if not p.startswith(args.old_prefix):
                new_imps.append(p)  # untouched
                continue

        # Build tail = last N subdirs + filename
        parts = list(pp.parts)
        filename = pp.name

        if args.keep_subdirs > 0:
            # grab last N directories before filename
            dirs = [x for x in parts[:-1] if x not in ("/", "\\")]
            tail_dirs = dirs[-args.keep_subdirs:] if len(dirs) >= args.keep_subdirs else dirs
            tail = "/".join(tail_dirs + [filename]) if tail_dirs else filename
        else:
            tail = filename

        new_path = str(Path(args.new_prefix) / tail).replace("\\", "/")

        if new_path != p:
            changed += 1
        new_imps.append(new_path)

    df[args.impath_col] = new_imps

    print(f"[OK] Loaded: {len(df):,} rows")
    print(f"[OK] Changed impath in: {changed:,} rows")
    print("[Preview] first 5:")
    for i in range(min(5, len(df))):
        print("  ", imp.iloc[i], " -> ", df[args.impath_col].iloc[i])

    if args.dry_run:
        print("[DRY RUN] Not writing output.")
        return

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"[OK] Wrote: {out_path}")


if __name__ == "__main__":
    main()

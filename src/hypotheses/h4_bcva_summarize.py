#!/usr/bin/env python3
"""
Aggregate H4 per-image predictions.csv files (from h4_bcva_curriculum_predict.py)
into the participant-free summary tables reported in thesis Table 4.11 and
Section 4.4.2 (MAE by EyeQC quartile).

This script exists specifically so that DERIVED, AGGREGATE tables can be
shared/versioned (see results/h4/ in this repo) without ever exporting the
underlying per-participant UK Biobank / AREDS predictions, which must stay
inside your approved research environment.

Usage:
    python h4_bcva_summarize.py \
        --predictions \
            random=UKB_internal:/data/results/h4/curr_out_random/predictions.csv \
            random=AREDS_external:/data/results/h4/curr_out_random/predictions_areds.csv \
            easy_to_hard=UKB_internal:/data/results/h4/curr_out_easy/predictions.csv \
            easy_to_hard=AREDS_external:/data/results/h4/curr_out_easy/predictions_areds.csv \
            hard_to_easy=UKB_internal:/data/results/h4/curr_out_hard/predictions.csv \
            hard_to_easy=AREDS_external:/data/results/h4/curr_out_hard/predictions_areds.csv \
        --out-summary results/h4/h4_bcva_mae_summary.csv \
        --out-quartiles results/h4/h4_bcva_mae_by_eyeqc_quartile.csv

Each --predictions entry has the form `<curriculum>=<domain>:<path_to_csv>`.
"""

import argparse
import os

import pandas as pd


def parse_spec(spec: str):
    label_domain, path = spec.split(":", 1)
    curriculum, domain = label_domain.split("=", 1)
    return curriculum, domain, path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", nargs="+", required=True,
                     help="One or more <curriculum>=<domain>:<path> entries.")
    ap.add_argument("--out-summary", required=True)
    ap.add_argument("--out-quartiles", required=True)
    args = ap.parse_args()

    rows, quart_rows = [], []
    for spec in args.predictions:
        curriculum, domain, path = parse_spec(spec)
        df = pd.read_csv(path)
        mae = (df["logmar_true"] - df["logmar_pred"]).abs().mean()
        rows.append({"curriculum": curriculum, "domain": domain, "n_images": len(df), "MAE_logMAR": mae})

        q = pd.qcut(df["EyeQC_composite"], 4, labels=["Q1_low", "Q2", "Q3", "Q4_high"], duplicates="drop")
        for qname, sub in df.groupby(q, observed=True):
            qmae = (sub["logmar_true"] - sub["logmar_pred"]).abs().mean()
            quart_rows.append({
                "curriculum": curriculum, "domain": domain, "eyeqc_quartile": qname,
                "n_images": len(sub), "MAE_logMAR": qmae,
            })

    for out_path, frame in [(args.out_summary, pd.DataFrame(rows)), (args.out_quartiles, pd.DataFrame(quart_rows))]:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        frame.to_csv(out_path, index=False)
        print(f"[OK] wrote {out_path}")
        print(frame.to_string(index=False))
        print()


if __name__ == "__main__":
    main()

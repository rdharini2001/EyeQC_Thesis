#!/usr/bin/env python3
"""
H5 - EyeQC-guided unimodal BCVA prediction from EyeCLIP embeddings
(thesis Table 4.12): Baseline Ridge vs EyeQC-weighted Ridge vs EyeQC-gated
mixture-of-experts, evaluated under GroupKFold (by participant) cross-
validation and under synthetic embedding-space stress tests (clean /
blur-like / occlusion-like).
"""

import os, re, math, json, argparse, textwrap
import sys
if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    # Windows consoles often default to a legacy codepage (e.g. cp1252) that
    # cannot encode the Greek/math symbols (rho) used in this script's
    # print() calls, crashing mid-run. Force UTF-8 stdout/stderr.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def norm_stem(s: str) -> str:
    """Normalize a filename/path to a comparable stem (lowercase, strip ext, strip trailing .digits groups)."""
    if s is None:
        return ""
    s = str(s).lower()
    s = Path(s).stem  # drop extension
    # strip trailing ".<digits>" groups: ".2" or ".2.1" -> ""
    s = re.sub(r'(?:\.\d+)+$', '', s)
    return s


def get_path_col(df: pd.DataFrame):
    """Pick a reasonable path-like column from a dataframe."""
    for c in df.columns:
        if c.lower() in ("image_path", "path", "file_path", "filepath", "filename", "image"):
            return c
    for c in df.columns:
        lc = c.lower()
        if any(k in lc for k in ["path", "file", "image"]):
            return c
    return df.columns[0]


def add_merge_stem_from_col(df: pd.DataFrame, colname: str):
    """Add normalized _merge_stem from a given column."""
    df["_merge_stem"] = df[colname].astype(str).map(norm_stem)


def infer_label_col(df: pd.DataFrame):
    """Find a VA/logMAR column; prioritize explicit visual_acuity_logmar."""
    cands = ["visual_acuity_logmar", "logmar", "bcva_logmar", "va_logmar"]
    for c in cands:
        for col in df.columns:
            if col.lower() == c:
                return col
    for col in df.columns:
        if "logmar" in col.lower():
            return col
    return None


def ensure_logmar(df, col):
    """If values look decimal VA, convert to logMAR; otherwise return as-is."""
    s = pd.to_numeric(df[col], errors="coerce")
    # If many values within (0.05, 1.4), treat as decimal VA and convert.
    if s.dropna().between(0.05, 1.4).mean() > 0.6:
        return -np.log10(s.clip(lower=1e-6))
    return s


def normalise_series(s):
    """Min–max normalize to [0,1]."""
    s = pd.to_numeric(s, errors="coerce")
    return (s - s.min()) / (s.max() - s.min() + 1e-9)


def detect_embedding_cols(df: pd.DataFrame, exclude=None):
    """
    Pick embedding columns (numeric); prefer prefixes emb/feat/clip/eyeclip/rep.
    Fallback: any other numeric columns not in 'known'.
    """
    if exclude is None:
        exclude = set()
    else:
        exclude = set(exclude)

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    pref = [c for c in df.columns
            if c.lower().startswith(("emb", "feat", "clip", "eyeclip", "rep"))]
    pref = [c for c in pref
            if pd.api.types.is_float_dtype(df[c]) or pd.api.types.is_integer_dtype(df[c])]
    cand = [c for c in pref if c not in exclude]
    if len(cand) >= 32:
        return cand

    known = {
        "EyeQC_composite", "EyeQC_optics", "EyeQC_fov", "EyeQC_color", "EyeQC_artifacts",
        "logmar", "bcva_logmar", "va_logmar", "visual_acuity_logmar",
        "bcva", "visual_acuity", "best_corrected_va",
        "EyeQC_norm", "logmar_target"
    }
    known |= exclude
    cand = [c for c in numeric_cols if c not in known]
    return cand


def find_va_cols(va_df: pd.DataFrame):
    """Locate left/right logMAR columns; prefer 'final' if present."""
    left = [c for c in va_df.columns
            if "logmar" in c.lower() and "left" in c.lower() and "final" in c.lower()]
    right = [c for c in va_df.columns
             if "logmar" in c.lower() and "right" in c.lower() and "final" in c.lower()]
    if not left:
        left = [c for c in va_df.columns if "logmar" in c.lower() and "left" in c.lower()]
    if not right:
        right = [c for c in va_df.columns if "logmar" in c.lower() and "right" in c.lower()]
    return (left[0] if left else None), (right[0] if right else None)


# stress settings for embeddings (simulate blur/occlusion)
DEGRADE_SETTINGS = {
    "clean": (0.0, 0.0),        # (noise sigma, occlusion fraction)
    "blur_like": (0.15, 0.0),
    "occlusion_like": (0.15, 0.15),
}


def add_noise(X, sigma, rng):
    if sigma <= 0:
        return X.copy()
    return X + rng.normal(0.0, sigma, size=X.shape)


def occlude(X, frac, rng):
    if frac <= 0:
        return X.copy()
    Xd = X.copy()
    n = X.shape[1]
    k = max(1, int(round(frac * n)))
    for i in range(X.shape[0]):
        idx = rng.choice(n, size=k, replace=False)
        Xd[i, idx] = 0.0
    return Xd


def prepare_stress(X, name, rng):
    sig, frac = DEGRADE_SETTINGS[name]
    return occlude(add_noise(X, sig, rng), frac, rng)


# ──────────────────────────────────────────────────────────────────────────────
# Models
# ──────────────────────────────────────────────────────────────────────────────

def train_predict_baseline_ridge(Xtr, ytr, Xte):
    m = Ridge(alpha=1.0, random_state=42).fit(Xtr, ytr)
    return m.predict(Xte)


def train_predict_weighted_ridge(Xtr, ytr, wtr, Xte):
    m = Ridge(alpha=1.0, random_state=42).fit(Xtr, ytr, sample_weight=wtr)
    return m.predict(Xte)


def train_predict_gated_moe(Xtr, ytr, qtr, Xte, qte):
    """Two experts (hi/lo quality), gated by EyeQC_norm at inference."""
    qmed = np.median(qtr)
    hi = qtr >= qmed
    lo = ~hi
    if hi.sum() < 10 or lo.sum() < 10:
        thr = np.quantile(qtr, 0.5)
        hi = qtr >= thr
        lo = ~hi
    m_hi = Ridge(alpha=1.0, random_state=42).fit(Xtr[hi], ytr[hi])
    m_lo = Ridge(alpha=1.0, random_state=42).fit(Xtr[lo], ytr[lo])
    y_hi = m_hi.predict(Xte)
    y_lo = m_lo.predict(Xte)
    w = qte.reshape(-1, 1) if qte.ndim == 1 else qte
    return w.flatten() * y_hi + (1 - w.flatten()) * y_lo


def _rmse(a, b):
    return float(np.sqrt(((a - b) ** 2).mean()))


# ──────────────────────────────────────────────────────────────────────────────
# Plotting (matplotlib only, one metric per figure)
# ──────────────────────────────────────────────────────────────────────────────

def plot_metric_bars(agg, mean_name, std_name, ylab, outpath):
    models = sorted(agg["model"].unique())
    settings = ["clean", "blur_like", "occlusion_like"]
    fig = plt.figure(figsize=(8, 5))
    ax = plt.gca()
    width = 0.22
    for i, m in enumerate(models):
        sub = agg[agg["model"] == m].set_index("setting").reindex(settings)
        xs = np.arange(len(settings)) + i * width
        vals = sub[mean_name].values
        errs = sub[std_name].values
        ax.bar(xs, vals, width=width, label=m)
        # label each bar
        if len(vals) == len(xs):
            ymax = max(vals) if np.isfinite(vals).any() else 0.0
            for x, v, e in zip(xs, vals, errs):
                if not np.isfinite(v):
                    continue
                ax.text(
                    x,
                    v + 0.02 * (ymax + 1e-6),
                    f"{v:.3f}±{e:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )
    ax.set_xticks(np.arange(len(settings)) + width)
    ax.set_xticklabels(settings)
    ax.set_ylabel(ylab)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title(f"{ylab} across stress settings")
    fig.tight_layout()
    fig.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings_csv", type=str, required=True)
    ap.add_argument("--eyeqc_csv", type=str, required=True)
    ap.add_argument("--va_csv", type=str, required=True)
    ap.add_argument("--outdir", type=str, required=True)
    ap.add_argument("--splits", type=int, default=5)
    args = ap.parse_args()

    OUTDIR = Path(args.outdir)
    OUTDIR.mkdir(parents=True, exist_ok=True)

    # Load CSVs
    emb_df = pd.read_csv(args.embeddings_csv, low_memory=False)
    eyeqc_df = pd.read_csv(args.eyeqc_csv, low_memory=False)
    va_df_raw = pd.read_csv(args.va_csv, low_memory=False)

    # Build normalized merge keys for embeddings and EyeQC from path-like columns
    emb_path_col = get_path_col(emb_df)
    eyeqc_pathcol = get_path_col(eyeqc_df)
    add_merge_stem_from_col(emb_df, emb_path_col)
    add_merge_stem_from_col(eyeqc_df, eyeqc_pathcol)

    # Ensure VA has _merge_stem. If participant-level, auto-build image-level VA.
    if "_merge_stem" not in va_df_raw.columns:
        pid_col = next(
            (c for c in va_df_raw.columns if "participant" in c.lower() and "id" in c.lower()),
            None,
        )
        if pid_col is None:
            raise RuntimeError(
                "VA CSV must have either `_merge_stem` (image-level) or a Participant ID column."
            )
        va2 = va_df_raw.rename(columns={pid_col: "participant_id"}).copy()
        va2["participant_id"] = va2["participant_id"].astype(str)
        left_col, right_col = find_va_cols(va2)

        # derive participant_id from embeddings (_merge_stem: <pid>_21015/21016_...)
        emb_ukb = emb_df[
            emb_df["_merge_stem"].str.contains("21015") |
            emb_df["_merge_stem"].str.contains("21016")
        ].copy()
        emb_ukb["participant_id"] = emb_ukb["_merge_stem"].str.split("_", n=1, expand=True)[0]

        def pick_logmar(row):
            s = row["_merge_stem"]
            lv = row.get(left_col) if left_col else np.nan
            rv = row.get(right_col) if right_col else np.nan
            if "21015" in s and pd.notna(lv):
                return lv   # left
            if "21016" in s and pd.notna(rv):
                return rv   # right
            if pd.notna(lv):
                return lv
            if pd.notna(rv):
                return rv
            return np.nan

        va_img = (
            emb_ukb[["_merge_stem", "participant_id"]]
            .drop_duplicates()
            .merge(va2, on="participant_id", how="left")
        )
        va_img["visual_acuity_logmar"] = va_img.apply(pick_logmar, axis=1)
        va_df = va_img[["_merge_stem", "visual_acuity_logmar"]].dropna().reset_index(drop=True)
    else:
        va_df = va_df_raw.copy()
        va_df["_merge_stem"] = va_df["_merge_stem"].astype(str).map(norm_stem)

    # Merge everything
    merged = (
        emb_df.merge(eyeqc_df, on="_merge_stem", how="inner", suffixes=("", "_eyeqc"))
              .merge(va_df, on="_merge_stem", how="inner", suffixes=("", "_va"))
    )

    # Derive participant_id from _merge_stem (<pid>_21015_...)
    merged["participant_id"] = merged["_merge_stem"].astype(str).str.split("_", n=1, expand=True)[0]

    # Diagnostics
    diagnostics = {
        "emb_rows": int(emb_df.shape[0]),
        "eyeqc_rows": int(eyeqc_df.shape[0]),
        "va_rows": int(va_df_raw.shape[0]),
        "merged_rows": int(merged.shape[0]),
        "merged_participants": int(merged["participant_id"].nunique()),
    }
    (OUTDIR / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2))

    if merged.shape[0] == 0:
        raise RuntimeError("No rows after merging on _merge_stem. Check stems and VA mapping logic.")

    # Label column
    label_col = infer_label_col(merged)
    if label_col is None:
        raise RuntimeError("Could not find a visual acuity column (logMAR).")
    merged["logmar_target"] = ensure_logmar(merged, label_col)

    # EyeQC composite (use provided if exists, else average modules)
    eyeqc_candidates = [c for c in merged.columns if c.lower().startswith("eyeqc_composite")]
    if eyeqc_candidates:
        eyeqc_col = eyeqc_candidates[0]
    else:
        module_cols = [c for c in merged.columns if c.lower().startswith("eyeqc_")]
        if module_cols:
            merged["EyeQC_composite"] = (
                merged[module_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
            )
            eyeqc_col = "EyeQC_composite"
        else:
            merged["EyeQC_composite"] = 0.5
            eyeqc_col = "EyeQC_composite"

    # Global min-max normalization of EyeQC (unsupervised, quality-only)
    merged["EyeQC_norm"] = normalise_series(merged[eyeqc_col])

    # Embedding features
    exclude = {"_merge_stem", "participant_id", "EyeQC_norm", eyeqc_col,
               "logmar_target", "_merge_raw"}
    X_cols = detect_embedding_cols(merged, exclude=exclude)
    if len(X_cols) < 8:
        raise RuntimeError(
            f"Too few embedding columns ({len(X_cols)}). Check your embeddings CSV."
        )

    # Final modeling dataframe
    df = merged[
        ["participant_id", "_merge_stem", eyeqc_col, "EyeQC_norm", "logmar_target"] + X_cols
    ].dropna().reset_index(drop=True)

    if df.shape[0] < args.splits:
        raise RuntimeError(f"Not enough rows ({df.shape[0]}) for {args.splits}-fold CV.")

    n_participants = df["participant_id"].nunique()
    if n_participants < args.splits:
        raise RuntimeError(
            f"Not enough unique participants ({n_participants}) for {args.splits}-fold GroupKFold."
        )

    # Cross-validation + stress tests (GroupKFold by participant)
    gkf = GroupKFold(n_splits=args.splits)
    records = []

    for fold, (tr_idx, te_idx) in enumerate(
        gkf.split(df, groups=df["participant_id"]), start=1
    ):
        rng1 = np.random.default_rng(42 + fold)
        rng2 = np.random.default_rng(142 + fold)

        tr = df.iloc[tr_idx].reset_index(drop=True)
        te = df.iloc[te_idx].reset_index(drop=True)

        Xtr = tr[X_cols].to_numpy(float)
        ytr = tr["logmar_target"].to_numpy(float)
        qtr = tr["EyeQC_norm"].to_numpy(float)

        Xte0 = te[X_cols].to_numpy(float)
        yte = te["logmar_target"].to_numpy(float)
        qte = te["EyeQC_norm"].to_numpy(float)

        X_clean = Xte0
        X_blur = prepare_stress(Xte0, "blur_like", rng1)
        X_occ = prepare_stress(Xte0, "occlusion_like", rng2)

        for name, Xte in [("clean", X_clean), ("blur_like", X_blur), ("occlusion_like", X_occ)]:
            # Baseline
            yhat = train_predict_baseline_ridge(Xtr, ytr, Xte)
            records.append({
                "fold": fold,
                "model": "BaselineRidge",
                "setting": name,
                "MAE": mean_absolute_error(yte, yhat),
                "RMSE": _rmse(yte, yhat),
                "Spearman": stats.spearmanr(yte, yhat, nan_policy="omit")[0],
            })

            # Weighted
            wtr = qtr + 1e-6
            yhat = train_predict_weighted_ridge(Xtr, ytr, wtr, Xte)
            records.append({
                "fold": fold,
                "model": "EyeQCWeightedRidge",
                "setting": name,
                "MAE": mean_absolute_error(yte, yhat),
                "RMSE": _rmse(yte, yhat),
                "Spearman": stats.spearmanr(yte, yhat, nan_policy="omit")[0],
            })

            # MoE
            yhat = train_predict_gated_moe(Xtr, ytr, qtr, Xte, qte)
            records.append({
                "fold": fold,
                "model": "EyeQCGatedMoE",
                "setting": name,
                "MAE": mean_absolute_error(yte, yhat),
                "RMSE": _rmse(yte, yhat),
                "Spearman": stats.spearmanr(yte, yhat, nan_policy="omit")[0],
            })

    metrics = pd.DataFrame.from_records(records)
    agg = (
        metrics.groupby(["model", "setting"])
        .agg(
            MAE_mean=("MAE", "mean"),
            MAE_std=("MAE", "std"),
            RMSE_mean=("RMSE", "mean"),
            RMSE_std=("RMSE", "std"),
            Spearman_mean=("Spearman", "mean"),
            Spearman_std=("Spearman", "std"),
        )
        .reset_index()
    )

    out_csv = OUTDIR / "cv_metrics.csv"
    agg.to_csv(out_csv, index=False)

    # Plots
    plot_metric_bars(agg, "MAE_mean", "MAE_std", "MAE (logMAR)", OUTDIR / "bars_mae.png")
    plot_metric_bars(agg, "RMSE_mean", "RMSE_std", "RMSE (logMAR)", OUTDIR / "bars_rmse.png")
    plot_metric_bars(agg, "Spearman_mean", "Spearman_std", "Spearman ρ",
                     OUTDIR / "bars_spearman.png")

    print("\n==== Cross-validated Summary (GroupKFold by participant) ====")
    print(agg.to_string(index=False))
    print(f"\nSaved: {out_csv}")
    print(f"Plots: {OUTDIR/'bars_mae.png'}, {OUTDIR/'bars_rmse.png'}, {OUTDIR/'bars_spearman.png'}")


if __name__ == "__main__":
    main()


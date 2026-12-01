#!/usr/bin/env python3
"""
H3 extension: ANOVA eta^2 (pre/post EyeQC-LS) + DR calibration curves per
pseudo-batch (thesis Tables 4.6 and 4.10). Run after h3_harmonization.py.

    A) Loads the EyeQC master + fundus metrics.
       -> Fits EyeQC-LS in EyeQC modules + embeddings space.
       -> Computes per-dataset ANOVA eta^2 for EyeQC scalars before vs after LS.
    B) Re-runs the APTOS DR CV experiment but stores per-sample predictions,
       then builds calibration curves per pseudo-batch and a calibration CSV
       (H3_DR_brier_scores_overall.csv = thesis Table 4.10).
"""

import argparse
import sys
if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    # Windows consoles often default to a legacy codepage (e.g. cp1252) that
    # cannot encode the Greek/math symbols (eta, Delta, rho) used in this
    # script's print() calls, crashing mid-run. Force UTF-8 stdout/stderr.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
import os, math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.cluster import KMeans

# ------------------ CONFIG (populated from CLI args) ------------------
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--eyeqc-master-csv", required=True, help="eyeqc_master_modules.csv")
ap.add_argument("--fundus-metrics-csv", required=True, help="fundus_metrics_all.csv")
ap.add_argument("--aptos-train-csv", required=True, help="APTOS train.csv (id_code, diagnosis)")
ap.add_argument("--outdir", required=True)
_args = ap.parse_args()

EYEQC_MASTER_CSV = Path(_args.eyeqc_master_csv)
FUNDUS_METRICS_CSV = Path(_args.fundus_metrics_csv)
APTOS_TRAIN_CSV = Path(_args.aptos_train_csv)

OUTDIR = Path(_args.outdir)
OUTDIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_PSEUDO_BATCHES = 3
N_CV_FOLDS_DR = 5

plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 220,
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
})

# ------------------ HELPERS ------------------
def log(msg: str):
    print(f"[H3_EXT] {msg}", flush=True)

def drop_non_finite_rows(df: pd.DataFrame, cols, desc="") -> pd.DataFrame:
    df = df.copy()
    df[cols] = df[cols].replace([np.inf, -np.inf], np.nan)
    mask = df[cols].notna().all(axis=1)
    before = df.shape[0]
    df = df.loc[mask].reset_index(drop=True)
    after = df.shape[0]
    if desc:
        log(f"{desc}: dropped {before-after} rows with NaN/inf ({after} remaining).")
    return df

def fit_batch_ls_params(X: pd.DataFrame, batch: pd.Series):
    batch = batch.astype(str)
    uniq = batch.unique()
    gm = X.mean(axis=0)
    gs = X.std(axis=0, ddof=1).replace(0, 1e-8)
    b_means, b_stds = {}, {}
    for b in uniq:
        xb = X.loc[batch == b]
        m_b = xb.mean(axis=0)
        s_b = xb.std(axis=0, ddof=1).replace(0, 1e-8)
        b_means[b] = m_b
        b_stds[b] = s_b
    return {
        "global_mean": gm,
        "global_std": gs,
        "batch_means": b_means,
        "batch_stds": b_stds,
        "feature_names": X.columns.tolist(),
    }

def apply_batch_ls(X: pd.DataFrame, batch: pd.Series, params) -> pd.DataFrame:
    batch = batch.astype(str)
    cols = params["feature_names"]
    gm = params["global_mean"]
    gs = params["global_std"]
    b_means = params["batch_means"]
    b_stds = params["batch_stds"]

    X = X[cols]
    X_adj = pd.DataFrame(index=X.index, columns=cols, dtype=float)
    for b, idx in batch.groupby(batch).groups.items():
        xb = X.loc[idx]
        mb = b_means[b]
        sb = b_stds[b]
        X_adj.loc[idx] = ((xb - mb) / sb) * gs + gm
    return X_adj

def mean_ci(vals):
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.nan, np.nan, np.nan
    m = vals.mean()
    se = vals.std(ddof=1) / math.sqrt(len(vals))
    low = m - 1.96 * se
    high = m + 1.96 * se
    return m, low, high

def one_way_anova_eta2(values: np.ndarray, groups: np.ndarray):
    """
    Compute one-way ANOVA eta-squared for factor 'groups' on 'values'.
    """
    mask = np.isfinite(values)
    values = values[mask]
    groups = groups[mask].astype(str)
    overall_mean = values.mean()
    ss_between = 0.0
    ss_within = 0.0
    for g in np.unique(groups):
        vg = values[groups == g]
        if vg.size == 0:
            continue
        mg = vg.mean()
        ss_between += vg.size * (mg - overall_mean) ** 2
        ss_within  += ((vg - mg) ** 2).sum()
    return ss_between / (ss_between + ss_within + 1e-8)

def load_eyeqc_and_metrics():
    log("Loading EyeQC master and metrics...")
    eyeqc = pd.read_csv(EYEQC_MASTER_CSV, low_memory=False)
    metrics = pd.read_csv(FUNDUS_METRICS_CSV, low_memory=False)
    common_cols = ["dataset", "image_id", "image_path"]
    merged = eyeqc.merge(metrics, on=common_cols, suffixes=("", "_metricsOnly"), how="left")
    log(f"Merged shape: {merged.shape}")
    return merged

def define_feature_sets(df: pd.DataFrame):
    handcrafted_cols = [
        "intensity_mean", "intensity_std",
        "illumination_nonuniformity",
        "radial_vignetting",
        "tenengrad", "laplacian_var", "edge_density",
        "saturation_fraction",
        "r_mean", "g_mean", "b_mean",
        "color_cast_rg", "color_cast_rb",
        "fundus_fill_ratio",
        "dark_border_ratio",
        "entropy",
        "glcm_contrast_mean",
        "glcm_energy_mean",
        "glcm_homogeneity_mean",
        "glcm_correlation_mean",
    ]
    handcrafted_cols = [c for c in handcrafted_cols if c in df.columns]

    eyeqc_module_cols = [
        "EyeCLIP_Q_pred",
        "EyeCLIP_Q_norm",
        "EyeQC_metrics_raw",
        "EyeQC_metrics_norm",
        "EyeQC_composite",
        "EyeQC_optics",
        "EyeQC_fov",
        "EyeQC_color",
        "EyeQC_artifacts",
        "EyeQC_semantic",
    ]
    eyeqc_module_cols = [c for c in eyeqc_module_cols if c in df.columns]

    emb_cols = [c for c in df.columns if c.startswith("emb_")]
    log(f"Handcrafted: {len(handcrafted_cols)}, EyeQC modules: {len(eyeqc_module_cols)}, embeddings: {len(emb_cols)}")
    return {"handcrafted": handcrafted_cols, "eyeqc_modules": eyeqc_module_cols, "embeddings": emb_cols}

# ------------------ PART A: ANOVA η² PRE/POST EyeQC-LS ------------------
merged = load_eyeqc_and_metrics()
feature_sets = define_feature_sets(merged)

eyeqc_cols = feature_sets["eyeqc_modules"]
emb_cols   = feature_sets["embeddings"]

# restrict to sites with enough samples
site_counts = merged["dataset"].value_counts()
keep_sites = site_counts[site_counts >= 500].index.tolist()
df_site = merged[merged["dataset"].isin(keep_sites)].copy()
log(f"ANOVA on {len(keep_sites)} datasets, {df_site.shape[0]} samples.")

# build EyeQC+emb matrix and harmonize
X_eye = df_site[eyeqc_cols + emb_cols].astype(float)
X_eye = drop_non_finite_rows(X_eye.join(df_site["dataset"]), eyeqc_cols + emb_cols, "ANOVA EyeQC-LS prep")
df_site = df_site.loc[X_eye.index].reset_index(drop=True)
X_eye = X_eye[eyeqc_cols + emb_cols]

params_eye = fit_batch_ls_params(X_eye, df_site["dataset"])
X_eye_ls = apply_batch_ls(X_eye, df_site["dataset"], params_eye)

# EyeQC scalars to analyze
targets = []
for c in ["EyeQC_composite", "EyeCLIP_Q_norm", "Qclassic01_norm"]:
    if c in df_site.columns:
        targets.append(c)

anova_rows = []
for tgt in targets:
    raw_vals = df_site[tgt].values.astype(float)
    ls_vals  = X_eye_ls[tgt].values.astype(float) if tgt in X_eye_ls.columns else None

    eta_raw = one_way_anova_eta2(raw_vals, df_site["dataset"].values)
    eta_ls  = one_way_anova_eta2(ls_vals, df_site["dataset"].values) if ls_vals is not None else np.nan
    anova_rows.append({
        "target": tgt,
        "eta_sq_raw": eta_raw,
        "eta_sq_after_EyeQC_LS": eta_ls,
        "reduction": eta_raw - eta_ls,
        "reduction_fraction": (eta_raw - eta_ls) / (eta_raw + 1e-8),
    })

anova_df = pd.DataFrame(anova_rows)
log("=== One-way ANOVA η² (dataset factor) ===")
print(anova_df.to_string(index=False))
anova_df.to_csv(OUTDIR / "H3_ANOVA_eta2_prepost_EyeQCLS.csv", index=False)

# ------------------ PART B: DR CALIBRATION PER PSEUDO-BATCH ------------------
log("Loading APTOS subset and building pseudo-batches...")

aptos = merged[merged["dataset"] == "APTOS"].copy()
train = pd.read_csv(APTOS_TRAIN_CSV)
aptos = aptos.merge(train, left_on="image_id", right_on="id_code", how="inner")
log(f"APTOS + labels shape: {aptos.shape}")

# pseudo-batches via KMeans on acquisition-sensitive metrics
cluster_cols = [
    "illumination_nonuniformity",
    "radial_vignetting",
    "fundus_fill_ratio",
    "dark_border_ratio",
    "r_mean", "g_mean", "b_mean",
]
cluster_cols = [c for c in cluster_cols if c in aptos.columns]
X_cluster = aptos[cluster_cols].astype(float)
X_cluster = drop_non_finite_rows(X_cluster.join(aptos["diagnosis"]), cluster_cols, "K-means pseudo-batch prep")
aptos = aptos.loc[X_cluster.index].reset_index(drop=True)
X_cluster = X_cluster[cluster_cols]

scaler_cluster = StandardScaler()
Xc = scaler_cluster.fit_transform(X_cluster)

km = KMeans(n_clusters=N_PSEUDO_BATCHES, random_state=RANDOM_STATE, n_init=10)
pseudo_batch = km.fit_predict(Xc)
aptos["pseudo_batch"] = pseudo_batch.astype(int)
log("Pseudo-batch counts:")
print(aptos["pseudo_batch"].value_counts().sort_index())

# Features for DR experiment
hand_cols = feature_sets["handcrafted"]
eyeqc_cols = [c for c in feature_sets["eyeqc_modules"] if c in aptos.columns]
emb_cols   = [c for c in feature_sets["embeddings"] if c in aptos.columns]

all_cols = hand_cols + eyeqc_cols + emb_cols

# FIXED: no .join() here; just keep cleaned subset with diagnosis & pseudo_batch
aptos_clean = aptos[all_cols + ["diagnosis", "pseudo_batch"]].copy()
aptos_clean = drop_non_finite_rows(aptos_clean, all_cols, "DR prep")
aptos = aptos_clean.reset_index(drop=True)

y = (aptos["diagnosis"].values >= 2).astype(int)
pb = aptos["pseudo_batch"].values

X_metrics = aptos[hand_cols].astype(float)
X_emb     = aptos[emb_cols].astype(float)
X_eyeqc   = aptos[eyeqc_cols].astype(float)

X_base = pd.concat([X_emb, X_metrics], axis=1)

skf = StratifiedKFold(n_splits=N_CV_FOLDS_DR, shuffle=True, random_state=RANDOM_STATE)
methods = ["Raw (metrics+emb)", "ComBat-LS on metrics", "EyeQC-LS on embeddings"]

pred_records = []   # for calibration
auc_records  = []   # to summarise

for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(X_base, y)):
    log(f"DR CV fold {fold_idx+1}/{N_CV_FOLDS_DR}...")
    y_tr, y_te = y[tr_idx], y[te_idx]
    pb_tr, pb_te = pb[tr_idx], pb[te_idx]

    # slices
    X_base_tr = X_base.iloc[tr_idx]
    X_base_te = X_base.iloc[te_idx]
    X_metrics_tr = X_metrics.iloc[tr_idx]
    X_metrics_te = X_metrics.iloc[te_idx]
    X_emb_tr = X_emb.iloc[tr_idx]
    X_emb_te = X_emb.iloc[te_idx]
    X_eye_tr = X_eyeqc.iloc[tr_idx]
    X_eye_te = X_eyeqc.iloc[te_idx]

    # --- Method 1: Raw (metrics+emb) ---
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_base_tr)
    X_te = scaler.transform(X_base_te)

    clf = LogisticRegression(max_iter=1000, n_jobs=1)
    clf.fit(X_tr, y_tr)
    proba = clf.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, proba)
    auc_records.append({"method": "Raw (metrics+emb)", "fold": fold_idx, "auc": auc})
    for pbb, yt, yp in zip(pb_te, y_te, proba):
        pred_records.append({
            "method": "Raw (metrics+emb)",
            "fold": fold_idx,
            "pseudo_batch": int(pbb),
            "y_true": int(yt),
            "y_pred": float(yp),
        })

    # --- Method 2: ComBat-LS on metrics ---
    batch_tr_m = pd.Series(pb_tr, index=X_metrics_tr.index)
    batch_te_m = pd.Series(pb_te, index=X_metrics_te.index)
    params_m = fit_batch_ls_params(X_metrics_tr, batch_tr_m)
    X_metrics_tr_ls = apply_batch_ls(X_metrics_tr, batch_tr_m, params_m)
    X_metrics_te_ls = apply_batch_ls(X_metrics_te, batch_te_m, params_m)

    X_tr_comb = pd.concat([X_emb_tr.reset_index(drop=True),
                           X_metrics_tr_ls.reset_index(drop=True)], axis=1)
    X_te_comb = pd.concat([X_emb_te.reset_index(drop=True),
                           X_metrics_te_ls.reset_index(drop=True)], axis=1)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_comb)
    X_te = scaler.transform(X_te_comb)

    clf = LogisticRegression(max_iter=1000, n_jobs=1)
    clf.fit(X_tr, y_tr)
    proba = clf.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, proba)
    auc_records.append({"method": "ComBat-LS on metrics", "fold": fold_idx, "auc": auc})
    for pbb, yt, yp in zip(pb_te, y_te, proba):
        pred_records.append({
            "method": "ComBat-LS on metrics",
            "fold": fold_idx,
            "pseudo_batch": int(pbb),
            "y_true": int(yt),
            "y_pred": float(yp),
        })

    # --- Method 3: EyeQC-LS on embeddings+modules ---
    X_eye_emb_tr = pd.concat([X_eye_tr.reset_index(drop=True),
                              X_emb_tr.reset_index(drop=True)], axis=1)
    X_eye_emb_te = pd.concat([X_eye_te.reset_index(drop=True),
                              X_emb_te.reset_index(drop=True)], axis=1)

    batch_tr_e = pd.Series(pb_tr, index=X_eye_emb_tr.index)
    batch_te_e = pd.Series(pb_te, index=X_eye_emb_te.index)

    params_e = fit_batch_ls_params(X_eye_emb_tr, batch_tr_e)
    X_eye_emb_tr_ls = apply_batch_ls(X_eye_emb_tr, batch_tr_e, params_e)
    X_eye_emb_te_ls = apply_batch_ls(X_eye_emb_te, batch_te_e, params_e)

    X_tr_comb = pd.concat([X_eye_emb_tr_ls.reset_index(drop=True),
                           X_metrics_tr.reset_index(drop=True)], axis=1)
    X_te_comb = pd.concat([X_eye_emb_te_ls.reset_index(drop=True),
                           X_metrics_te.reset_index(drop=True)], axis=1)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_comb)
    X_te = scaler.transform(X_te_comb)

    clf = LogisticRegression(max_iter=1000, n_jobs=1)
    clf.fit(X_tr, y_tr)
    proba = clf.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, proba)
    auc_records.append({"method": "EyeQC-LS on embeddings", "fold": fold_idx, "auc": auc})
    for pbb, yt, yp in zip(pb_te, y_te, proba):
        pred_records.append({
            "method": "EyeQC-LS on embeddings",
            "fold": fold_idx,
            "pseudo_batch": int(pbb),
            "y_true": int(yt),
            "y_pred": float(yp),
        })

# ---- Summarise DR AUCs again (for sanity) ----
auc_df = pd.DataFrame(auc_records)
auc_df.to_csv(OUTDIR / "H3_DR_auc_ext_resummary.csv", index=False)
log("DR AUC summary:")
print(auc_df.groupby("method")["auc"].agg(["mean","std","count"]))

# ---- Calibration dataframe ----
calib_df = pd.DataFrame(pred_records)
calib_df.to_csv(OUTDIR / "H3_DR_calibration_predictions.csv", index=False)
log(f"Saved per-sample predictions for calibration to {OUTDIR/'H3_DR_calibration_predictions.csv'}")

# ------------------ Calibration curves per pseudo-batch ------------------
log("Building calibration curves per pseudo-batch...")

methods_order = ["Raw (metrics+emb)", "ComBat-LS on metrics", "EyeQC-LS on embeddings"]
pseudo_batches = sorted(calib_df["pseudo_batch"].unique())

# Brier scores summary
brier_rows = []
for method in methods_order:
    sub_m = calib_df[calib_df["method"] == method]
    bs = brier_score_loss(sub_m["y_true"].values, sub_m["y_pred"].values)
    brier_rows.append({"method": method, "Brier_overall": bs})
brier_df = pd.DataFrame(brier_rows)
brier_df.to_csv(OUTDIR / "H3_DR_brier_scores_overall.csv", index=False)
log("Overall Brier scores:")
print(brier_df.to_string(index=False))

# Plot: one subplot per pseudo-batch
n_pb = len(pseudo_batches)
fig, axes = plt.subplots(1, n_pb, figsize=(4.2*n_pb, 3.5), sharex=True, sharey=True)

if n_pb == 1:
    axes = [axes]

for ax, pb_id in zip(axes, pseudo_batches):
    for method in methods_order:
        sub = calib_df[(calib_df["method"] == method) & (calib_df["pseudo_batch"] == pb_id)]
        if sub.shape[0] < 50:
            continue
        probs = sub["y_pred"].values
        y_true = sub["y_true"].values

        bins = np.linspace(0.0, 1.0, 11)
        bin_ids = np.digitize(probs, bins) - 1  # 0..9
        xs, ys = [], []
        for b in range(10):
            mask = (bin_ids == b)
            if mask.sum() < 20:
                continue
            xs.append(probs[mask].mean())
            ys.append(y_true[mask].mean())
        if len(xs) == 0:
            continue
        ax.plot(xs, ys, marker="o", label=method)

    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=0.8)
    ax.set_title(f"Pseudo-batch {pb_id}")
    ax.set_xlabel("Predicted P(referable DR)")
    ax.grid(True, linestyle=":", alpha=0.4)
axes[0].set_ylabel("Observed fraction referable DR")
axes[-1].legend(loc="lower right", frameon=False)

fig.suptitle("H3 – DR calibration by pseudo-batch\nRaw vs ComBat-LS vs EyeQC-LS", y=1.03, fontsize=9)
fig.tight_layout()
fig.savefig(OUTDIR / "H3_DR_calibration_by_pseudobatch.png", bbox_inches="tight")
plt.close(fig)

log(f"Done. ANOVA η² + calibration outputs written to {OUTDIR}")
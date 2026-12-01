#!/usr/bin/env python3
"""
Hypothesis 3 – EyeQC-guided harmonization vs classical ComBat-style LS harmonization

H3. EyeQC/EyeCLIP-space harmonization reduces batch (site/scanner) effects more
    effectively than classical ComBat-style harmonization on handcrafted metrics,
    while preserving disease signal (DR) for APTOS.

Inputs (adapt paths as needed):
    - eyeqc_master_modules.csv  : metrics + EyeQC modules + embeddings + dataset
    - fundus_metrics_all.csv    : handcrafted metrics per image
    - train.csv                 : APTOS DR labels (id_code, diagnosis)

Outputs (default):
    ./eyeqc_h3_outputs/
        - H3_clustering_PCA_UMAP.png
        - H3_batch_separability_forest.png
        - H3_disease_auc_global_forest.png
        - H3_disease_auc_by_pseudo_batch.png
        - batch_separability_auc.csv
        - disease_auc_summary.csv
        - disease_auc_by_pseudo_batch.csv

This script is leakage-free in how it handles disease prediction:
    - DR classification uses stratified CV
    - Batch harmonization parameters are ALWAYS fit on training folds only
      and then applied to held-out folds.

NOTE: the multi-class LogisticRegression calls below omit `multi_class=`
(originally "ovr") because scikit-learn removed that constructor argument
in newer releases (multinomial/softmax is now the only option for
multi_class problems); this is a library-version compatibility fix, not a
change to the leakage-free design above.
"""

import argparse
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.cluster import KMeans

# Optional: UMAP for prettier low-dimensional structure
try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False


# -----------------------------------------------------------------------------
# CONFIG (populated from CLI args in main())
# -----------------------------------------------------------------------------

EYEQC_MASTER_CSV: Path
FUNDUS_METRICS_CSV: Path
APTOS_TRAIN_CSV: Path
OUTDIR: Path

RANDOM_STATE = 42

# For plotting speed, limit per-site samples in clustering visualization
MAX_PER_SITE_FOR_PLOTS = 1500

# Number of pseudo-batches (pseudo-sites) within APTOS for disease-signal experiment
N_PSEUDO_BATCHES = 3

N_CV_FOLDS_SITE = 5   # for batch-separability experiment
N_CV_FOLDS_DR = 5     # for DR classification


def drop_non_finite_rows(df: pd.DataFrame, cols: List[str], desc: str = "") -> pd.DataFrame:
    """
    Replace +/-inf with NaN, then drop any rows with NaN in the given columns.
    Useful to ensure PCA/UMAP/logistic regression don't crash.

    This is safe from a leakage perspective because:
        - We are not using label information to drop rows.
        - We're simply discarding unusable samples.
    """
    df = df.copy()
    df[cols] = df[cols].replace([np.inf, -np.inf], np.nan)
    mask = df[cols].notna().all(axis=1)
    n_before = df.shape[0]
    df = df.loc[mask].reset_index(drop=True)
    n_after = df.shape[0]
    if desc:
        print(f"[{desc}] Dropped {n_before - n_after} rows with NaN/inf in selected features "
              f"({n_after} remaining).")
    return df


# -----------------------------------------------------------------------------
# PLOTTING STYLE HELPERS
# -----------------------------------------------------------------------------

def set_plot_style():
    """Global Matplotlib style for small, clean clinical plots."""
    mpl.rcdefaults()
    plt.style.use("seaborn-v0_8-whitegrid")

    mpl.rcParams.update({
        "figure.dpi": 150,
        "font.size": 7,
        "axes.titlesize": 8,
        "axes.labelsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def scatter_by_category(
    ax: mpl.axes.Axes,
    emb: np.ndarray,
    categories: pd.Series,
    title: str,
    xlabel: str = "Dim 1",
    ylabel: str = "Dim 2",
):
    """
    2D scatter, color-coded by categorical variable with legend outside.
    """
    cats = categories.astype(str)
    unique_cats = sorted(cats.unique())
    for cat in unique_cats:
        mask = (cats == cat)
        ax.scatter(
            emb[mask, 0],
            emb[mask, 1],
            s=8,
            alpha=0.5,
            label=cat,
        )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    # Legend outside right
    ax.legend(
        title=categories.name,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0.0,
        frameon=False,
        ncol=1,
    )


def forest_plot_auc(
    ax: mpl.axes.Axes,
    stats_df: pd.DataFrame,
    title: str,
    x_label: str = "AUC (site separability)",
    x_lim: Tuple[float, float] = (0.3, 1.0),
):
    """
    Simple horizontal forest plot for AUCs with 95% CIs.
    stats_df: index=method, columns=['mean', 'low', 'high']
    """
    methods = list(stats_df.index)[::-1]
    y_pos = np.arange(len(methods))

    ax.axvline(0.5, color="k", linestyle="--", linewidth=0.8)
    for i, method in enumerate(methods):
        row = stats_df.loc[method]
        m, lo, hi = row["mean"], row["low"], row["high"]
        ax.errorbar(
            x=m,
            y=y_pos[i],
            xerr=[[m - lo], [hi - m]],
            fmt="o",
            capsize=3,
            markersize=4,
        )
        ax.text(
            hi + 0.01,
            y_pos[i],
            f"{m:.3f}",
            va="center",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(methods)
    ax.set_xlim(*x_lim)
    ax.set_xlabel(x_label)
    ax.set_title(title)


# -----------------------------------------------------------------------------
# BATCH HARMONIZATION: COMBAT-LIKE LOCATION-SCALE
# -----------------------------------------------------------------------------

def fit_batch_ls_params(
    X: pd.DataFrame,
    batch: pd.Series,
) -> Dict:
    """
    Fit simple location–scale harmonization parameters per batch:
        X_ij* = (X_ij - mean_gk) / sd_gk * sd_global + mean_global

    This is a ComBat-style location–scale model WITHOUT empirical Bayes,
    but with explicit fit/transform that can be applied fold-wise without leakage.

    Returns dict of pandas Series/DataFrames.
    """
    batch = batch.astype(str)
    unique_batches = batch.unique()

    # Global moments
    global_mean = X.mean(axis=0)
    global_std = X.std(axis=0, ddof=1).replace(0, 1e-8)

    batch_means = {}
    batch_stds = {}

    for b in unique_batches:
        mask = (batch == b)
        X_b = X.loc[mask]
        m_b = X_b.mean(axis=0)
        s_b = X_b.std(axis=0, ddof=1).replace(0, 1e-8)
        batch_means[b] = m_b
        batch_stds[b] = s_b

    return {
        "global_mean": global_mean,
        "global_std": global_std,
        "batch_means": batch_means,
        "batch_stds": batch_stds,
        "feature_names": X.columns.tolist(),
    }


def apply_batch_ls(
    X: pd.DataFrame,
    batch: pd.Series,
    params: Dict,
) -> pd.DataFrame:
    """
    Apply location–scale harmonization to X using fitted params.
    """
    batch = batch.astype(str)
    gm = params["global_mean"]
    gs = params["global_std"]
    b_means = params["batch_means"]
    b_stds = params["batch_stds"]
    cols = params["feature_names"]

    X = X[cols]  # ensure consistent ordering
    X_adj = pd.DataFrame(index=X.index, columns=cols, dtype=float)

    for b, idx in batch.groupby(batch).groups.items():
        m_b = b_means[b]
        s_b = b_stds[b]
        X_b = X.loc[idx]
        X_adj.loc[idx] = ((X_b - m_b) / s_b) * gs + gm

    return X_adj


# -----------------------------------------------------------------------------
# MULTI-CLASS ROC AUC
# -----------------------------------------------------------------------------

def multiclass_auc(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    classes: List,
) -> float:
    """
    Compute multi-class ROC AUC using one-vs-rest.
    """
    y_bin = label_binarize(y_true, classes=classes)
    return roc_auc_score(y_bin, y_proba, average="macro", multi_class="ovr")


# -----------------------------------------------------------------------------
# DATA LOADING & FEATURE DEFINITIONS
# -----------------------------------------------------------------------------

def load_eyeqc_and_metrics() -> Tuple[pd.DataFrame, pd.DataFrame]:
    print("Loading EyeQC master and handcrafted metrics...")
    eyeqc = pd.read_csv(EYEQC_MASTER_CSV, low_memory=False)
    metrics = pd.read_csv(FUNDUS_METRICS_CSV, low_memory=False)

    # Sanity: align by dataset + image_id
    common_cols = ["dataset", "image_id", "image_path"]
    merged = eyeqc.merge(
        metrics,
        on=common_cols,
        suffixes=("", "_metricsOnly"),
        how="left",
    )
    print(f"EyeQC master rows: {eyeqc.shape[0]}; merged with metrics: {merged.shape[0]}")
    return merged, metrics


def define_feature_sets(df: pd.DataFrame) -> Dict[str, List[str]]:
    """
    Return dict of feature lists:
        - handcrafted
        - eyeqc_modules
        - embeddings
    """
    # Handcrafted metrics: use the fundus metrics list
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

    feature_sets = {
        "handcrafted": handcrafted_cols,
        "eyeqc_modules": eyeqc_module_cols,
        "embeddings": emb_cols,
    }
    print("Feature sets:")
    for k, v in feature_sets.items():
        print(f"  {k}: {len(v)} features")
    return feature_sets


# -----------------------------------------------------------------------------
# EXPERIMENT 1: PRE- vs POST-HARM CLUSTERING
# -----------------------------------------------------------------------------

def balanced_sample_by_site(
    df: pd.DataFrame,
    site_col: str,
    max_per_site: int,
) -> pd.DataFrame:
    dfs = []
    for site, d in df.groupby(site_col):
        if len(d) > max_per_site:
            dfs.append(d.sample(max_per_site, random_state=RANDOM_STATE))
        else:
            dfs.append(d)
    return pd.concat(dfs, axis=0).reset_index(drop=True)


def experiment1_clustering(
    merged: pd.DataFrame,
    feature_sets: Dict[str, List[str]],
):
    print("\n[Experiment 1] Pre- vs post-harmonization clustering (PCA/UMAP)...")

    set_plot_style()

    # Filter out very small datasets to keep plots interpretable
    site_counts = merged["dataset"].value_counts()
    keep_sites = site_counts[site_counts >= 500].index.tolist()
    df_site = merged[merged["dataset"].isin(keep_sites)].copy()
    df_site = balanced_sample_by_site(df_site, "dataset", MAX_PER_SITE_FOR_PLOTS)
    print(f"Using {df_site.shape[0]} samples from {len(keep_sites)} larger datasets for plots.")

    hand_cols = feature_sets["handcrafted"]
    eyeqc_cols = feature_sets["eyeqc_modules"]
    emb_cols = feature_sets["embeddings"]

    # ---- NEW: drop rows with NaN/inf in ANY of the used features
    all_cols = hand_cols + eyeqc_cols + emb_cols
    df_site = drop_non_finite_rows(df_site, all_cols, desc="Exp1 clustering")

    # Raw feature matrices
    X_hand_raw = df_site[hand_cols].astype(float)
    X_eyeqc_raw = df_site[eyeqc_cols + emb_cols].astype(float)

    # ComBat-style LS on handcrafted metrics (site = dataset)
    params_hand = fit_batch_ls_params(X_hand_raw, df_site["dataset"])
    X_hand_harm = apply_batch_ls(X_hand_raw, df_site["dataset"], params_hand)

    # EyeQC/EyeCLIP-space harmonization on EyeQC modules + embeddings
    params_eye = fit_batch_ls_params(X_eyeqc_raw, df_site["dataset"])
    X_eye_harm = apply_batch_ls(X_eyeqc_raw, df_site["dataset"], params_eye)

    # PCA and optional UMAP
    def compute_pca(X: np.ndarray, n_components=2):
        Xs = StandardScaler().fit_transform(X)
        pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
        return pca.fit_transform(Xs)

    def compute_umap(X: np.ndarray, n_components=2):
        if not HAS_UMAP:
            return None
        Xs = StandardScaler().fit_transform(X)
        reducer = umap.UMAP(
            n_components=n_components,
            random_state=RANDOM_STATE,
            n_neighbors=30,
            min_dist=0.1,
        )
        return reducer.fit_transform(Xs)

    # Prepare figure grid: 4 panels (2x2)
    fig, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(7.0, 5.0),
        constrained_layout=True,
    )

    ds = df_site["dataset"]

    # Panel 1: PCA raw handcrafted
    emb_pca_hand_raw = compute_pca(X_hand_raw.values)
    scatter_by_category(
        axes[0, 0],
        emb_pca_hand_raw,
        ds,
        title="PCA – Raw handcrafted metrics",
    )

    # Panel 2: PCA ComBat-harmonized handcrafted
    emb_pca_hand_harm = compute_pca(X_hand_harm.values)
    scatter_by_category(
        axes[0, 1],
        emb_pca_hand_harm,
        ds,
        title="PCA – ComBat-style LS on handcrafted",
    )

    # Panel 3: UMAP raw EyeQC+embeddings
    if HAS_UMAP:
        emb_umap_eye_raw = compute_umap(X_eyeqc_raw.values)
        scatter_by_category(
            axes[1, 0],
            emb_umap_eye_raw,
            ds,
            title="UMAP – Raw EyeQC modules + embeddings",
        )
    else:
        emb_pca_eye_raw = compute_pca(X_eyeqc_raw.values)
        scatter_by_category(
            axes[1, 0],
            emb_pca_eye_raw,
            ds,
            title="PCA – Raw EyeQC modules + embeddings",
        )

    # Panel 4: UMAP EyeQC harmonized
    if HAS_UMAP:
        emb_umap_eye_harm = compute_umap(X_eye_harm.values)
        scatter_by_category(
            axes[1, 1],
            emb_umap_eye_harm,
            ds,
            title="UMAP – EyeQC/EyeCLIP LS harmonized",
        )
    else:
        emb_pca_eye_harm = compute_pca(X_eye_harm.values)
        scatter_by_category(
            axes[1, 1],
            emb_pca_eye_harm,
            ds,
            title="PCA – EyeQC/EyeCLIP LS harmonized",
        )

    fig.suptitle(
        "H3 – Pre/post-harmonization clustering by dataset\n"
        "(EyeQC/EyeCLIP vs classical ComBat-style LS)",
        fontsize=9,
    )

    outpath = OUTDIR / "H3_clustering_PCA_UMAP.png"
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved clustering figure to {outpath}")



# -----------------------------------------------------------------------------
# EXPERIMENT 2: QUANTITATIVE BATCH SEPARABILITY (SITE PREDICTION)
# -----------------------------------------------------------------------------
def experiment2_batch_separability(
    merged: pd.DataFrame,
    feature_sets: Dict[str, List[str]],
):
    print("\n[Experiment 2] Quantitative batch separability (site ID prediction)...")

    set_plot_style()

    hand_cols = feature_sets["handcrafted"]
    eyeqc_cols = feature_sets["eyeqc_modules"]
    emb_cols = feature_sets["embeddings"]

    # Use all datasets with enough samples
    site_counts = merged["dataset"].value_counts()
    keep_sites = site_counts[site_counts >= 500].index.tolist()
    df_site = merged[merged["dataset"].isin(keep_sites)].copy()
    print(f"Site separability on {len(keep_sites)} datasets, {df_site.shape[0]} samples.")

    # ---- Drop rows with NaN/inf in used features
    all_cols = hand_cols + eyeqc_cols + emb_cols
    df_site = drop_non_finite_rows(df_site, all_cols, desc="Exp2 batch separability")

    y_site = df_site["dataset"].values
    classes_site = sorted(np.unique(y_site))

    # Base matrices
    X_hand = df_site[hand_cols].astype(float)
    X_eyeqc = df_site[eyeqc_cols + emb_cols].astype(float)
    X_eyeqc_raw = X_eyeqc  # clarity

    skf = StratifiedKFold(
        n_splits=N_CV_FOLDS_SITE,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    methods = ["Raw handcrafted", "ComBat-LS handcrafted", "Raw EyeQC+emb", "EyeQC-LS+emb"]
    auc_records = []

    for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(X_hand, y_site)):
        print(f"  Fold {fold_idx+1}/{N_CV_FOLDS_SITE}...")

        # Slice while keeping original indices
        Xh_tr = X_hand.iloc[tr_idx].copy()
        Xh_te = X_hand.iloc[te_idx].copy()
        site_tr = y_site[tr_idx]
        site_te = y_site[te_idx]

        # IMPORTANT: make batch Series aligned with X indices
        batch_tr_hand = pd.Series(site_tr, index=Xh_tr.index)
        batch_te_hand = pd.Series(site_te, index=Xh_te.index)

        # --- 1) Raw handcrafted
        scaler = StandardScaler()
        Xh_tr_s = scaler.fit_transform(Xh_tr)
        Xh_te_s = scaler.transform(Xh_te)

        clf = LogisticRegression(
            max_iter=1000,
            n_jobs=-1,
        )
        clf.fit(Xh_tr_s, site_tr)
        proba = clf.predict_proba(Xh_te_s)
        auc = multiclass_auc(site_te, proba, classes_site)
        auc_records.append({"method": "Raw handcrafted", "fold": fold_idx, "auc": auc})

        # --- 2) ComBat-LS on handcrafted metrics ONLY
        params_hand = fit_batch_ls_params(Xh_tr, batch_tr_hand)
        Xh_tr_ls = apply_batch_ls(Xh_tr, batch_tr_hand, params_hand)
        Xh_te_ls = apply_batch_ls(Xh_te, batch_te_hand, params_hand)

        scaler = StandardScaler()
        Xh_tr_ls_s = scaler.fit_transform(Xh_tr_ls)
        Xh_te_ls_s = scaler.transform(Xh_te_ls)

        clf = LogisticRegression(
            max_iter=1000,
            n_jobs=-1,
        )
        clf.fit(Xh_tr_ls_s, site_tr)
        proba = clf.predict_proba(Xh_te_ls_s)
        auc = multiclass_auc(site_te, proba, classes_site)
        auc_records.append({"method": "ComBat-LS handcrafted", "fold": fold_idx, "auc": auc})

        # --- 3) Raw EyeQC modules + embeddings
        Xe_tr = X_eyeqc_raw.iloc[tr_idx].copy()
        Xe_te = X_eyeqc_raw.iloc[te_idx].copy()
        batch_tr_eye = pd.Series(site_tr, index=Xe_tr.index)
        batch_te_eye = pd.Series(site_te, index=Xe_te.index)

        scaler = StandardScaler()
        Xe_tr_s = scaler.fit_transform(Xe_tr)
        Xe_te_s = scaler.transform(Xe_te)

        clf = LogisticRegression(
            max_iter=1000,
            n_jobs=-1,
        )
        clf.fit(Xe_tr_s, site_tr)
        proba = clf.predict_proba(Xe_te_s)
        auc = multiclass_auc(site_te, proba, classes_site)
        auc_records.append({"method": "Raw EyeQC+emb", "fold": fold_idx, "auc": auc})

        # --- 4) EyeQC-LS on EyeQC modules + embeddings
        params_eye = fit_batch_ls_params(Xe_tr, batch_tr_eye)
        Xe_tr_ls = apply_batch_ls(Xe_tr, batch_tr_eye, params_eye)
        Xe_te_ls = apply_batch_ls(Xe_te, batch_te_eye, params_eye)

        scaler = StandardScaler()
        Xe_tr_ls_s = scaler.fit_transform(Xe_tr_ls)
        Xe_te_ls_s = scaler.transform(Xe_te_ls)

        clf = LogisticRegression(
            max_iter=1000,
            n_jobs=-1,
        )
        clf.fit(Xe_tr_ls_s, site_tr)
        proba = clf.predict_proba(Xe_te_ls_s)
        auc = multiclass_auc(site_te, proba, classes_site)
        auc_records.append({"method": "EyeQC-LS+emb", "fold": fold_idx, "auc": auc})

    auc_df = pd.DataFrame(auc_records)
    auc_df.to_csv(OUTDIR / "batch_separability_auc.csv", index=False)
    print("Saved batch separability AUCs to batch_separability_auc.csv")

    # Aggregate stats
    stats_list = []
    for method in methods:
        vals = auc_df.loc[auc_df["method"] == method, "auc"].values
        mean = vals.mean()
        se = vals.std(ddof=1) / np.sqrt(len(vals))
        low = mean - 1.96 * se
        high = mean + 1.96 * se
        stats_list.append({"method": method, "mean": mean, "low": low, "high": high})
    stats_df = pd.DataFrame(stats_list).set_index("method")

    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    forest_plot_auc(
        ax,
        stats_df,
        title="H3 – Batch separability (site ID AUC)\nLower is better (more harmonized)",
        x_label="AUC for dataset/site prediction",
        x_lim=(0.3, 1.0),
    )
    outpath = OUTDIR / "H3_batch_separability_forest.png"
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved batch separability forest plot to {outpath}")


# -----------------------------------------------------------------------------
# EXPERIMENT 3: PRESERVATION OF DISEASE SIGNAL (APTOS DR)
# -----------------------------------------------------------------------------

def load_aptos_with_features(
    merged: pd.DataFrame,
) -> pd.DataFrame:
    """
    Join APTOS subset of merged EyeQC table with train.csv DR labels.
    """
    print("\nLoading APTOS DR labels and joining with EyeQC features...")
    aptos_df = merged[merged["dataset"] == "APTOS"].copy()

    train = pd.read_csv(APTOS_TRAIN_CSV)
    # id_code corresponds to image_id
    df = aptos_df.merge(
        train,
        left_on="image_id",
        right_on="id_code",
        how="inner",
    )
    print(f"APTOS EyeQC rows: {aptos_df.shape[0]}, labelled DR rows after join: {df.shape[0]}")
    return df


def make_pseudo_batches(df: pd.DataFrame, feature_sets: Dict[str, List[str]]) -> pd.DataFrame:
    """
    Novel twist: define pseudo-sites within APTOS via unsupervised clustering
    on acquisition-sensitive metrics (illumination, vignetting, color, FOV).

    These pseudo-batches act as "scanner" surrogates for DR preservation experiments.
    """
    print("Defining pseudo-batches within APTOS via K-means on acquisition metrics...")

    cluster_cols = [
        "illumination_nonuniformity",
        "radial_vignetting",
        "fundus_fill_ratio",
        "dark_border_ratio",
        "r_mean", "g_mean", "b_mean",
    ]
    cluster_cols = [c for c in cluster_cols if c in df.columns]

    X_cluster = df[cluster_cols].astype(float)
    scaler = StandardScaler()
    Xc = scaler.fit_transform(X_cluster)

    km = KMeans(
        n_clusters=N_PSEUDO_BATCHES,
        random_state=RANDOM_STATE,
        n_init=10,
    )
    pseudo_batch = km.fit_predict(Xc)
    df = df.copy()
    df["pseudo_batch"] = pseudo_batch.astype(int)

    print("Pseudo-batch counts (approx. acquisition-style clusters):")
    print(df["pseudo_batch"].value_counts().sort_index())
    return df


def experiment3_disease_signal(
    merged: pd.DataFrame,
    feature_sets: Dict[str, List[str]],
):
    print("\n[Experiment 3] Disease signal preservation in DR grading (APTOS)...")

    set_plot_style()

    df = load_aptos_with_features(merged)
    df = make_pseudo_batches(df, feature_sets)

    hand_cols = feature_sets["handcrafted"]
    eyeqc_cols = feature_sets["eyeqc_modules"]
    emb_cols = feature_sets["embeddings"]

    # ---- NEW: drop rows with NaN/inf in all relevant features
    all_cols = hand_cols + eyeqc_cols + emb_cols
    df = drop_non_finite_rows(df, all_cols, desc="Exp3 DR disease signal")


    # Binary clinical label: referable DR (>= 2) vs no/mild
    y = (df["diagnosis"].values >= 2).astype(int)
    pseudo_batch = df["pseudo_batch"].values

    X_metrics = df[hand_cols].astype(float)
    X_emb = df[emb_cols].astype(float)
    X_eyeqc = df[eyeqc_cols].astype(float)

    # Unified base feature set: embeddings + handcrafted metrics
    X_base = pd.concat([X_emb, X_metrics], axis=1)

    skf = StratifiedKFold(
        n_splits=N_CV_FOLDS_DR,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    methods = [
        "Raw (metrics+emb)",
        "ComBat-LS on metrics",
        "EyeQC-LS on embeddings",
    ]
    auc_records = []           # global fold-level AUC
    auc_by_batch_records = []  # per-pseudo-batch AUC on held-out samples

    for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(X_base, y)):
        print(f"  DR CV Fold {fold_idx+1}/{N_CV_FOLDS_DR}...")

        y_tr, y_te = y[tr_idx], y[te_idx]
        pb_tr, pb_te = pseudo_batch[tr_idx], pseudo_batch[te_idx]

        X_base_tr = X_base.iloc[tr_idx]
        X_base_te = X_base.iloc[te_idx]

        # For convenience, also slice metrics and embeddings separately for LS
        X_metrics_tr = X_metrics.iloc[tr_idx]
        X_metrics_te = X_metrics.iloc[te_idx]
        X_emb_tr = X_emb.iloc[tr_idx]
        X_emb_te = X_emb.iloc[te_idx]

        # --- Method 1: Raw metrics + embeddings (no batch LS)
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_base_tr)
        X_te = scaler.transform(X_base_te)

        clf = LogisticRegression(
            max_iter=1000,
            n_jobs=-1,
        )
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)[:, 1]
        auc_global = roc_auc_score(y_te, proba)
        auc_records.append({"method": "Raw (metrics+emb)", "fold": fold_idx, "auc": auc_global})

        # Save per-pseudo-batch AUC
        for pb in np.unique(pb_te):
            mask = (pb_te == pb)
            if mask.sum() < 20 or len(np.unique(y_te[mask])) < 2:
                continue
            auc_batch = roc_auc_score(y_te[mask], proba[mask])
            auc_by_batch_records.append({
                "method": "Raw (metrics+emb)",
                "fold": fold_idx,
                "pseudo_batch": int(pb),
                "auc": auc_batch,
            })

        # --- Method 2: ComBat-LS on metrics only (pseudo_batch as batch)

        batch_tr_metrics = pd.Series(pb_tr, index=X_metrics_tr.index)
        batch_te_metrics = pd.Series(pb_te, index=X_metrics_te.index)

        params_metrics = fit_batch_ls_params(X_metrics_tr, batch_tr_metrics)
        X_metrics_tr_ls = apply_batch_ls(X_metrics_tr, batch_tr_metrics, params_metrics)
        X_metrics_te_ls = apply_batch_ls(X_metrics_te, batch_te_metrics, params_metrics)

        # Replace metrics in base with LS-harmonized ones
        X_tr_comb = pd.concat([X_emb_tr.reset_index(drop=True),
                               X_metrics_tr_ls.reset_index(drop=True)],
                              axis=1)
        X_te_comb = pd.concat([X_emb_te.reset_index(drop=True),
                               X_metrics_te_ls.reset_index(drop=True)],
                              axis=1)

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr_comb)
        X_te = scaler.transform(X_te_comb)

        clf = LogisticRegression(
            max_iter=1000,
            n_jobs=-1,
        )
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)[:, 1]
        auc_global = roc_auc_score(y_te, proba)
        auc_records.append({"method": "ComBat-LS on metrics", "fold": fold_idx, "auc": auc_global})

        for pb in np.unique(pb_te):
            mask = (pb_te == pb)
            if mask.sum() < 20 or len(np.unique(y_te[mask])) < 2:
                continue
            auc_batch = roc_auc_score(y_te[mask], proba[mask])
            auc_by_batch_records.append({
                "method": "ComBat-LS on metrics",
                "fold": fold_idx,
                "pseudo_batch": int(pb),
                "auc": auc_batch,
            })

        # --- Method 3: EyeQC-LS on embeddings (and EyeQC modules)
        # Concatenate EyeQC modules + embeddings, harmonize in that space
        X_eye_emb_tr = pd.concat([X_eyeqc.iloc[tr_idx].reset_index(drop=True),
                                  X_emb_tr.reset_index(drop=True)],
                                 axis=1)
        X_eye_emb_te = pd.concat([X_eyeqc.iloc[te_idx].reset_index(drop=True),
                                  X_emb_te.reset_index(drop=True)],
                                 axis=1)
        
                
        batch_tr_eye = pd.Series(pb_tr, index=X_eye_emb_tr.index)
        batch_te_eye = pd.Series(pb_te, index=X_eye_emb_te.index)

        params_eye = fit_batch_ls_params(X_eye_emb_tr, batch_tr_eye)
        X_eye_emb_tr_ls = apply_batch_ls(X_eye_emb_tr, batch_tr_eye, params_eye)
        X_eye_emb_te_ls = apply_batch_ls(X_eye_emb_te, batch_te_eye, params_eye)

        # For classification, use harmonized EyeQC+emb plus *raw* handcrafted metrics
        X_tr_comb = pd.concat([X_eye_emb_tr_ls.reset_index(drop=True),
                               X_metrics_tr.reset_index(drop=True)],
                              axis=1)
        X_te_comb = pd.concat([X_eye_emb_te_ls.reset_index(drop=True),
                               X_metrics_te.reset_index(drop=True)],
                              axis=1)

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr_comb)
        X_te = scaler.transform(X_te_comb)

        clf = LogisticRegression(
            max_iter=1000,
            n_jobs=-1,
        )
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)[:, 1]
        auc_global = roc_auc_score(y_te, proba)
        auc_records.append({"method": "EyeQC-LS on embeddings", "fold": fold_idx, "auc": auc_global})

        for pb in np.unique(pb_te):
            mask = (pb_te == pb)
            if mask.sum() < 20 or len(np.unique(y_te[mask])) < 2:
                continue
            auc_batch = roc_auc_score(y_te[mask], proba[mask])
            auc_by_batch_records.append({
                "method": "EyeQC-LS on embeddings",
                "fold": fold_idx,
                "pseudo_batch": int(pb),
                "auc": auc_batch,
            })

    # ---- Save metrics
    auc_df = pd.DataFrame(auc_records)
    auc_df.to_csv(OUTDIR / "disease_auc_summary.csv", index=False)
    print("Saved DR global AUC summary to disease_auc_summary.csv")

    auc_batch_df = pd.DataFrame(auc_by_batch_records)
    auc_batch_df.to_csv(OUTDIR / "disease_auc_by_pseudo_batch.csv", index=False)
    print("Saved DR per-pseudo-batch AUCs to disease_auc_by_pseudo_batch.csv")

    # ---- Global forest plot
    stats_list = []
    for method in methods:
        vals = auc_df.loc[auc_df["method"] == method, "auc"].values
        mean = vals.mean()
        se = vals.std(ddof=1) / np.sqrt(len(vals))
        low = mean - 1.96 * se
        high = mean + 1.96 * se
        stats_list.append({"method": method, "mean": mean, "low": low, "high": high})
    stats_df = pd.DataFrame(stats_list).set_index("method")

    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    forest_plot_auc(
        ax,
        stats_df,
        title="H3 – DR classification (APTOS) global AUC\nEyeQC-LS should preserve/improve disease signal",
        x_label="AUC for referable DR (>= R2)",
        x_lim=(0.5, 1.0),
    )
    outpath = OUTDIR / "H3_disease_auc_global_forest.png"
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved DR global AUC forest plot to {outpath}")

    # ---- Per-pseudo-batch line plot: AUC vs pseudo_batch
    fig, ax = plt.subplots(figsize=(5.0, 3.0))

    for method in methods:
        sub = auc_batch_df[auc_batch_df["method"] == method]
        if sub.empty:
            continue
        grouped = sub.groupby("pseudo_batch")["auc"].agg(["mean", "std", "count"]).reset_index()
        x = grouped["pseudo_batch"].values
        y = grouped["mean"].values
        se = grouped["std"].values / np.sqrt(grouped["count"].values.clip(min=1))
        ax.errorbar(
            x,
            y,
            yerr=1.96 * se,
            marker="o",
            linestyle="-",
            capsize=3,
            label=method,
        )

    ax.set_xlabel("Pseudo-batch (acquisition-style cluster)")
    ax.set_ylabel("AUC (referable DR)")
    ax.set_title(
        "H3 – DR AUC by pseudo-batch (APTOS)\n"
        "EyeQC-LS should reduce between-batch variability"
    )
    ax.set_xticks(sorted(auc_batch_df["pseudo_batch"].unique()))
    ax.set_ylim(0.4, 1.0)

    # Legend outside
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
    )

    outpath = OUTDIR / "H3_disease_auc_by_pseudo_batch.png"
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved DR per-pseudo-batch AUC plot to {outpath}")


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------

def main():
    global EYEQC_MASTER_CSV, FUNDUS_METRICS_CSV, APTOS_TRAIN_CSV, OUTDIR

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eyeqc-master-csv", required=True, help="eyeqc_master_modules.csv")
    ap.add_argument("--fundus-metrics-csv", required=True, help="fundus_metrics_all.csv")
    ap.add_argument("--aptos-train-csv", required=True, help="APTOS train.csv (id_code, diagnosis)")
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    EYEQC_MASTER_CSV = Path(args.eyeqc_master_csv)
    FUNDUS_METRICS_CSV = Path(args.fundus_metrics_csv)
    APTOS_TRAIN_CSV = Path(args.aptos_train_csv)
    OUTDIR = Path(args.outdir)
    OUTDIR.mkdir(parents=True, exist_ok=True)

    print("=== EyeQC Hypothesis 3 – Harmonization Experiments ===")

    merged, metrics = load_eyeqc_and_metrics()
    feature_sets = define_feature_sets(merged)

    # Experiment 1: clustering by dataset pre/post harmonization
    experiment1_clustering(merged, feature_sets)

    # Experiment 2: site separability (site-ID prediction AUC)
    experiment2_batch_separability(merged, feature_sets)

    # Experiment 3: DR disease signal preservation (APTOS, pseudo-sites)
    experiment3_disease_signal(merged, feature_sets)

    print("\nAll H3 experiments completed. Figures + CSVs in:", OUTDIR)


if __name__ == "__main__":
    main()

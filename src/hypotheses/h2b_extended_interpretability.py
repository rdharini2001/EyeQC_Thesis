#!/usr/bin/env python3
"""
H2 (extended) - interpretability analyses for EyeQC modules beyond the
basic correlation maps in h2_interpretable_modules.py (thesis Tables 4.3-4.5,
Sections 4.2.1-4.2.5): cross-dataset stability, radar "fingerprints",
partial regression, variance decomposition (Table 4.3), FIQS alignment
(Table 4.4, Cliff's delta), MOS-decile trends (Table 4.5), joint module
grids, per-module top/bottom metric tables, and (optionally) mixed-effects
models.

BUG FIX (vs. the original notebook cell this was extracted from): both
merges below used a basename-only join key with no dataset scoping. This
corpus has confirmed basename collisions across datasets (51 between FIQS
and REAL_FUNDUS alone, e.g. "00001.png" exists in both) - a plain basename
join therefore fans out and (a) inflates the modules+metrics merge beyond
the true corpus size, and (b) pulls non-FIQS images into the "FIQS" human-
label analyses. Both merge keys are now dataset-scoped (dataset+basename
for modules/metrics; an explicit dataset == "FIQS" filter before the FIQS
merge), which restores the exact FIQS n=2246 partition.

Assumes you have:
  - modules_csv: EyeQC modules + EyeQC_composite + dataset + image_path
  - metrics_csv: handcrafted fundus metrics + image_path
  - fiqs_csv   : optional FIQS labels with MOS and class (Reject/Usable/Good)
"""

import argparse
import sys
if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    # Windows consoles often default to a legacy codepage (e.g. cp1252) that
    # cannot encode the Greek/math symbols (eta, Delta, rho) used in this
    # script's print() calls, crashing mid-run. Force UTF-8 stdout/stderr.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
import os, json, math, random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

# Optional: mixed-effects models (skip if statsmodels unavailable)
try:
    import statsmodels.formula.api as smf
    HAS_STATSMODELS = True
except Exception:
    HAS_STATSMODELS = False

# ------------------ CONFIG ------------------
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--modules-csv", required=True, help="eyeqc_master_modules.csv")
ap.add_argument("--metrics-csv", required=True, help="Clean handcrafted-metrics CSV (dataset, image_id, image_path, <metrics>)")
ap.add_argument("--fiqs-csv", default=None, help="Optional FIQS_labels.csv")
ap.add_argument("--outdir", required=True)
_args = ap.parse_args()

modules_csv = _args.modules_csv
metrics_csv = _args.metrics_csv
fiqs_csv = _args.fiqs_csv or ""

OUT_ROOT = _args.outdir
os.makedirs(OUT_ROOT, exist_ok=True)

OUT_FIG = os.path.join(OUT_ROOT, "figures")
OUT_CSV = os.path.join(OUT_ROOT, "tables")
OUT_TXT = os.path.join(OUT_ROOT, "text")
for d in [OUT_FIG, OUT_CSV, OUT_TXT]:
    os.makedirs(d, exist_ok=True)

rng = np.random.default_rng(1337)

plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 220,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# ------------------ HELPERS ------------------
def log(msg: str):
    print(f"[H2_EXT] {msg}", flush=True)

def safe_read_csv(path: str, **kwargs) -> pd.DataFrame:
    if not os.path.exists(path):
        log(f"WARN: missing CSV {path}")
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, low_memory=False, **kwargs)
        log(f"Loaded {path} shape={df.shape}")
        return df
    except Exception as e:
        log(f"ERROR: failed to read {path}: {e}")
        return pd.DataFrame()

def normalize_image_key(df: pd.DataFrame, path_col: str) -> pd.Series:
    """Dataset-scoped basename key (see module docstring for why)."""
    basename = df[path_col].astype(str).apply(lambda p: os.path.basename(p).lower())
    if "dataset" in df.columns:
        return df["dataset"].astype(str).str.lower() + "::" + basename
    return basename

def infer_metric_cols(df: pd.DataFrame, exclude_cols) -> list:
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in num_cols if c not in exclude_cols]

def classify_metric_family(col: str) -> str:
    c = col.lower()
    if any(s in c for s in ["tenengrad", "lap", "sharp", "focus"]):
        return "sharpness"
    if any(s in c for s in ["fill", "coverage", "crop", "disc", "fov"]):
        return "coverage_fov"
    if any(s in c for s in ["illum", "vignett", "border", "artifact", "reflection", "shadow"]):
        return "artifacts_vignetting"
    if any(s in c for s in ["r_mean", "g_mean", "b_mean", "saturation", "color", "hue"]):
        return "color"
    if any(s in c for s in ["noise", "snr"]):
        return "noise"
    return "other"

def standardize(df: pd.DataFrame) -> pd.DataFrame:
    return (df - df.mean()) / df.std(ddof=0)

def cliff_delta(x, y):
    """Cliff's delta for two 1D arrays."""
    x = np.asarray(x); y = np.asarray(y)
    x = x[np.isfinite(x)]; y = y[np.isfinite(y)]
    if len(x) == 0 or len(y) == 0:
        return np.nan
    n1, n2 = len(x), len(y)
    # efficient approx: sort and count
    x_sorted = np.sort(x)
    y_sorted = np.sort(y)
    i = j = more = less = 0
    while i < n1 and j < n2:
        if x_sorted[i] > y_sorted[j]:
            more += (n1 - i)
            j += 1
        elif x_sorted[i] < y_sorted[j]:
            less += (n2 - j)
            i += 1
        else:
            i += 1
    return (more - less) / (n1 * n2)

def radar_factory(num_vars, frame='circle'):
    """Create a radar chart with `num_vars` axes."""
    # This helper is adapted from matplotlib radar chart examples.
    theta = np.linspace(0, 2 * np.pi, num_vars, endpoint=False)

    def draw_poly_patch(self):
        verts = [(np.cos(t), np.sin(t)) for t in theta]
        return plt.Polygon(verts, closed=True, edgecolor='k')

    def draw_circle_patch(self):
        return plt.Circle((0.5, 0.5), 0.5)

    from matplotlib.projections.polar import PolarAxes
    from matplotlib.projections import register_projection

    class RadarAxes(PolarAxes):
        name = 'radar'
        RESOLUTION = 1

        def fill(self, *args, **kwargs):
            closed = kwargs.pop('closed', True)
            return super().fill(closed=closed, *args, **kwargs)

        def plot(self, *args, **kwargs):
            lines = super().plot(*args, **kwargs)
            for line in lines:
                line.set_clip_on(False)
            return lines

        def set_varlabels(self, labels):
            self.set_thetagrids(theta * 180 / np.pi, labels)

    if frame == 'circle':
        pass
    elif frame == 'polygon':
        RadarAxes.draw_patch = draw_poly_patch

    register_projection(RadarAxes)
    return theta

# ------------------ LOAD & MERGE ------------------
df_mod = safe_read_csv(modules_csv)
df_met = safe_read_csv(metrics_csv)
if df_mod.empty or df_met.empty:
    raise RuntimeError("modules_csv or metrics_csv could not be loaded.")

# Identify module columns
canonical_modules = ["EyeQC_optics","EyeQC_fov","EyeQC_color","EyeQC_artifacts","EyeQC_semantic"]
modules = [c for c in canonical_modules if c in df_mod.columns]
if not modules:
    modules = [c for c in df_mod.columns if c.lower().startswith("eyeqc_")]
if not modules:
    raise RuntimeError("No EyeQC_* module columns found in modules_csv.")

log(f"Using module columns: {modules}")

# Merge on basename join_key
img_col_mod = "image_path" if "image_path" in df_mod.columns else df_mod.columns[0]
img_col_met = "image_path" if "image_path" in df_met.columns else df_met.columns[0]

df_mod = df_mod.copy()
df_met = df_met.copy()
df_mod["join_key"] = normalize_image_key(df_mod, img_col_mod)
df_met["join_key"] = normalize_image_key(df_met, img_col_met)

n_mod_in, n_met_in = len(df_mod), len(df_met)
df = pd.merge(df_mod, df_met, on="join_key", suffixes=("_mod","_met"), how="inner")
if len(df) > max(n_mod_in, n_met_in):
    log(f"WARNING: merged row count ({len(df)}) exceeds both input row counts "
        f"({n_mod_in}, {n_met_in}) - the join key is still fanning out.")

# --- NEW: unify / recover dataset column ---
if "dataset" not in df.columns:
    # try to find something like dataset_mod / dataset_met
    cand = [c for c in df.columns if c.lower().startswith("dataset")]
    if not cand:
        raise RuntimeError("Could not find any dataset-like column (e.g., 'dataset', 'dataset_mod', 'dataset_met').")
    # just pick the first candidate as canonical
    df["dataset"] = df[cand[0]]

log(f"Merged df shape: {df.shape}")


# Identify handcrafted metric columns
exclude = set(["join_key", img_col_mod, img_col_met] + modules + ["dataset","EyeQC_composite"])
metric_cols = infer_metric_cols(df, exclude_cols=exclude)
log(f"Identified {len(metric_cols)} handcrafted metric cols")

# Precompute global Spearman correlations (modules x metrics)
spearman_mat = pd.DataFrame(index=modules, columns=metric_cols, dtype=float)
pearson_mat  = pd.DataFrame(index=modules, columns=metric_cols, dtype=float)
for m in modules:
    for met in metric_cols:
        sub = df[[m, met]].dropna()
        if len(sub) >= 10:
            spearman_mat.loc[m, met] = sub[m].corr(sub[met], method="spearman")
            pearson_mat.loc[m, met]  = sub[m].corr(sub[met], method="pearson")
        else:
            spearman_mat.loc[m, met] = np.nan
            pearson_mat.loc[m, met]  = np.nan

spearman_mat.to_csv(os.path.join(OUT_CSV, "module_metric_spearman_global.csv"))
pearson_mat.to_csv(os.path.join(OUT_CSV, "module_metric_pearson_global.csv"))

# Also keep family labels for metrics
metric_families = {m: classify_metric_family(m) for m in metric_cols}
pd.DataFrame({"metric": list(metric_families.keys()),
              "family": list(metric_families.values())}
            ).to_csv(os.path.join(OUT_CSV, "metric_families.csv"), index=False)

# ============================================================
# 1) CROSS-DATASET STABILITY OF MODULE–METRIC SEMANTICS
# ============================================================
log("Running cross-dataset stability analysis...")

min_rows_site = 40
top_k_per_module = 8  # number of metrics per module to track across sites

# For each module, pick top-k metrics by |global Spearman|
top_pairs = []
for m in modules:
    row = spearman_mat.loc[m].dropna()
    if row.empty:
        continue
    top_metrics = row.abs().sort_values(ascending=False).head(top_k_per_module).index.tolist()
    for met in top_metrics:
        top_pairs.append((m, met))
top_pairs = sorted(set(top_pairs))

rows = []
for (ds, dsite) in df.groupby("dataset"):
    if len(dsite) < min_rows_site:
        continue
    for m, met in top_pairs:
        if m not in dsite.columns or met not in dsite.columns:
            continue
        sub = dsite[[m, met]].dropna()
        if len(sub) < 10:
            continue
        rho = sub[m].corr(sub[met], method="spearman")
        rows.append({"dataset": ds, "module": m, "metric": met, "spearman_rho": rho, "n": len(sub)})

df_stability = pd.DataFrame(rows)
df_stability.to_csv(os.path.join(OUT_CSV, "cross_dataset_module_metric_spearman.csv"), index=False)

# Violin / boxplots for rho distributions for each (module,metric) across datasets
if not df_stability.empty:
    for (m, met), sub_pair in df_stability.groupby(["module","metric"]):
        if sub_pair["dataset"].nunique() < 3:
            continue
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        ax.boxplot(sub_pair["spearman_rho"].values, labels=[f"{m} ↔ {met}"])
        ax.axhline(0.0, linestyle="--", linewidth=0.8, color="0.4")
        ax.set_ylabel("Spearman ρ across datasets")
        ax.set_title("Cross-dataset stability")
        fig.tight_layout()
        fig.savefig(os.path.join(
            OUT_FIG,
            f"H2_stability_box_{m}_{met}.png"
        ), bbox_inches="tight")
        plt.close(fig)

# ============================================================
# 2) RADAR PLOTS: MODULE "FINGERPRINTS" OVER METRIC FAMILIES
# ============================================================
log("Building radar plots for modules over metric families...")

families = sorted(set(metric_families.values()))
theta = radar_factory(len(families), frame='polygon')

for m in modules:
    vals = []
    for fam in families:
        cols_fam = [c for c, f in metric_families.items() if f == fam]
        if not cols_fam:
            vals.append(0.0)
            continue
        rhos = spearman_mat.loc[m, cols_fam].dropna().abs()
        vals.append(float(rhos.median()) if not rhos.empty else 0.0)

    vals = np.array(vals)

    fig, ax = plt.subplots(subplot_kw={'projection': 'radar'}, figsize=(4.0, 4.0))
    ax.plot(theta, vals, marker="o")
    ax.fill(theta, vals, alpha=0.25)
    ax.set_varlabels(families)
    ax.set_title(f"{m}: median |ρ| by metric family", pad=20)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_FIG, f"H2_radar_{m}.png"), bbox_inches="tight")
    plt.close(fig)

# ============================================================
# 3) PARTIAL REGRESSION: STANDARDIZED BETAS FOR KEY METRICS
# ============================================================
log("Running partial regression for key handcrafted metrics...")

candidate_metrics = [
    "tenengrad",
    "fundus_fill_ratio",
    "illumination_nonuniformity",
    "dark_border_ratio",
    "r_mean",
    "color_cast_rg",
]
key_metrics = [c for c in candidate_metrics if c in df.columns]
log(f"Key handcrafted metrics found: {key_metrics}")

rows_beta = []
for met in key_metrics:
    sub = df[modules + [met]].dropna()
    if len(sub) < 100:
        continue
    X = standardize(sub[modules])
    y = standardize(sub[[met]])[met]
    X_mat = X.values
    y_vec = y.values
    # add small ridge term for stability
    XtX = X_mat.T @ X_mat + 1e-6 * np.eye(X_mat.shape[1])
    Xty = X_mat.T @ y_vec
    beta = np.linalg.solve(XtX, Xty)
    for m, b in zip(modules, beta):
        rows_beta.append({"metric": met, "module": m, "std_beta": float(b)})

df_beta = pd.DataFrame(rows_beta)

if df_beta.empty:
    log("No valid partial regression rows found; skipping beta plots.")
else:
    df_beta.to_csv(os.path.join(OUT_CSV, "partial_regression_std_betas.csv"), index=False)

    # barplots per metric
    for met in df_beta["metric"].unique():
        sub = df_beta[df_beta["metric"] == met]
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        ax.bar(sub["module"], sub["std_beta"])
        ax.axhline(0.0, linestyle="--", linewidth=0.8, color="0.4")
        ax.set_title(f"Std. regression coefficients for {met}")
        ax.set_ylabel("Standardized β")
        plt.xticks(rotation=45, ha="right")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_FIG, f"H2_partial_regression_{met}.png"), bbox_inches="tight")
        plt.close(fig)

# ============================================================
# 4) VARIANCE DECOMPOSITION OF EyeQC_composite / Qclassic
# ============================================================
log("Running variance decomposition for EyeQC scalars...")

targets = []
if "EyeQC_composite" in df.columns:
    targets.append("EyeQC_composite")
if "Qclassic01_norm" in df.columns:
    targets.append("Qclassic01_norm")

rows_var = []
for tgt in targets:
    sub = df[modules + [tgt]].dropna()
    if len(sub) < 100:
        continue
    X = standardize(sub[modules])
    y = standardize(sub[[tgt]])[tgt]
    X_mat = X.values
    y_vec = y.values
    XtX = X_mat.T @ X_mat + 1e-6 * np.eye(X_mat.shape[1])
    Xty = X_mat.T @ y_vec
    beta = np.linalg.solve(XtX, Xty)
    # relative importance via squared beta
    imp = beta ** 2
    if imp.sum() > 0:
        imp = imp / imp.sum()
    for m, w in zip(modules, imp):
        rows_var.append({"target": tgt, "module": m, "rel_importance": float(w)})

df_var = pd.DataFrame(rows_var)
df_var.to_csv(os.path.join(OUT_CSV, "variance_decomposition_targets.csv"), index=False)

# grouped bar plot per target
for tgt in df_var["target"].unique():
    sub = df_var[df_var["target"] == tgt]
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.bar(sub["module"], sub["rel_importance"])
    ax.set_title(f"Relative importance of modules for {tgt}")
    ax.set_ylabel("Fraction of explained variance")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_FIG, f"H2_variance_decomp_{tgt}.png"), bbox_inches="tight")
    plt.close(fig)

# ============================================================
# 5 & 6) FIQS ALIGNMENT: MODULE vs CLASS + MODULE DECILES vs MOS
# ============================================================
log("Loading FIQS for human alignment analyses...")

fiqs = safe_read_csv(fiqs_csv)
df_fiqs_all = None

if not fiqs.empty:
    cols = {c.lower(): c for c in fiqs.columns}
    def pick(*names):
        for n in names:
            if n in fiqs.columns:
                return n
            if n.lower() in cols:
                return cols[n.lower()]
        return None

    idc  = pick("file_name","image_id","filename","img")
    qlc  = pick("qualityLevel","quality_level","grade","human_grade","class")
    mosc = pick("meanOpinionScore","MOS","mos","score")

    if idc and mosc:
        fiqs = fiqs.copy()
        fiqs["join_key"] = fiqs[idc].astype(str).apply(lambda p: os.path.basename(p).lower())
        fx_cols = ["join_key", mosc] + ([qlc] if qlc else [])
        fx = fiqs[fx_cols].dropna(subset=["join_key"]).copy()

        # IMPORTANT: restrict to the FIQS partition of df before joining on the
        # (dataset-agnostic) basename-only fx["join_key"] - see module docstring.
        df_fiqs_partition = df[df["dataset"].astype(str).str.upper() == "FIQS"].copy()
        df_fiqs_partition["join_key"] = df_fiqs_partition["join_key"].str.split("::").str[-1]
        merged_fiqs = df_fiqs_partition.merge(fx, on="join_key", how="inner")
        log(f"FIQS partition before label join: {len(df_fiqs_partition)} rows; "
            f"after join: {len(merged_fiqs)} rows (expect ~= FIQS label count).")
        if qlc:
            qmap = {
                "0":"Reject","1":"Usable","2":"Good",
                0:"Reject",1:"Usable",2:"Good",
                "reject":"Reject","usable":"Usable","good":"Good"
            }
            merged_fiqs["class"] = (
                merged_fiqs[qlc].astype(str).str.lower().map(qmap)
                           .fillna(merged_fiqs[qlc].astype(str))
            )
        else:
            merged_fiqs["class"] = np.nan

        df_fiqs_all = merged_fiqs.rename(columns={mosc: "MOS"})
        df_fiqs_all["MOS"] = pd.to_numeric(df_fiqs_all["MOS"], errors="coerce")

if df_fiqs_all is not None and not df_fiqs_all.empty:
    log(f"FIQS merge: {df_fiqs_all.shape} rows")

    # 5a) module vs FIQS class: effect sizes
    class_order = ["Reject","Usable","Good"]
    rows_eff = []
    for m in modules:
        for (c1, c2) in [("Reject","Usable"), ("Usable","Good"), ("Reject","Good")]:
            sub1 = df_fiqs_all[df_fiqs_all["class"] == c1][m].dropna()
            sub2 = df_fiqs_all[df_fiqs_all["class"] == c2][m].dropna()
            if len(sub1) < 20 or len(sub2) < 20:
                continue
            d = cliff_delta(sub1.values, sub2.values)
            rows_eff.append({
                "module": m,
                "class_pair": f"{c1}_vs_{c2}",
                "cliffs_delta": d,
                "n1": len(sub1),
                "n2": len(sub2),
            })
    df_eff = pd.DataFrame(rows_eff)
    df_eff.to_csv(os.path.join(OUT_CSV, "FIQS_module_cliffs_delta.csv"), index=False)

    # 5b) box/violin for module vs FIQS class (global)
    for m in modules:
        sub = df_fiqs_all[["class", m]].dropna()
        if sub["class"].nunique() < 2:
            continue
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        data = [sub.loc[sub["class"] == c, m].values for c in class_order if c in sub["class"].unique()]
        labels = [c for c in class_order if c in sub["class"].unique()]
        ax.boxplot(data, labels=labels, showfliers=True)
        ax.set_title(f"{m} by FIQS class (global)")
        ax.set_ylabel(m)
        ax.grid(axis="y", linestyle=":", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_FIG, f"H2_FIQS_box_{m}.png"), bbox_inches="tight")
        plt.close(fig)

    # 6) Module deciles vs MOS (dose–response)
    rows_deciles = []
    for m in modules:
        sub = df_fiqs_all[[m, "MOS"]].dropna()
        if len(sub) < 80:
            continue
        try:
            sub["decile"] = pd.qcut(sub[m], q=10, labels=False, duplicates="drop")
        except Exception:
            continue
        stats = sub.groupby("decile")["MOS"].agg(["median","mean","count"])
        q25 = sub.groupby("decile")["MOS"].quantile(0.25)
        q75 = sub.groupby("decile")["MOS"].quantile(0.75)
        dd = stats.copy()
        dd["q25"] = q25
        dd["q75"] = q75
        dd["module"] = m
        dd["decile_idx"] = dd.index.values
        rows_deciles.append(dd.reset_index(drop=True))

        # plot
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        ax.errorbar(dd["decile_idx"], dd["median"],
                    yerr=[dd["median"]-dd["q25"], dd["q75"]-dd["median"]],
                    fmt="o-", capsize=3)
        ax.set_title(f"MOS vs {m} deciles")
        ax.set_xlabel("Module decile (low → high)")
        ax.set_ylabel("MOS")
        ax.grid(True, linestyle=":", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_FIG, f"H2_MOS_deciles_{m}.png"), bbox_inches="tight")
        plt.close(fig)

    if rows_deciles:
        df_deciles = pd.concat(rows_deciles, ignore_index=True)
        df_deciles.to_csv(os.path.join(OUT_CSV, "MOS_vs_module_deciles.csv"), index=False)

# ============================================================
# 7) JOINT MODULE GRIDS (2D failure-mode maps)
# ============================================================
log("Building joint module grids...")

pairs = []
if "EyeQC_optics" in modules and "EyeQC_artifacts" in modules:
    pairs.append(("EyeQC_optics","EyeQC_artifacts"))
if "EyeQC_fov" in modules and "EyeQC_artifacts" in modules:
    pairs.append(("EyeQC_fov","EyeQC_artifacts"))
if "EyeQC_optics" in modules and "EyeQC_fov" in modules:
    pairs.append(("EyeQC_optics","EyeQC_fov"))

candidate_summary_metrics = [m for m in ["EyeQC_composite","tenengrad","fundus_fill_ratio","illumination_nonuniformity"] if m in df.columns]

for m1, m2 in pairs:
    sub = df[[m1, m2] + candidate_summary_metrics].dropna()
    if len(sub) < 200:
        continue
    q1_m1, q2_m1 = sub[m1].quantile([1/3, 2/3])
    q1_m2, q2_m2 = sub[m2].quantile([1/3, 2/3])
    def bin_axis(x, q1, q2):
        return np.where(x <= q1, "low", np.where(x >= q2, "high", "mid"))
    sub["bin_m1"] = bin_axis(sub[m1].values, q1_m1, q2_m1)
    sub["bin_m2"] = bin_axis(sub[m2].values, q1_m2, q2_m2)

    # Table of median summary metrics per 3x3 bin
    rows_grid = []
    for b1 in ["low","mid","high"]:
        for b2 in ["low","mid","high"]:
            cell = sub[(sub["bin_m1"] == b1) & (sub["bin_m2"] == b2)]
            if len(cell) == 0:
                row = {"bin_m1": b1, "bin_m2": b2, "n": 0}
                for sm in candidate_summary_metrics:
                    row[f"median_{sm}"] = np.nan
            else:
                row = {"bin_m1": b1, "bin_m2": b2, "n": int(len(cell))}
                for sm in candidate_summary_metrics:
                    row[f"median_{sm}"] = float(cell[sm].median())
            rows_grid.append(row)
    df_grid = pd.DataFrame(rows_grid)
    fname = f"joint_grid_{m1}_vs_{m2}.csv"
    df_grid.to_csv(os.path.join(OUT_CSV, fname), index=False)

    # Heatmap of median EyeQC_composite (if available)
    if "EyeQC_composite" in candidate_summary_metrics:
        pivot = df_grid.pivot(index="bin_m2", columns="bin_m1", values="median_EyeQC_composite")
        fig, ax = plt.subplots(figsize=(3.8, 3.3))
        im = ax.imshow(pivot.values, vmin=np.nanmin(pivot.values), vmax=np.nanmax(pivot.values), aspect="auto")
        ax.set_xticks(range(3)); ax.set_xticklabels(["low","mid","high"])
        ax.set_yticks(range(3)); ax.set_yticklabels(["low","mid","high"])
        ax.set_xlabel(m1 + " tertile")
        ax.set_ylabel(m2 + " tertile")
        ax.set_title("Median EyeQC_composite")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cbar.set_label("EyeQC_composite")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_FIG, f"H2_joint_grid_{m1}_vs_{m2}.png"), bbox_inches="tight")
        plt.close(fig)

# ============================================================
# 8) TOP/BOTTOM METRIC TABLES PER MODULE
# ============================================================
log("Building top/bottom metric tables per module...")

K = 10
topbottom_rows = []
for m in modules:
    row = spearman_mat.loc[m].dropna()
    if row.empty:
        continue
    sorted_pos = row.sort_values(ascending=False)
    sorted_neg = row.sort_values(ascending=True)
    for rank, (met, rho) in enumerate(sorted_pos.head(K).items(), start=1):
        topbottom_rows.append({"module": m, "type": "top_pos", "rank": rank, "metric": met, "spearman_rho": float(rho),
                               "family": metric_families.get(met,"other")})
    for rank, (met, rho) in enumerate(sorted_neg.head(K).items(), start=1):
        topbottom_rows.append({"module": m, "type": "top_neg", "rank": rank, "metric": met, "spearman_rho": float(rho),
                               "family": metric_families.get(met,"other")})

df_topbottom = pd.DataFrame(topbottom_rows)
df_topbottom.to_csv(os.path.join(OUT_CSV, "module_top_bottom_metrics.csv"), index=False)

# ============================================================
# 9) OPTIONAL: MIXED-EFFECTS MODELS (MOS ~ MODULES + (1|dataset))
# ============================================================
if HAS_STATSMODELS and df_fiqs_all is not None and not df_fiqs_all.empty:
    log("Running mixed-effects model MOS ~ modules + (1|dataset)...")
    # Build formula dynamically
    formula = "MOS ~ " + " + ".join(modules)
    try:
        # statsmodels MixedLM uses a slightly different interface; use mixedlm
        import statsmodels.api as sm
        md = sm.MixedLM.from_formula(formula, groups="dataset", data=df_fiqs_all.dropna(subset=modules+["MOS","dataset"]))
        mdf = md.fit(reml=False, method="lbfgs", maxiter=200)
        with open(os.path.join(OUT_TXT, "mixed_effects_MOS_modules.txt"), "w") as f:
            f.write(str(mdf.summary()))
        log("Mixed-effects model fit; summary written.")
    except Exception as e:
        log(f"Mixed-effects model failed: {e}")
else:
    log("Skipping mixed-effects models (no statsmodels or no FIQS data).")

# ------------------ MANIFEST ------------------
manifest = {
    "modules_used": modules,
    "n_rows_merged": int(df.shape[0]),
    "n_metrics": int(len(metric_cols)),
    "has_fiqs": bool(df_fiqs_all is not None and not df_fiqs_all.empty),
    "figures": sorted(os.listdir(OUT_FIG)),
    "tables": sorted(os.listdir(OUT_CSV)),
    "text_summaries": sorted(os.listdir(OUT_TXT)),
}
with open(os.path.join(OUT_ROOT, "H2_extended_manifest.json"), "w") as f:
    json.dump(manifest, f, indent=2)

log("DONE: Extended H2 analyses complete.")
print(json.dumps(manifest, indent=2))
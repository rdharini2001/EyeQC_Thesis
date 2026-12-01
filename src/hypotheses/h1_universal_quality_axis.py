#!/usr/bin/env python3
"""
H1 - EyeQC composite as a universal, dataset-agnostic fundus quality axis
(thesis Tables 4.1-4.2, Section 4.1). Labels are derived ONLY from the
classical, label-free Qclassic01_norm axis (never from EyeQC itself), so
comparisons against EyeQC_composite / tenengrad / entropy / fundus_fill_ratio
are leakage-free. FIQS human-label alignment is run only if --fiqs-csv is
given and non-empty.
"""

import argparse
import sys
if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    # Windows consoles often default to a legacy codepage (e.g. cp1252) that
    # cannot encode the Greek/math symbols (eta, Delta, rho) used in this
    # script's print() calls, crashing mid-run. Force UTF-8 stdout/stderr.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
import os
import json
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import spearmanr

rng = np.random.default_rng(1337)

# --------------- CONFIG ---------------
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--master-csv", required=True, help="eyeqc_master_modules.csv")
ap.add_argument("--fiqs-csv", default=None, help="Optional FIQS human-label CSV (file_name/image_id, qualityLevel, MOS)")
ap.add_argument("--out-csv-dir", required=True)
ap.add_argument("--out-fig-dir", required=True)
_args = ap.parse_args()

MASTER_CSV = _args.master_csv
FIQS_CSV = _args.fiqs_csv or ""

OUT_CSV = _args.out_csv_dir
OUT_FIG = _args.out_fig_dir

REF_AXIS = "Qclassic01_norm"                        # external axis for labels
METRICS  = ["EyeQC_composite", "tenengrad", "entropy", "fundus_fill_ratio"]

# Discriminability label designs (reduce "too-perfect" AUCs):
REJECT_FRAC = 0.15             # Reject = bottom 15% on REF_AXIS; Non-reject = others
NEAR_LOW, NEAR_HIGH = 0.40, 0.60   # Middle-slice bandwidth on REF_AXIS

# Bootstrap
N_BOOT = 500
MIN_SAMPLES_FOR_AUC = 60
MAX_PER_CLASS = 2000

os.makedirs(OUT_CSV, exist_ok=True)
os.makedirs(OUT_FIG, exist_ok=True)

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# --------------- Utils ---------------
def safe_read_csv(path):
    if not os.path.exists(path):
        print(f"[WARN] Missing: {path}")
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, low_memory=False)
        print(f"[INFO] Loaded {path} shape={df.shape}")
        return df
    except Exception as e:
        print(f"[ERROR] Read fail {path}: {e}")
        return pd.DataFrame()

def stem_lower(x):
    """Return lowercase filename stem without path/extension."""
    if pd.isna(x):
        return None
    s = str(x).replace("\\", "/").split("/")[-1]
    if "." in s:
        s = ".".join(s.split(".")[:-1])
    return s.lower()


def strat_boot_auc(scores, labels, n_boot=N_BOOT):
    """ROC AUC with stratified bootstrap 95% CI."""
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, float)
    m = np.isfinite(scores) & np.isfinite(labels)
    scores, labels = scores[m], labels[m]
    if len(np.unique(labels)) < 2 or len(labels) < MIN_SAMPLES_FOR_AUC:
        return np.nan, (np.nan, np.nan), 0
    auc0 = roc_auc_score(labels, scores)
    pos = np.where(labels == 1)[0]
    neg = np.where(labels == 0)[0]
    aucs = []
    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos, size=len(pos), replace=True),
            rng.choice(neg, size=len(neg), replace=True)
        ])
        aucs.append(roc_auc_score(labels[idx], scores[idx]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return float(auc0), (float(lo), float(hi)), len(labels)

def make_reject_labels(s, q=REJECT_FRAC):
    """Binary labels: 1=non-reject, 0=reject; reject=bottom q on REF_AXIS."""
    s = pd.to_numeric(s, errors="coerce")
    thr = s.quantile(q)
    y = (s > thr).astype(int).to_numpy()     # positives = non-reject
    return y, float(thr)

def middle_slice_labels(s, low=NEAR_LOW, high=NEAR_HIGH):
    """Within [low,high] quantiles of REF_AXIS, split by median in-slice."""
    s = pd.to_numeric(s, errors="coerce")
    ql, qh = s.quantile(low), s.quantile(high)
    mask = (s >= ql) & (s <= qh)
    slice_vals = s[mask]
    if slice_vals.empty:
        return np.array([]), np.array([], dtype=bool), (float("nan"), float("nan"))
    med = slice_vals.median()
    y = (slice_vals > med).astype(int).to_numpy()  # 1=above median (slightly better)
    return y, mask.to_numpy(), (float(ql), float(qh))

def forest_plot(df_auc, metric, filename):
    """One forest plot per metric: datasets on y, AUC with 95% CI on x."""
    sub = df_auc[df_auc["metric"] == metric].dropna(subset=["auc"])
    if sub.empty:
        return
    sub = sub.sort_values("dataset")
    y = np.arange(len(sub))
    fig, ax = plt.subplots(figsize=(6, 0.35 * len(sub) + 1.5))
    ax.errorbar(
        sub["auc"], y,
        xerr=[sub["auc"] - sub["ci_lo"], sub["ci_hi"] - sub["auc"]],
        fmt="o", capsize=3
    )
    ax.axvline(0.5, linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(sub["dataset"])
    ax.set_xlabel("ROC AUC (95% CI)")
    ax.set_title(f"Forest plot – {metric}")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_FIG, filename), dpi=220, bbox_inches="tight")
    plt.close(fig)

def kendalls_w(rank_mat):
    """
    Kendall’s W (coefficient of concordance) for an n×m rank matrix.
    rank_mat: DataFrame with index=datasets (n), columns=metrics (m), values=rank (1=best).
    Ties: use average ranks (already what pandas.rank does).
    """
    R = rank_mat.values
    n, m = R.shape
    Ri = R.sum(axis=1)
    Rbar = Ri.mean()
    S = np.sum((Ri - Rbar) ** 2)
    W = 12 * S / (m ** 2 * (n ** 3 - n)) if n > 1 else np.nan
    return float(W)

# --- Threshold for target specificity (robust) ---
def pick_threshold_for_specificity(scores, labels, target_spec=0.90):
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, int)   # 1 = non-reject, 0 = reject
    y_pos = 1 - labels                 # positive=reject
    fpr, tpr, thr = roc_curve(y_pos, -scores)  # smaller score => reject
    spec = 1 - fpr
    ok = np.where(spec >= target_spec)[0]
    i = int(ok[np.argmax(spec[ok])]) if ok.size else int(np.argmax(spec))
    eyeqc_thr = -thr[i]
    return float(eyeqc_thr), float(spec[i]), float(tpr[i])

def small_legend(ax, loc="center left"):
    leg = ax.legend(loc=loc, bbox_to_anchor=(1.01, 0.5),
                    frameon=False, fontsize=8)
    return leg

# --- Kendall’s W helper on AUC tables ---
def ranks_from_auc(df_auc):
    pivot = (df_auc.pivot(index="dataset", columns="metric", values="auc")
                  .dropna(how="any"))   # only datasets with ALL metrics
    if pivot.shape[0] < 2 or pivot.shape[1] < 2:
        return np.nan, pd.DataFrame()
    ranks = pivot.rank(axis=1, ascending=False, method="average")
    W = kendalls_w(ranks)
    return W, ranks

# --------------- Load data ---------------
master = safe_read_csv(MASTER_CSV)
need = {"dataset", "image_id", REF_AXIS} | set(METRICS)
miss = [c for c in need if c not in master.columns]
if miss:
    raise ValueError(f"Master is missing: {miss}")

for c in [REF_AXIS] + METRICS:
    master[c] = pd.to_numeric(master[c], errors="coerce")
master = master.dropna(subset=[REF_AXIS]).copy()
master["image_id_norm"] = master["image_id"].map(stem_lower)
master = master[master["dataset"].notna()].copy()

# --------------- E1a: Reject vs non-reject (less "perfect") ---------------
# y=1 non-reject, y=0 reject; reject is bottom REJECT_FRAC on REF_AXIS per-dataset
rows = []
for ds, d in master.groupby("dataset"):
    y, thr = make_reject_labels(d[REF_AXIS], q=REJECT_FRAC)
    # downsample to avoid huge imbalance
    idx_pos = np.where(y == 1)[0]
    idx_neg = np.where(y == 0)[0]
    if len(idx_neg) == 0 or len(idx_pos) == 0:
        continue
    n_neg = len(idx_neg)
    n_pos = min(len(idx_pos), n_neg * 2)  # keep some imbalance but not extreme
    idx_pos = rng.choice(idx_pos, size=n_pos, replace=False)
    idx = np.concatenate([idx_neg, idx_pos])
    y_sub = y[idx]
    for m in METRICS:
        auc, (lo, hi), n = strat_boot_auc(d[m].to_numpy()[idx], y_sub, n_boot=N_BOOT)
        rows.append({
            "dataset": ds,
            "metric": m,
            "auc": auc,
            "ci_lo": lo,
            "ci_hi": hi,
            "n": n,
            "design": "reject_vs_rest"
        })
e1_reject = pd.DataFrame(rows)
e1_reject.to_csv(os.path.join(OUT_CSV, "E1_reject_vs_rest_auc.csv"), index=False)

# Forest plots: one per metric
for m in METRICS:
    forest_plot(e1_reject, m, f"E1_forest_{m}.png")

# --------------- E1b: Middle-slice difficulty (40–60th pct on REF_AXIS) ---------------
rows = []
for ds, d in master.groupby("dataset"):
    y_mid, mask_mid, (qlo, qhi) = middle_slice_labels(d[REF_AXIS])
    if len(y_mid) < MIN_SAMPLES_FOR_AUC:
        continue
    for m in METRICS:
        auc, (lo, hi), n = strat_boot_auc(
            d.loc[mask_mid, m].to_numpy(),
            y_mid,
            n_boot=N_BOOT
        )
        rows.append({
            "dataset": ds,
            "metric": m,
            "auc": auc,
            "ci_lo": lo,
            "ci_hi": hi,
            "n": n,
            "design": "middle_slice"
        })
e1_middle = pd.DataFrame(rows)
e1_middle.to_csv(os.path.join(OUT_CSV, "E1_middle_slice_auc.csv"), index=False)

# Forest plots for middle-slice
for m in METRICS:
    forest_plot(e1_middle, m, f"E1_middle_forest_{m}.png")

# --------------- E1c: Rank-consistency (Kendall’s W) ----------------------
W_reject, ranks_reject = ranks_from_auc(e1_reject)
W_middle, ranks_middle = ranks_from_auc(e1_middle)
pd.DataFrame([
    {"design": "reject_vs_rest", "kendalls_W": W_reject},
    {"design": "middle_slice",   "kendalls_W": W_middle}
]).to_csv(os.path.join(OUT_CSV, "E1_kendallsW_summary.csv"), index=False)
ranks_reject.to_csv(os.path.join(OUT_CSV, "E1_ranks_reject.csv"))
ranks_middle.to_csv(os.path.join(OUT_CSV, "E1_ranks_middle.csv"))

# --------------- E1d: Threshold transfer (EyeQC only; ROC-based) ----------
# Pick source dataset with most images; learn EyeQC threshold achieving ~90% specificity for "reject",
# then apply the SAME threshold to all datasets and report sensitivity/specificity.

source_ds = master["dataset"].value_counts().idxmax()
src = master[master["dataset"] == source_ds]
y_src, thr_src = make_reject_labels(src[REF_AXIS], q=REJECT_FRAC)
eye_thr, src_spec, src_tpr = pick_threshold_for_specificity(
    src["EyeQC_composite"].to_numpy(),
    y_src,
    target_spec=0.90
)

rows = []
for ds, d in master.groupby("dataset"):
    y, _ = make_reject_labels(d[REF_AXIS], q=REJECT_FRAC)
    # apply fixed threshold: predict reject if EyeQC <= eye_thr
    scores = d["EyeQC_composite"].to_numpy()
    y_pred_reject = (scores <= eye_thr).astype(int)   # 1=reject
    y_true_reject = 1 - y                             # 1=reject (because y=1 non-reject)

    TP = int(np.sum((y_pred_reject == 1) & (y_true_reject == 1)))
    TN = int(np.sum((y_pred_reject == 0) & (y_true_reject == 0)))
    FP = int(np.sum((y_pred_reject == 1) & (y_true_reject == 0)))
    FN = int(np.sum((y_pred_reject == 0) & (y_true_reject == 1)))
    sens = TP / (TP + FN) if (TP + FN) > 0 else np.nan
    spec = TN / (TN + FP) if (TN + FP) > 0 else np.nan
    rows.append({
        "dataset": ds,
        "source": source_ds,
        "eyeqc_threshold": eye_thr,
        "reject_sensitivity": sens,
        "reject_specificity": spec,
        "n": int(len(d))
    })
thr_transfer = pd.DataFrame(rows).sort_values("dataset")
thr_transfer.to_csv(os.path.join(OUT_CSV, "E1_threshold_transfer_eyeqc.csv"), index=False)

# dumbbell-like plot of sensitivity/specificity per dataset
fig, ax = plt.subplots(figsize=(7, 0.35 * len(thr_transfer) + 1.5))
y = np.arange(len(thr_transfer))
ax.hlines(y, thr_transfer["reject_sensitivity"], thr_transfer["reject_specificity"])
ax.plot(thr_transfer["reject_sensitivity"], y, "o", label="Sensitivity (reject)")
ax.plot(thr_transfer["reject_specificity"], y, "s", label="Specificity (reject)")
ax.set_yticks(y)
ax.set_yticklabels(thr_transfer["dataset"])
ax.set_xlabel("Performance with fixed EyeQC threshold")
ax.set_title(f"Threshold transfer (source={source_ds}, target spec≈0.90 @ source)")
small_legend(ax)
fig.tight_layout()
fig.savefig(os.path.join(OUT_FIG, "E1_threshold_transfer_eyeqc.png"),
            dpi=220, bbox_inches="tight")
plt.close(fig)

# --------------- E3: FIQS calibration / monotonicity + sitewise alignment --
fiqs = safe_read_csv(FIQS_CSV)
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

    idc  = pick("file_name", "image_id", "filename", "img")
    qlc  = pick("qualityLevel", "quality_level", "grade", "human_grade", "class")
    mosc = pick("meanOpinionScore", "MOS", "mos", "score")

    if idc:
        fiqs["image_id_norm"] = fiqs[idc].map(stem_lower)
        keep = ["image_id_norm"] + ([qlc] if qlc else []) + ([mosc] if mosc else [])
        fx = fiqs[keep].dropna(subset=["image_id_norm"]).copy()
        # IMPORTANT: restrict the join to the FIQS partition of the master table
        # before merging on the (dataset-agnostic) basename-derived key. Without
        # this filter, any other dataset whose images happen to share a basename
        # with a FIQS image (confirmed: FIQS/REAL_FUNDUS share 51 basenames such
        # as "00001.png") would be silently pulled into the "FIQS" human-label
        # alignment analysis (E3), inflating n beyond the true FIQS count.
        master_fiqs_only = master[master["dataset"] == "FIQS"]
        merged_fiqs = master_fiqs_only.merge(fx, on="image_id_norm", how="inner")

        if len(merged_fiqs) >= 50:
            # normalise class labels if available
            if qlc:
                qmap = {
                    "0": "Reject", "1": "Usable", "2": "Good",
                    0: "Reject", 1: "Usable", 2: "Good",
                    "reject": "Reject", "usable": "Usable", "good": "Good"
                }
                merged_fiqs["class"] = (
                    merged_fiqs[qlc].astype(str).str.lower().map(qmap)
                                       .fillna(merged_fiqs[qlc].astype(str))
                )
            else:
                merged_fiqs["class"] = np.nan

            df_fiqs_all = merged_fiqs.rename(
                columns={mosc: "MOS"} if mosc else {}
            )

            # Ensure numeric EyeQC & MOS
            df_fiqs_all["EyeQC_composite"] = pd.to_numeric(
                df_fiqs_all["EyeQC_composite"], errors="coerce"
            )
            if mosc:
                df_fiqs_all["MOS"] = pd.to_numeric(df_fiqs_all["MOS"], errors="coerce")

            # ---- (1) Per-site EyeQC vs FIQS class boxplots ----
            if "class" in df_fiqs_all.columns:
                sites = sorted(df_fiqs_all["dataset"].dropna().unique())
                for ds in sites:
                    sub = df_fiqs_all[df_fiqs_all["dataset"] == ds]
                    order = [x for x in ["Reject", "Usable", "Good"]
                             if x in sub["class"].unique()]
                    if len(order) < 2:
                        continue  # need ≥2 classes to show a meaningful boxplot

                    data = [
                        sub.loc[sub["class"] == c, "EyeQC_composite"]
                           .astype(float).dropna().values
                        for c in order
                    ]

                    fig, ax = plt.subplots(figsize=(5.2, 3.4))
                    bp = ax.boxplot(
                        data, labels=order, patch_artist=True, showfliers=True
                    )

                    palette = ["#DD6B66", "#68A1D9", "#7FB069"]  # Reject, Usable, Good
                    for b, col in zip(bp["boxes"], palette[:len(order)]):
                        b.set(facecolor=col, alpha=0.65, edgecolor="#333333")
                    for median in bp["medians"]:
                        median.set(color="#333333", linewidth=1.6)

                    ax.set_title(f"{ds}: EyeQC by FIQS class")
                    ax.set_ylabel("EyeQC_composite")
                    ax.grid(axis="y", linestyle=":", alpha=0.35)
                    fig.tight_layout()
                    fig.savefig(
                        os.path.join(OUT_FIG,
                                     f"E3_FIQS_site_{ds}_EyeQC_by_class.png"),
                        dpi=220, bbox_inches="tight"
                    )
                    plt.close(fig)

                # ---- (1b) Per-site EyeQC medians by class summary CSV ----
                rows_cls = []
                for ds in sites:
                    sub = df_fiqs_all[df_fiqs_all["dataset"] == ds]
                    for c in ["Reject", "Usable", "Good"]:
                        vals = sub.loc[sub["class"] == c,
                                       "EyeQC_composite"].astype(float).dropna().values
                        rows_cls.append({
                            "dataset": ds,
                            "class": c,
                            "n": int(len(vals)),
                            "median": float(np.median(vals)) if len(vals) > 0 else np.nan
                        })
                pd.DataFrame(rows_cls).to_csv(
                    os.path.join(OUT_CSV, "E3_FIQS_class_summary.csv"),
                    index=False
                )

            # ---- (2) Calibration / monotonicity vs MOS (global) ----
            if mosc:
                e = df_fiqs_all[["EyeQC_composite", "MOS"]].copy()
                e = e.dropna()
                if not e.empty:
                    # deciles on EyeQC
                    e["decile"] = pd.qcut(
                        e["EyeQC_composite"],
                        q=10,
                        labels=False,
                        duplicates="drop"
                    )
                    med = e.groupby("decile")["MOS"].median()
                    q25 = e.groupby("decile")["MOS"].quantile(0.25)
                    q75 = e.groupby("decile")["MOS"].quantile(0.75)
                    dec = med.index.to_numpy()

                    fig, ax = plt.subplots(figsize=(5.2, 3.6))
                    ax.errorbar(
                        dec, med.to_numpy(),
                        yerr=[
                            med.to_numpy() - q25.to_numpy(),
                            q75.to_numpy() - med.to_numpy()
                        ],
                        fmt="o-", capsize=3
                    )
                    ax.set_xlabel("EyeQC decile (low → high)")
                    ax.set_ylabel("FIQS MOS (0–100)")
                    ax.set_title("Calibration: MOS vs EyeQC deciles")
                    fig.tight_layout()
                    fig.savefig(
                        os.path.join(OUT_FIG, "E3_MOS_vs_EyeQC_deciles.png"),
                        dpi=220, bbox_inches="tight"
                    )
                    plt.close(fig)

                    # Spearman trend
                    rho = spearmanr(dec, med.to_numpy())
                    # Cuzick-style permutation trend test on slope
                    x = dec.astype(float)
                    y_vals = med.to_numpy().astype(float)
                    slope = np.polyfit(x, y_vals, 1)[0]
                    perm_slopes = []
                    for _ in range(2000):
                        y_perm = rng.permutation(y_vals)
                        perm_slopes.append(np.polyfit(x, y_perm, 1)[0])
                    perm_slopes = np.asarray(perm_slopes)
                    p_perm = (np.sum(perm_slopes >= slope) + 1) / (len(perm_slopes) + 1)

                    pd.DataFrame({
                        "spearman_rho": [rho.correlation],
                        "spearman_p": [rho.pvalue],
                        "perm_trend_slope": [slope],
                        "perm_p_greater_equal_slope": [p_perm],
                        "n": [int(len(e))]
                    }).to_csv(
                        os.path.join(OUT_CSV, "E3_monotonicity_stats.csv"),
                        index=False
                    )

            # ---- (3) Site-wise Spearman correlation (EyeQC ↔ MOS) ----
            if mosc:
                df_corr = df_fiqs_all.dropna(
                    subset=["dataset", "EyeQC_composite", "MOS"]
                ).copy()
                df_corr["EyeQC_composite"] = pd.to_numeric(
                    df_corr["EyeQC_composite"], errors="coerce"
                )
                df_corr["MOS"] = pd.to_numeric(df_corr["MOS"], errors="coerce")
                df_corr = df_corr.dropna(subset=["EyeQC_composite", "MOS"])

                rows_corr = []
                for ds, dsite in df_corr.groupby("dataset"):
                    if len(dsite) < 30:
                        continue
                    x = (dsite["EyeQC_composite"] - dsite["EyeQC_composite"].mean()) \
                        / dsite["EyeQC_composite"].std(ddof=0)
                    y = (dsite["MOS"] - dsite["MOS"].mean()) / dsite["MOS"].std(ddof=0)
                    r, p = spearmanr(x, y)
                    rows_corr.append({
                        "dataset": ds,
                        "spearman_rho": r,
                        "spearman_p": p,
                        "n": len(dsite)
                    })
                site_corr = pd.DataFrame(rows_corr)
                site_corr.to_csv(
                    os.path.join(OUT_CSV, "E3_sitewise_spearman_eyeqc_mos.csv"),
                    index=False
                )
                print("Site-wise EyeQC–MOS Spearman:\n", site_corr)
                if not site_corr.empty:
                    print("Median rho:", site_corr["spearman_rho"].median())

            # ---- (4) EyeQC medians by FIQS class per site – multi-panel plot ----
            if "class" in df_fiqs_all.columns:
                classes_order = ["Reject", "Usable", "Good"]
                sites = sorted(df_fiqs_all["dataset"].dropna().unique())

                fig, axes = plt.subplots(
                    len(sites), 1,
                    figsize=(5.2, 1.8 * len(sites)),
                    sharex=True
                )
                if len(sites) == 1:
                    axes = [axes]

                for ax, ds in zip(axes, sites):
                    sub = df_fiqs_all[df_fiqs_all["dataset"] == ds]
                    medians = (
                        sub.groupby("class")["EyeQC_composite"]
                           .median()
                           .reindex(classes_order)
                    )
                    ax.plot(classes_order, medians.values, marker="o")
                    ax.set_ylabel(ds, rotation=0, labelpad=28, va="center")
                    ax.grid(axis="y", linestyle=":", alpha=0.35)

                axes[-1].set_xticks(range(len(classes_order)))
                axes[-1].set_xticklabels(classes_order)
                axes[-1].set_xlabel("FIQS human class")
                fig.suptitle("EyeQC median by FIQS class across sites", fontsize=12)
                fig.tight_layout(rect=[0, 0, 1, 0.96])
                fig.savefig(
                    os.path.join(OUT_FIG,
                                 "E3_EyeQC_median_by_class_per_site.png"),
                    dpi=300, bbox_inches="tight"
                )
                plt.close(fig)

# --------------- Additional analyses: dominance & ΔAUC etc. ---------------
reject = e1_reject.copy()
middle = e1_middle.copy()

BASELINES = ["tenengrad", "entropy", "fundus_fill_ratio"]

def dominance_counts(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each baseline metric, count in how many datasets EyeQC has higher / lower / equal AUC.
    """
    piv = df.pivot(index="dataset", columns="metric", values="auc")
    eye = piv["EyeQC_composite"]
    stats = {}
    for m in BASELINES:
        d = (eye - piv[m]).dropna()
        stats[m] = {
            "n_sites": int(d.shape[0]),
            "n_eyeqc_better": int((d > 0).sum()),
            "n_eyeqc_worse": int((d < 0).sum()),
            "n_tied": int((d == 0).sum()),
            "median_delta_auc": float(d.median()),
        }
    return pd.DataFrame(stats).T

def delta_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summary ΔAUC stats (EyeQC - baseline) per baseline metric.
    """
    piv = df.pivot(index="dataset", columns="metric", values="auc")
    eye = piv["EyeQC_composite"]
    stats = {}
    for m in BASELINES:
        d = (eye - piv[m]).dropna()
        stats[m] = {
            "mean_delta": float(d.mean()),
            "median_delta": float(d.median()),
            "min_delta": float(d.min()),
            "max_delta": float(d.max()),
        }
    return pd.DataFrame(stats).T

dom_reject  = dominance_counts(reject)
dom_middle  = dominance_counts(middle)
delta_reject = delta_summary(reject)
delta_middle = delta_summary(middle)

dom_reject.to_csv(os.path.join(OUT_CSV, "H1_dominance_reject.csv"), index=True)
dom_middle.to_csv(os.path.join(OUT_CSV, "H1_dominance_middle.csv"), index=True)
delta_reject.to_csv(os.path.join(OUT_CSV, "H1_deltaAUC_reject_summary.csv"), index=True)
delta_middle.to_csv(os.path.join(OUT_CSV, "H1_deltaAUC_middle_summary.csv"), index=True)

print("Dominance – reject vs rest:\n", dom_reject)
print("Dominance – middle slice:\n", dom_middle)
print("ΔAUC summary – reject vs rest:\n", delta_reject)
print("ΔAUC summary – middle slice:\n", delta_middle)

# %% ΔAUC lollipop/strip plots per design (EyeQC − baseline)
def make_delta_auc_plot(df, design_name, outfile):
    pivot = (df.pivot(index="dataset", columns="metric", values="auc")
               .reindex(columns=["EyeQC_composite", "tenengrad", "entropy", "fundus_fill_ratio"]))
    deltas = pd.DataFrame({
        "EyeQC vs Tenengrad": pivot["EyeQC_composite"] - pivot["tenengrad"],
        "EyeQC vs Entropy": pivot["EyeQC_composite"] - pivot["entropy"],
        "EyeQC vs Fill": pivot["EyeQC_composite"] - pivot["fundus_fill_ratio"],
    }).sort_index()

    fig, ax = plt.subplots(figsize=(7.0, 0.4 * len(deltas) + 1.6))
    y = np.arange(len(deltas))

    for j, col in enumerate(deltas.columns):
        ax.scatter(deltas[col], y + 0.2 * (j - 1), s=35,
                   label=col,
                   alpha=0.9)

    ax.axvline(0.0, linestyle="--", linewidth=1.0, color="0.4")
    ax.set_yticks(y)
    ax.set_yticklabels(deltas.index)
    ax.set_xlabel(r"$\Delta$ AUC (EyeQC – baseline)")
    ax.set_title(f"H1: EyeQC AUC advantage – {design_name}")
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5),
              frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_FIG, outfile), dpi=300, bbox_inches="tight")
    plt.close(fig)

make_delta_auc_plot(reject, "reject vs non-reject", "H1_deltaAUC_reject.png")
make_delta_auc_plot(middle, "middle slice", "H1_deltaAUC_middle.png")

# %% Compact 2×2 forest layout (reject vs rest)
metrics_order = ["EyeQC_composite", "tenengrad", "entropy", "fundus_fill_ratio"]
titles = {
    "EyeQC_composite": "EyeQC composite",
    "tenengrad": "Tenengrad sharpness",
    "entropy": "Entropy",
    "fundus_fill_ratio": "Fundus fill ratio",
}

fig, axes = plt.subplots(2, 2, figsize=(8.0, 6.2), sharex=True)
axes = axes.ravel()

for ax, m in zip(axes, metrics_order):
    sub = reject[reject["metric"] == m].dropna(subset=["auc"]).sort_values("dataset")
    y = np.arange(len(sub))
    ax.errorbar(
        sub["auc"], y,
        xerr=[sub["auc"] - sub["ci_lo"], sub["ci_hi"] - sub["auc"]],
        fmt="o", capsize=2.5
    )
    ax.axvline(0.5, linestyle="--", linewidth=0.8, color="0.4")
    ax.set_yticks(y)
    ax.set_yticklabels(sub["dataset"])
    ax.set_title(titles[m], fontsize=10)
    ax.grid(axis="x", linestyle=":", alpha=0.4)

axes[-1].set_xlabel("ROC AUC (95% CI)")
fig.suptitle("H1 – Reject vs non-reject AUCs across datasets", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(os.path.join(OUT_FIG, "H1_forest_2x2_reject.png"),
            dpi=300, bbox_inches="tight")
plt.close(fig)

# %% AUC heatmaps (reject vs rest + middle slice)
def make_heatmap(df, title, outfile):
    pivot = (df.pivot(index="dataset", columns="metric", values="auc")
               .reindex(columns=["EyeQC_composite", "tenengrad", "entropy", "fundus_fill_ratio"]))
    fig, ax = plt.subplots(figsize=(6.0, max(3.5, 0.3 * pivot.shape[0] + 2.0)))
    im = ax.imshow(pivot.values, aspect="auto", vmin=0.4, vmax=1.0, cmap="viridis")

    ax.set_xticks(np.arange(pivot.shape[1]))
    ax.set_xticklabels(["EyeQC", "Tenengrad", "Entropy", "Fill"], rotation=45, ha="right")
    ax.set_yticks(np.arange(pivot.shape[0]))
    ax.set_yticklabels(pivot.index)

    ax.set_title(title)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("ROC AUC")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_FIG, outfile), dpi=300, bbox_inches="tight")
    plt.close(fig)

make_heatmap(reject, "H1 – Reject vs non-reject AUC heatmap", "H1_heatmap_reject.png")
make_heatmap(middle, "H1 – Middle-slice AUC heatmap", "H1_heatmap_middle.png")

# %% Quantile-based threshold transfer (EyeQC only; avoids ROC-degenerate design)
master_q = master.dropna(subset=["dataset", REF_AXIS, "EyeQC_composite"]).copy()

def make_reject_labels_local(s, q=REJECT_FRAC):
    s = pd.to_numeric(s, errors="coerce")
    thr = s.quantile(q)
    y = (s > thr).astype(int).to_numpy()  # 1 = non-reject
    return y, float(thr)

source_ds_q = master_q["dataset"].value_counts().idxmax()
src_q = master_q[master_q["dataset"] == source_ds_q]

# EyeQC threshold chosen by quantile: reject ≈ bottom REJECT_FRAC on EyeQC in source
eye_src = pd.to_numeric(src_q["EyeQC_composite"], errors="coerce")
eye_thr_q = float(eye_src.quantile(REJECT_FRAC))  # lower EyeQC = worse

rows = []
for ds, d in master_q.groupby("dataset"):
    y, _ = make_reject_labels_local(d[REF_AXIS], q=REJECT_FRAC)
    scores = pd.to_numeric(d["EyeQC_composite"], errors="coerce").to_numpy()

    # predict reject if EyeQC <= threshold (lower = worse)
    y_pred_reject = (scores <= eye_thr_q).astype(int)   # 1 = reject
    y_true_reject = 1 - y                               # 1 = reject

    TP = int(((y_pred_reject == 1) & (y_true_reject == 1)).sum())
    TN = int(((y_pred_reject == 0) & (y_true_reject == 0)).sum())
    FP = int(((y_pred_reject == 1) & (y_true_reject == 0)).sum())
    FN = int(((y_pred_reject == 0) & (y_true_reject == 1)).sum())

    sens = TP / (TP + FN) if (TP + FN) > 0 else np.nan
    spec = TN / (TN + FP) if (TN + FP) > 0 else np.nan

    rows.append({
        "dataset": ds,
        "source": source_ds_q,
        "eyeqc_threshold_quantile": eye_thr_q,
        "reject_sensitivity": sens,
        "reject_specificity": spec,
        "n": len(d),
    })

thr_quant = pd.DataFrame(rows).sort_values("dataset")
thr_quant.to_csv(
    os.path.join(OUT_CSV, "E1_threshold_transfer_eyeqc_quantile.csv"),
    index=False
)

# Dumbbell plot for quantile-based threshold transfer
fig, ax = plt.subplots(figsize=(7, 0.4 * len(thr_quant) + 1.6))
ypos = np.arange(len(thr_quant))
ax.hlines(
    ypos,
    thr_quant["reject_sensitivity"],
    thr_quant["reject_specificity"]
)
ax.plot(thr_quant["reject_sensitivity"], ypos, "o", label="Sensitivity (reject)")
ax.plot(thr_quant["reject_specificity"], ypos, "s", label="Specificity (reject)")

ax.set_yticks(ypos)
ax.set_yticklabels(thr_quant["dataset"])
ax.set_xlabel("Performance with fixed EyeQC quantile-threshold")
ax.set_title(
    f"Threshold transfer (source={source_ds_q}, "
    f"EyeQC reject≈{int(REJECT_FRAC*100)}% quantile)"
)
ax.grid(axis="x", linestyle=":", alpha=0.4)
ax.legend(
    loc="center left",
    bbox_to_anchor=(1.02, 0.5),
    frameon=False,
    fontsize=8
)
fig.tight_layout()
fig.savefig(
    os.path.join(OUT_FIG, "E1_threshold_transfer_eyeqc_quantile.png"),
    dpi=300, bbox_inches="tight"
)
plt.close(fig)

# --------------- Manifest ---------------
manifest = {
    "inputs": {"MASTER_CSV": MASTER_CSV, "FIQS_CSV": FIQS_CSV},
    "designs": {
        "reject_vs_rest": f"Reject=bottom {int(REJECT_FRAC * 100)}% on {REF_AXIS}",
        "middle_slice": f"Only {int(NEAR_LOW * 100)}–{int(NEAR_HIGH * 100)}% band on {REF_AXIS}, labels by in-band median"
    },
    "kendalls_W": {"reject_vs_rest": float(W_reject), "middle_slice": float(W_middle)},
    "threshold_transfer": {
        "source_dataset": source_ds,
        "eyeqc_threshold_ROC": float(eye_thr),
        "eyeqc_threshold_quantile": float(eye_thr_q),
    },
    "figs": sorted(os.listdir(OUT_FIG)),
    "csvs": sorted(os.listdir(OUT_CSV))
}
with open(os.path.join(OUT_CSV, "H1_upgrade_manifest.json"), "w") as f:
    json.dump(manifest, f, indent=2)

print("[DONE] H1 upgrades written.")
print("CSV:", OUT_CSV)
print("FIG:", OUT_FIG)

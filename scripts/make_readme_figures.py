"""Draw the results overview shown in the README (assets/results_at_a_glance.png).

Each panel reads one headline result of a hypothesis from the CSV tables in results/.

Usage:
    python scripts/make_readme_figures.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"

NAVY, TEAL, PURPLE = "#14304d", "#0ea5a4", "#6366f1"
GREEN, AMBER, RED, GREY = "#10b981", "#f59e0b", "#ef4444", "#94a3b8"
INK, MUTED, LINE = "#1e293b", "#64748b", "#e2e8f0"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": LINE,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
    }
)


def panel_title(ax, tag, text):
    ax.set_title(
        f"{tag}   {text}", loc="left", fontsize=10.5, fontweight="bold", color=NAVY, pad=10
    )


def clean(ax, grid="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid, color=LINE, lw=0.8, zorder=0)
    ax.set_axisbelow(True)


def label_bars(ax, bars, fmt="{:.2f}", pad=0.012):
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + pad,
            fmt.format(bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=INK,
        )


def results(path):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.6))
    axes = axes.ravel()

    # H1: mean AUC across the 12 datasets
    reject = pd.read_csv(RESULTS / "h1" / "E1_reject_vs_rest_auc.csv")
    middle = pd.read_csv(RESULTS / "h1" / "E1_middle_slice_auc.csv")
    order = ["tenengrad", "entropy", "fundus_fill_ratio", "EyeQC_composite"]
    names = ["Tenengrad", "Entropy", "Fill ratio", "EyeQC"]
    ax = axes[0]
    x = np.arange(len(order))
    for off, frame, colour, label in [
        (-0.2, reject, NAVY, "Reject vs rest"),
        (0.2, middle, TEAL, "Middle slice"),
    ]:
        values = [frame[frame.metric == m].auc.mean() for m in order]
        label_bars(ax, ax.bar(x + off, values, 0.38, color=colour, label=label, zorder=3))
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Mean ROC AUC")
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    panel_title(ax, "H1", "Quality axis across 12 datasets")
    clean(ax)

    # H3: site-ID prediction
    sep = pd.read_csv(RESULTS / "h3" / "batch_separability_auc.csv").groupby("method").auc.mean()
    order = ["Raw EyeQC+emb", "Raw handcrafted", "EyeQC-LS+emb", "ComBat-LS handcrafted"]
    labels = ["Raw\nEyeQC+emb", "Raw\nhandcrafted", "EyeQC-LS\n+emb", "ComBat-LS\nhandcrafted"]
    ax = axes[1]
    bars = ax.bar(range(4), [sep[m] for m in order], 0.62, color=[GREY, GREY, TEAL, TEAL], zorder=3)
    label_bars(ax, bars, "{:.3f}")
    ax.axhline(0.5, color=RED, lw=1, ls="--", zorder=2, label="Chance (0.5)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_xticks(range(4), labels, fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Site-ID AUC (lower is better)")
    panel_title(ax, "H3", "Harmonization removes site signal")
    clean(ax)

    # H4: curricula
    mae = pd.read_csv(RESULTS / "h4" / "h4_bcva_mae_summary.csv")
    ax = axes[2]
    curricula = [
        ("random", "Random", GREY),
        ("easy_to_hard", "Easy to hard", AMBER),
        ("hard_to_easy", "Hard to easy", PURPLE),
    ]
    for j, (domain, title) in enumerate(
        [("UKB_internal", "UK Biobank\n(internal)"), ("AREDS_external", "AREDS\n(external)")]
    ):
        for k, (key, label, colour) in enumerate(curricula):
            value = mae[(mae.curriculum == key) & (mae.domain == domain)].MAE_logMAR.iloc[0]
            bar = ax.bar(
                j + (k - 1) * 0.27,
                value,
                0.25,
                color=colour,
                zorder=3,
                label=label if j == 0 else None,
            )
            label_bars(ax, bar, "{:.3f}", 0.01)
    ax.set_xticks([0, 1], ["UK Biobank\n(internal)", "AREDS\n(external)"])
    ax.set_ylabel("BCVA MAE (logMAR)")
    ax.set_ylim(0, 0.72)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    panel_title(ax, "H4", "Curricula for BCVA prediction")
    clean(ax)

    # H5: embedding-space BCVA
    cv = pd.read_csv(RESULTS / "h5" / "cv_metrics.csv")
    ax = axes[3]
    models = [
        ("BaselineRidge", "Baseline Ridge", GREY),
        ("EyeQCWeightedRidge", "EyeQC-weighted", TEAL),
        ("EyeQCGatedMoE", "EyeQC-gated", PURPLE),
    ]
    settings = [
        ("clean", "Clean"),
        ("blur_like", "Blur-like"),
        ("occlusion_like", "Occlusion-like"),
    ]
    present = set(cv.model)
    for k, (key, label, colour) in enumerate(models):
        if key not in present:
            key = next((m for m in present if m.lower().startswith(key[:8].lower())), key)
        rows = cv[cv.model == key].set_index("setting")
        values = [rows.loc[s, "MAE_mean"] for s, _ in settings]
        errors = [rows.loc[s, "MAE_std"] for s, _ in settings]
        ax.bar(
            np.arange(3) + (k - 1) * 0.27,
            values,
            0.25,
            yerr=errors,
            color=colour,
            label=label,
            zorder=3,
            error_kw=dict(ecolor=MUTED, lw=1, capsize=2),
        )
    ax.set_xticks(range(3), [n for _, n in settings])
    ax.set_ylim(0, 0.22)
    ax.set_ylabel("BCVA MAE (logMAR), 5-fold CV")
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=1)
    panel_title(ax, "H5", "Comparable error under stress")
    clean(ax)

    # H6: dose-response
    rho = pd.read_csv(RESULTS / "h6" / "dose_response_rhos.csv").drop_duplicates("type")
    rho = rho.assign(old=rho.rho_old.abs(), new=rho.rho_new.abs()).sort_values("new")
    ax = axes[4]
    y = np.arange(len(rho))
    ax.barh(y + 0.19, rho.old, 0.36, color=GREY, label="Original head", zorder=3)
    ax.barh(y - 0.19, rho.new, 0.36, color=AMBER, label="Synthetic-aware head", zorder=3)
    ax.set_yticks(
        y,
        [
            t.replace("_", " ").replace("nonuniform", "non-uniformity").capitalize()
            for t in rho.type
        ],
        fontsize=8,
    )
    ax.set_xlabel("|Spearman rho| with severity")
    ax.set_xlim(0, 0.27)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    panel_title(ax, "H6", "Dose-response by degradation")
    clean(ax, "x")

    # H7: retrieval
    retrieval = pd.read_csv(RESULTS / "h7" / "prompt_retrieval_eyeqc_summary.csv")
    ax = axes[5]
    for key, label, colour in [
        ("baseline", "EyeCLIP baseline", GREY),
        ("eyeqc_gated", "EyeQC-gated", PURPLE),
        ("eyeqc_weighted", "EyeQC-weighted", GREEN),
    ]:
        frame = retrieval[retrieval.method == key].groupby("k").mean_eyeqc_topk.mean()
        ax.plot(frame.index, frame.values, "-o", color=colour, lw=2, ms=6, label=label, zorder=3)
    ax.set_xticks([5, 10, 20])
    ax.set_xlabel("Top-k retrieved images")
    ax.set_ylabel("Mean EyeQC of retrieved set")
    ax.set_ylim(0, 0.62)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    panel_title(ax, "H7", "Quality of retrieved evidence")
    clean(ax)

    fig.tight_layout(h_pad=3, w_pad=2.5)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True)
    results(ASSETS / "results_at_a_glance.png")
    print("wrote", ASSETS / "results_at_a_glance.png")

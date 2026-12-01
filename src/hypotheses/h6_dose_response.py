#!/usr/bin/env python3
"""
H6 - Synthetic-degradation-aware EyeQC axis (thesis Table 4.13, Section 4.6).

Trains two embedding-space quality heads:
  - "old" head: MLP regressed directly onto the existing EyeQC_composite.
  - "new" (synthetic-aware) head: trained on clean/degraded embedding pairs
    with a pairwise-ranking + severity-regression loss, along six synthetic
    degradation directions (blur, illumination non-uniformity, vignetting,
    noise, crop, color cast) identified via PCA correlation with handcrafted
    metrics. Illumination non-uniformity is held out of training and used
    only to test cross-type generalisation (dose_response_holdout.csv).

Subsamples to --max-samples (default 4000) images for tractable CPU runtime,
matching the thesis's "lightweight rerun with subsampling" note (Section 4.6).
"""

import argparse
import sys
if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    # Windows consoles often default to a legacy codepage (e.g. cp1252) that
    # cannot encode the Greek/math symbols (eta, Delta, rho) used in this
    # script's print() calls, crashing mid-run. Force UTF-8 stdout/stderr.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
import os, math, json, warnings
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from scipy.stats import spearmanr
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--emb-csv", required=True, help="EyeCLIP embeddings CSV (image_path, emb_0..emb_D)")
ap.add_argument("--eyeqc-csv", required=True, help="eyeqc_master_modules.csv")
ap.add_argument("--metrics-csv", default=None, help="Optional fundus_metrics_all.csv for degradation-direction selection")
ap.add_argument("--outdir", required=True)
ap.add_argument("--max-samples", type=int, default=4000)
_args = ap.parse_args()

# REPRODUCIBILITY FIX: the original script seeded its own numpy RNGs (lines
# below) but never seeded torch, so new_head/old_head's weight init and
# training-time randomness were NOT reproducible run-to-run (verified: two
# from-scratch reruns against identical real data produced the same
# qualitative dose-response improvement but different exact rho values,
# e.g. blur |rho_new| 0.094 vs 0.116). Seeding torch here fixes that for any
# future rerun; it does not change the qualitative conclusion, which was
# already confirmed stable across differently-seeded runs.
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

OUTDIR = Path(_args.outdir)
(OUTDIR / "figures").mkdir(parents=True, exist_ok=True)
(OUTDIR / "results").mkdir(parents=True, exist_ok=True)
(OUTDIR / "models").mkdir(parents=True, exist_ok=True)

EMB_CSV = Path(_args.emb_csv)
EYEQC_CSV = Path(_args.eyeqc_csv)
METRICS_CSV = Path(_args.metrics_csv) if _args.metrics_csv else Path("__none__")

def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.read_csv(path, encoding_errors="ignore")

emb_df = load_csv(EMB_CSV)
eyeqc_df = load_csv(EYEQC_CSV)
metrics_df = load_csv(METRICS_CSV)

assert not emb_df.empty, "eyeclip_embeddings.csv not found or empty."
assert not eyeqc_df.empty, "eyeqc_master_modules.csv not found or empty."

def normalize_path_col(df: pd.DataFrame) -> pd.DataFrame:
    if "image_path" in df.columns:
        df["image_path_norm"] = df["image_path"].astype(str).str.replace("\\\\", "/", regex=False)
    elif "path" in df.columns:
        df["image_path_norm"] = df["path"].astype(str).str.replace("\\\\", "/", regex=False)
    else:
        for c in df.columns:
            if "path" in c.lower():
                df["image_path_norm"] = df[c].astype(str).str.replace("\\\\", "/", regex=False)
                break
    return df

emb_df = normalize_path_col(emb_df)
eyeqc_df = normalize_path_col(eyeqc_df)
metrics_df = normalize_path_col(metrics_df) if not metrics_df.empty else metrics_df

cols_to_keep = [c for c in eyeqc_df.columns if c.startswith("EyeQC")]
merged = pd.merge(emb_df, eyeqc_df[["image_path_norm"] + cols_to_keep], on="image_path_norm", how="inner")
assert not merged.empty, "No overlap between embeddings and EyeQC tables on image_path."

emb_cols = [c for c in merged.columns if c.startswith("emb_")]
assert len(emb_cols) > 0, "Expected embedding columns named like emb_0, emb_1, ..."

if "EyeQC_composite" not in merged.columns:
    raise ValueError("Expected 'EyeQC_composite' in eyeqc_master_modules.csv")

if not metrics_df.empty:
    # only light subset of metrics if present
    sel = ["image_path_norm"]
    for cand in ["Tenengrad","illumination_nonuniformity","dark_border_ratio","entropy","fundus_fill_ratio","r_mean"]:
        if cand in metrics_df.columns:
            sel.append(cand)
    merged = pd.merge(merged, metrics_df[sel], on="image_path_norm", how="left")

base_df = merged.dropna(subset=["EyeQC_composite"]).reset_index(drop=True)

# Subsample to speed up
max_samples = _args.max_samples
if len(base_df) > max_samples:
    base_df = base_df.sample(max_samples, random_state=42).reset_index(drop=True)

X = base_df[emb_cols].astype(np.float32).values
y_eyeqc = base_df["EyeQC_composite"].astype(np.float32).values

X_mean, X_std = X.mean(axis=0, keepdims=True), X.std(axis=0, keepdims=True) + 1e-6
Xn = (X - X_mean) / X_std
dim = Xn.shape[1]
n = Xn.shape[0]

# PCA
U, S, VT = np.linalg.svd(Xn, full_matrices=False)
PCs = VT
pc_scores = (Xn @ PCs.T)

from scipy.stats import spearmanr
def pick_pc_for_metric(metric_values: np.ndarray) -> int:
    metric_values = (metric_values - np.nanmean(metric_values)) / (np.nanstd(metric_values) + 1e-6)
    best_pc, best_rho = 0, 0.0
    topK = min(12, dim)
    for i in range(topK):
        rho = abs(spearmanr(pc_scores[:, i], metric_values, nan_policy="omit").correlation or 0.0)
        if rho > best_rho:
            best_rho, best_pc = rho, i
    return best_pc

type_to_metric = {
    "blur": "Tenengrad",
    "illumination_nonuniform": "illumination_nonuniformity",
    "vignette": "dark_border_ratio",
    "noise": "entropy",
    "crop": "fundus_fill_ratio",
    "color_cast": "r_mean",
}

used_pcs = set()
type_to_pc = {}
for t, m in type_to_metric.items():
    if m in base_df.columns and base_df[m].notna().sum() > max(10, n // 20):
        pc_idx = pick_pc_for_metric(base_df[m].values.astype(np.float32))
    else:
        pc_idx = min(set(range(12)) - used_pcs) if len(used_pcs) < 12 else 0
    used_pcs.add(pc_idx)
    type_to_pc[t] = pc_idx

type_to_dir = {}
for t, pc_idx in type_to_pc.items():
    d = PCs[pc_idx].copy()
    rho = spearmanr(pc_scores[:, pc_idx], y_eyeqc).correlation or 0.0
    if rho > 0:
        d = -d
    d = d / (np.linalg.norm(d) + 1e-8)
    type_to_dir[t] = d.astype(np.float32)

def synth_degrade(X_clean: np.ndarray, d: np.ndarray, severity: int, alpha: float = 0.75, jitter: float = 0.02):
    if severity <= 0:
        return X_clean.copy()
    delta = (severity * alpha) * d.reshape(1, -1)
    eps = np.random.randn(*X_clean.shape).astype(np.float32) * jitter
    return X_clean + delta + eps

class PairwiseSeverityDataset(Dataset):
    def __init__(self, Xn, types, holdout_type=None, max_sev=5, alpha=0.75, subsample=2000):
        rng = np.random.default_rng(0)
        if Xn.shape[0] > subsample:
            idx = rng.choice(Xn.shape[0], size=subsample, replace=False)
            self.Xn = Xn[idx].astype(np.float32)
        else:
            self.Xn = Xn.astype(np.float32)
        self.types = [t for t in types if t != holdout_type]
        self.max_sev = max_sev
        self.alpha = alpha
        self.type_list = list(self.types)

        # Prebuild index tuples to keep __getitem__ cheap
        self.triplets = []
        for t in self.type_list:
            for s in range(1, max_sev + 1):
                for i in range(len(self.Xn)):
                    self.triplets.append((i, t, s))

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, k):
        i, t, s = self.triplets[k]
        x_clean = self.Xn[i]
        d = type_to_dir[t]
        x_deg = synth_degrade(x_clean[None, :], d, s, alpha=self.alpha)[0]
        return (
            torch.from_numpy(x_clean),
            torch.from_numpy(x_deg),
            torch.tensor([s], dtype=torch.float32),
        )

class SupervisedEyeQCDataset(Dataset):
    def __init__(self, Xn, y):
        self.Xn = Xn.astype(np.float32)
        self.y = y.astype(np.float32)

    def __len__(self):
        return len(self.Xn)

    def __getitem__(self, idx):
        return torch.from_numpy(self.Xn[idx]), torch.tensor([self.y[idx]], dtype=torch.float32)

# Split
rng = np.random.default_rng(42)
perm = rng.permutation(len(Xn))
split = int(0.85 * len(Xn))
tr_idx, va_idx = perm[:split], perm[split:]
Xtr, Xva = Xn[tr_idx], Xn[va_idx]
ytr, yva = y_eyeqc[tr_idx], y_eyeqc[va_idx]

deg_types = list(type_to_dir.keys())
holdout = "illumination_nonuniform"

ds_pair = PairwiseSeverityDataset(Xtr, deg_types, holdout_type=holdout, max_sev=4, alpha=0.6, subsample=1000)
dl_pair = DataLoader(ds_pair, batch_size=256, shuffle=True, num_workers=0)

ds_old_tr = SupervisedEyeQCDataset(Xtr, ytr)
ds_old_va = SupervisedEyeQCDataset(Xva, yva)
dl_old_tr = DataLoader(ds_old_tr, batch_size=256, shuffle=True, num_workers=0)
dl_old_va = DataLoader(ds_old_va, batch_size=512, shuffle=False, num_workers=0)

class MLP(nn.Module):
    def __init__(self, d_in, d_hidden=192, d_hidden2=96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden), nn.GELU(),
            nn.LayerNorm(d_hidden),
            nn.Linear(d_hidden, d_hidden2), nn.GELU(),
            nn.LayerNorm(d_hidden2),
        )
        self.quality = nn.Linear(d_hidden2, 1)
        self.severity = nn.Linear(d_hidden2, 1)

    def forward(self, x):
        h = self.net(x)
        return self.quality(h), self.severity(h)

class OldHead(nn.Module):
    def __init__(self, d_in, d_hidden=192, d_hidden2=96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden), nn.GELU(),
            nn.LayerNorm(d_hidden),
            nn.Linear(d_hidden, d_hidden2), nn.GELU(),
            nn.LayerNorm(d_hidden2),
            nn.Linear(d_hidden2, 1),
        )
    def forward(self, x):
        return self.net(x)

device = "cpu"
new_head = MLP(dim).to(device)
old_head = OldHead(dim).to(device)

def train_new_head(model, dl, epochs=2, lr=2e-3, margin=0.25, w_sev=0.35):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for ep in range(epochs):
        for x_clean, x_deg, s in dl:
            x_clean, x_deg, s = x_clean.to(device), x_deg.to(device), s.to(device)
            opt.zero_grad()
            q_c, _ = model(x_clean)
            q_d, s_d = model(x_deg)
            rank_loss = torch.relu(margin - (q_c - q_d)).mean()
            s_norm = (s - s.min()) / (s.max() - s.min() + 1e-6)
            sev_loss = nn.functional.mse_loss(s_d, s_norm)
            loss = rank_loss + w_sev * sev_loss
            loss.backward()
            opt.step()

def train_old_head(model, dl_tr, dl_va, epochs=3, lr=1e-3):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best_va = float("inf")
    best = None
    for ep in range(epochs):
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss = nn.functional.mse_loss(pred, yb)
            loss.backward()
            opt.step()
        # val
        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for xb, yb in dl_va:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                va_loss += nn.functional.mse_loss(pred, yb).item() * xb.size(0)
        va_loss /= len(dl_va.dataset)
        if va_loss < best_va:
            best_va = va_loss
            best = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        model.train()
    if best is not None:
        model.load_state_dict(best)

train_new_head(new_head, dl_pair, epochs=2, lr=2e-3, margin=0.25, w_sev=0.35)
train_old_head(old_head, dl_old_tr, dl_old_va, epochs=3, lr=1e-3)

torch.save(old_head.state_dict(), OUTDIR / "models" / "old_head.pt")
torch.save(new_head.state_dict(), OUTDIR / "models" / "new_head.pt")

def score_quality_axes(X_eval, types, max_sev=5, alpha=0.6):
    new_head.eval()
    old_head.eval()
    rows = []
    for t in types:
        d = type_to_dir[t]
        sev_levels = list(range(0, max_sev + 1))
        means_old, means_new = [], []
        all_old, all_new, all_sev = [], [], []
        with torch.no_grad():
            for s in sev_levels:
                Xs = synth_degrade(X_eval, d, s, alpha=alpha)
                Xs_t = torch.from_numpy(Xs).to(device)
                new_q, _ = new_head(Xs_t)
                old_q = old_head(Xs_t)
                means_old.append(float(old_q.mean().cpu()))
                means_new.append(float(new_q.mean().cpu()))
                all_old.extend(list(old_q.squeeze(1).cpu().numpy()))
                all_new.extend(list(new_q.squeeze(1).cpu().numpy()))
                all_sev.extend([s] * len(Xs))
        rho_old = spearmanr(all_sev, all_old).correlation
        rho_new = spearmanr(all_sev, all_new).correlation
        for s, mo, mn in zip(sev_levels, means_old, means_new):
            rows.append({"type": t, "severity": s, "mean_old": mo, "mean_new": mn, "rho_old": rho_old, "rho_new": rho_new})
    return pd.DataFrame(rows)

eval_df = score_quality_axes(Xva, deg_types, max_sev=5, alpha=0.6)
eval_df.to_csv(OUTDIR / "results" / "dose_response_rhos.csv", index=False)

cross_df = score_quality_axes(Xva, [holdout], max_sev=5, alpha=0.6)
cross_df["is_holdout"] = True
cross_df.to_csv(OUTDIR / "results" / "dose_response_holdout.csv", index=False)

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
})

def plot_dose_response_per_type(df: pd.DataFrame, title: str, outfile: Path):
    types = df["type"].unique().tolist()
    ncol = 2
    nrow = math.ceil(len(types) / ncol)
    fig_w, fig_h = 10, max(4.5, 2.0 * nrow)
    fig = plt.figure(figsize=(fig_w, fig_h))
    for i, t in enumerate(types, 1):
        sub = df[df["type"] == t].sort_values("severity")
        ax = fig.add_subplot(nrow, ncol, i)
        ax.plot(sub["severity"].values, sub["mean_old"].values, marker="o", label="Old axis")
        ax.plot(sub["severity"].values, sub["mean_new"].values, marker="s", label="New (synthetic-aware)")
        ax.set_title(f"{t}  (ρ_old={sub['rho_old'].iloc[0]:.2f}, ρ_new={sub['rho_new'].iloc[0]:.2f})")
        ax.set_xlabel("Severity")
        ax.set_ylabel("Mean quality")
        ax.grid(True, alpha=0.3)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle(title, y=0.98)
    fig.tight_layout(rect=[0, 0, 0.85, 0.96])
    fig.savefig(outfile, dpi=300, bbox_inches="tight")
    plt.close(fig)

plot_dose_response_per_type(eval_df, "Dose–response per degradation type (Validation split)",
                            OUTDIR / "figures" / "dose_response_per_type.png")
plot_dose_response_per_type(cross_df, f"Cross-type generalization (held-out: {holdout})",
                            OUTDIR / "figures" / "dose_response_holdout.png")

agg = eval_df.groupby("type").agg(rho_old=("rho_old","first"), rho_new=("rho_new","first")).reset_index()
agg["delta_abs_rho"] = agg["rho_new"].abs() - agg["rho_old"].abs()

fig = plt.figure(figsize=(8, 3.0))
ax = fig.add_subplot(111)
ax.bar(agg["type"].values, agg["delta_abs_rho"].values)
ax.set_ylabel("Δ|ρ| (New − Old)")
ax.set_title("Monotonicity gain from synthetic-aware training")
ax.grid(axis="y", alpha=0.3)
plt.xticks(rotation=30, ha="right")
fig.tight_layout()
fig.savefig(OUTDIR / "figures" / "delta_abs_rho.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print("Done. Outputs under:", OUTDIR)
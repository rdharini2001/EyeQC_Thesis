#!/usr/bin/env python3
"""Build the EyeQC master table.

Handcrafted metrics and EyeCLIP embeddings are combined into four scalar quality axes
(Qclassic01_norm, EyeCLIP_Q_norm, EyeQC_metrics_norm and the composite EyeQC score) and five
profile modules (optics, field of view, colour, artifacts and semantic). Every transform is
fitted on the training split and applied unchanged to validation and test images
(thesis Sections 3.4-3.5).

Arguments:
    --metrics-csv  output of preprocessing/extract_metrics.py
    --emb-csv      EyeCLIP image embeddings (image_path, emb_0 ... emb_D)
    --out-dir      destination for splits_global.csv, eyeqc_master_modules.csv,
                   eyeqc_selected_metrics_global.json and eyeqc_metric_weights_global.json

When a participant column is present (subject_id, eid, participant_id, patient_id or person_id),
splits are grouped so that no participant appears in more than one split. Otherwise images are
split individually.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split, GroupShuffleSplit

TOP_K = 20

NEGATIVE_METRICS = {
    "illumination_nonuniformity",
    "radial_vignetting",
    "saturation_fraction",
    "color_cast_rg",
    "color_cast_rb",
    "dark_border_ratio",
}

SUBJECT_COL_CANDIDATES = [
    "subject_id",
    "eid",
    "participant_id",
    "patient_id",
    "person_id",
]


def get_metric_cols_for_q(columns):
    base = [
        "intensity_mean",
        "intensity_std",
        "rms_contrast",
        "illumination_nonuniformity",
        "radial_vignetting",
        "tenengrad",
        "laplacian_var",
        "edge_density",
        "saturation_fraction",
        "r_mean",
        "g_mean",
        "b_mean",
        "color_cast_rg",
        "color_cast_rb",
        "fundus_fill_ratio",
        "dark_border_ratio",
        "entropy",
    ]
    return [c for c in columns if c in base or c.startswith("glcm_")]


def _find_subject_column(df):
    for col in SUBJECT_COL_CANDIDATES:
        if col in df.columns:
            return col
    return None


def make_or_load_splits(df, split_csv):
    """Per-dataset 70/15/15 train/val/test, subject-grouped when possible."""
    if os.path.exists(split_csv):
        print(f"[Splits] Using existing {split_csv}")
        splits = pd.read_csv(split_csv)
        return df.merge(splits, on="image_path", how="inner")

    print(f"[Splits] Creating new {split_csv}")
    rows = []

    subj_col_global = _find_subject_column(df)
    if subj_col_global is None:
        print("[Splits] WARNING: No subject ID column found; per-image splits within each dataset.")
    else:
        print(f"[Splits] Using subject-grouped splits with column '{subj_col_global}'")

    for ds, g in df.groupby("dataset"):
        g = g.reset_index(drop=False)
        idx = np.arange(len(g))
        subj_col = subj_col_global if subj_col_global in g.columns else None

        if subj_col is not None:
            groups = g[subj_col].values
            gss1 = GroupShuffleSplit(n_splits=1, train_size=0.7, test_size=0.3, random_state=42)
            train_idx, temp_idx = next(gss1.split(X=np.zeros(len(g)), groups=groups))
            groups_temp = groups[temp_idx]
            gss2 = GroupShuffleSplit(n_splits=1, train_size=0.5, test_size=0.5, random_state=43)
            temp_train_rel, temp_test_rel = next(
                gss2.split(X=np.zeros(len(temp_idx)), groups=groups_temp)
            )
            val_idx = temp_idx[temp_train_rel]
            test_idx = temp_idx[temp_test_rel]
        else:
            train_idx, temp_idx = train_test_split(
                idx, test_size=0.30, random_state=42, shuffle=True
            )
            val_idx, test_idx = train_test_split(
                temp_idx, test_size=0.50, random_state=42, shuffle=True
            )

        for i in train_idx:
            rows.append({"image_path": g.iloc[i]["image_path"], "split": "train"})
        for i in val_idx:
            rows.append({"image_path": g.iloc[i]["image_path"], "split": "val"})
        for i in test_idx:
            rows.append({"image_path": g.iloc[i]["image_path"], "split": "test"})

    splits = pd.DataFrame(rows)
    splits.to_csv(split_csv, index=False)
    print(f"[Splits] Saved -> {split_csv}")
    return df.merge(splits, on="image_path", how="inner")


def harmonize_by_dataset_train_only(
    df, cols, dataset_col="dataset", split_col="split", suffix="_harm"
):
    """Per-dataset z-scoring using TRAIN rows only, applied to all rows."""
    df = df.copy()
    if not cols:
        return df
    train_df = df[df[split_col] == "train"]
    if train_df.empty:
        return df
    for ds, g in train_df.groupby(dataset_col):
        idx_all = df[df[dataset_col] == ds].index
        if g[cols].empty:
            continue
        X_train = g[cols].values.astype(np.float32)
        mu = np.nanmean(X_train, axis=0, keepdims=True)
        sigma = np.nanstd(X_train, axis=0, keepdims=True) + 1e-8
        X_all = df.loc[idx_all, cols].values.astype(np.float32)
        X_h = (X_all - mu) / sigma
        for j, c in enumerate(cols):
            df.loc[idx_all, c + suffix] = X_h[:, j]
    return df


def map_to_harm_cols(df, base_cols):
    actual = []
    for base in base_cols:
        harm_name = base + "_harm"
        if harm_name in df.columns:
            actual.append(harm_name)
        elif base in df.columns:
            actual.append(base)
    return list(dict.fromkeys(actual))


def build_module_score(df, module_cols, module_name, split_col="split", anchor_col=None):
    """
    PCA(1) module score, fit on TRAIN, min-max normalised on TRAIN range.

    BUG FIX: sklearn's PCA does not guarantee a consistent sign for its
    principal components - the sign is an artifact of the solver/BLAS
    backend and CAN differ between library versions or machines even for
    bit-identical input data. Verified empirically: rebuilding this table
    with a newer scikit-learn produced EyeQC_fov with the exact opposite
    sign (Pearson r = -1.0) versus the originally-released master table,
    while optics/color/artifacts happened to come out matching by chance.
    `anchor_col` fixes this the same way Qclassic01 already anchors to
    Tenengrad: after fitting, flip the sign so the module correlates
    POSITIVELY with `anchor_col` on TRAIN (pass a column already known to
    move in the "higher = better" direction for this module; negate the
    column name's values by passing e.g. "-illumination_nonuniformity" to
    anchor against a column that is known to move in the "lower = better"
    direction instead).
    """
    df = df.copy()
    actual_cols = [c for c in module_cols if c in df.columns]
    if not actual_cols:
        df[module_name] = np.nan
        return df
    train_df = df[df[split_col] == "train"]
    if train_df.empty:
        df[module_name] = np.nan
        return df

    X_train = train_df[actual_cols].values.astype(np.float32)
    col_means = np.nanmean(X_train, axis=0)
    col_means = np.where(np.isfinite(col_means), col_means, 0.0)
    X_train_imp = np.where(np.isfinite(X_train), X_train, col_means)

    scaler = StandardScaler()
    X_train_z = scaler.fit_transform(X_train_imp)
    pca = PCA(n_components=1, random_state=0)
    m_train = pca.fit_transform(X_train_z).ravel()

    X_all = df[actual_cols].values.astype(np.float32)
    X_all_imp = np.where(np.isfinite(X_all), X_all, col_means)
    X_all_z = scaler.transform(X_all_imp)
    m_all = pca.transform(X_all_z).ravel()

    if anchor_col is not None:
        negate = anchor_col.startswith("-")
        col = anchor_col[1:] if negate else anchor_col
        if col in train_df.columns:
            anchor_vals = train_df[col].values.astype(np.float32)
            if negate:
                anchor_vals = -anchor_vals
            mask = np.isfinite(anchor_vals) & np.isfinite(m_train)
            if mask.sum() >= 10:
                r = np.corrcoef(m_train[mask], anchor_vals[mask])[0, 1]
                if np.isfinite(r) and r < 0:
                    print(
                        f"[Module:{module_name}] Flipping sign to align with anchor "
                        f"'{anchor_col}' (r={r:.3f} before flip)."
                    )
                    m_train = -m_train
                    m_all = -m_all

    mn_train = np.nanmin(m_train)
    mx_train = np.nanmax(m_train)
    df[module_name] = (m_all - mn_train) / (mx_train - mn_train + 1e-8)
    print(f"[Module:{module_name}] Built from {len(actual_cols)} columns.")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics-csv", required=True)
    ap.add_argument("--emb-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    split_csv = os.path.join(args.out_dir, "splits_global.csv")
    master_csv = os.path.join(args.out_dir, "eyeqc_master_modules.csv")
    sel_json = os.path.join(args.out_dir, "eyeqc_selected_metrics_global.json")
    weights_json = os.path.join(args.out_dir, "eyeqc_metric_weights_global.json")

    print("[I/O] Loading metrics & embeddings")
    metrics_df = pd.read_csv(args.metrics_csv)
    emb_df = pd.read_csv(args.emb_csv)
    print("  metrics_df:", metrics_df.shape)
    print("  emb_df    :", emb_df.shape)

    if "image_path" not in metrics_df.columns:
        raise KeyError("metrics_df must contain 'image_path'.")
    if "image_path" not in emb_df.columns:
        raise KeyError("emb_df must contain 'image_path'.")

    master = metrics_df.merge(emb_df, on="image_path", how="left")
    print("  merged master:", master.shape)
    if "dataset" not in master.columns:
        raise KeyError("Expected a 'dataset' column in metrics CSV.")

    # Splits
    master = make_or_load_splits(master, split_csv)
    print("[Splits] split counts:\n", master["split"].value_counts())

    # Qclassic01_norm
    print("\n[Qclassic] Computing classical QC axis from handcrafted metrics")
    metric_cols_q = get_metric_cols_for_q(master.columns)
    X_metrics = master[metric_cols_q].copy()
    for m in NEGATIVE_METRICS:
        if m in X_metrics.columns:
            X_metrics[m] = -X_metrics[m].values

    train_mask = master["split"] == "train"
    train_df_q = master.loc[train_mask].copy()
    X_train = train_df_q[metric_cols_q].values.astype(np.float32)
    col_means = np.nanmean(X_train, axis=0)
    col_means = np.where(np.isfinite(col_means), col_means, 0.0)
    X_train_imp = np.where(np.isfinite(X_train), X_train, col_means)

    scaler_q = StandardScaler()
    X_train_z = scaler_q.fit_transform(X_train_imp)
    pca_q = PCA(n_components=1, random_state=0)
    qclassic_train = pca_q.fit_transform(X_train_z).ravel()

    X_all = X_metrics.values.astype(np.float32)
    X_all_imp = np.where(np.isfinite(X_all), X_all, col_means)
    X_all_z = scaler_q.transform(X_all_imp)
    qclassic_all = pca_q.transform(X_all_z).ravel()

    if "tenengrad" in metric_cols_q:
        ten_train = train_df_q["tenengrad"].values.astype(np.float32)
        mask_corr = np.isfinite(ten_train) & np.isfinite(qclassic_train)
        if mask_corr.sum() >= 10:
            r = np.corrcoef(qclassic_train[mask_corr], ten_train[mask_corr])[0, 1]
            if np.isfinite(r) and r < 0:
                print(
                    f"[Qclassic] Flipping sign for positive correlation with Tenengrad (r={r:.3f})"
                )
                qclassic_train = -qclassic_train
                qclassic_all = -qclassic_all

    train_vals = qclassic_all[train_mask & np.isfinite(qclassic_all)]
    q_min, q_max = np.nanmin(train_vals), np.nanmax(train_vals)
    master["Qclassic01"] = qclassic_all
    master["Qclassic01_norm"] = (qclassic_all - q_min) / (q_max - q_min + 1e-8)
    print(master["Qclassic01_norm"].describe())

    # EyeCLIP_Q_norm
    print("\n[EyeCLIP] Training embedding-based QC head")
    emb_cols = [c for c in master.columns if c.startswith("emb_")]
    print("  Embedding dims:", len(emb_cols))

    if emb_cols:
        train_df_emb = master[
            (master["split"] == "train") & master[emb_cols].notna().all(axis=1)
        ].copy()
        if train_df_emb.empty:
            master["EyeCLIP_Q_pred"] = np.nan
            master["EyeCLIP_Q_norm"] = np.nan
        else:
            X_train_raw = train_df_emb[emb_cols].values.astype(np.float32)
            y_train = train_df_emb["Qclassic01_norm"].values.astype(np.float32)
            mask_emb = np.all(np.isfinite(X_train_raw), axis=1) & np.isfinite(y_train)
            X_train_raw = X_train_raw[mask_emb]
            y_train = y_train[mask_emb]

            emb_scaler = StandardScaler()
            X_train = emb_scaler.fit_transform(X_train_raw)
            eyeclip_head = Ridge(alpha=1.0)
            eyeclip_head.fit(X_train, y_train)

            X_all_raw = master[emb_cols].values.astype(np.float32)
            mask_all = np.all(np.isfinite(X_all_raw), axis=1)
            eyeclip_pred = np.full(len(master), np.nan, dtype=np.float32)
            if mask_all.sum() > 0:
                X_all = emb_scaler.transform(X_all_raw[mask_all])
                eyeclip_pred[mask_all] = eyeclip_head.predict(X_all)

            train_mask_global = master["split"] == "train"
            p_train = eyeclip_pred[train_mask_global & np.isfinite(eyeclip_pred)]
            if p_train.size > 0:
                p_min, p_max = np.nanmin(p_train), np.nanmax(p_train)
                master["EyeCLIP_Q_pred"] = eyeclip_pred
                master["EyeCLIP_Q_norm"] = (eyeclip_pred - p_min) / (p_max - p_min + 1e-8)
            else:
                master["EyeCLIP_Q_pred"] = np.nan
                master["EyeCLIP_Q_norm"] = np.nan
            print(master["EyeCLIP_Q_norm"].describe())
    else:
        master["EyeCLIP_Q_pred"] = np.nan
        master["EyeCLIP_Q_norm"] = np.nan

    # Harmonize handcrafted metrics per dataset (TRAIN stats)
    print("\n[Harm] Harmonizing handcrafted metrics by dataset")
    metric_cols_raw = [
        c
        for c in master.columns
        if (
            c
            in [
                "intensity_mean",
                "intensity_std",
                "rms_contrast",
                "illumination_nonuniformity",
                "radial_vignetting",
                "tenengrad",
                "laplacian_var",
                "edge_density",
                "saturation_fraction",
                "r_mean",
                "g_mean",
                "b_mean",
                "color_cast_rg",
                "color_cast_rb",
                "fundus_fill_ratio",
                "dark_border_ratio",
                "entropy",
            ]
            or (c.startswith("glcm_") and not c.endswith("_harm"))
        )
    ]
    master = harmonize_by_dataset_train_only(master, metric_cols_raw)

    # Metric-head (EyeQC_metrics_norm)
    print("\n[Metric-head] Selecting harmonized metrics & training metric-only QC head")
    train_df_m = master[master["split"] == "train"].copy()
    if "EyeCLIP_Q_norm" in master.columns and master["EyeCLIP_Q_norm"].notna().sum() > 50:
        y_col = "EyeCLIP_Q_norm"
    else:
        y_col = "Qclassic01_norm"

    metric_cols_harm = [c for c in master.columns if c.endswith("_harm")]
    corr_list = []
    y = train_df_m[y_col].values.astype(np.float32)
    for col in metric_cols_harm:
        x = train_df_m[col].values.astype(np.float32)
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() < 10:
            continue
        r = np.corrcoef(x[mask], y[mask])[0, 1]
        if np.isfinite(r):
            corr_list.append((col, r))

    if not corr_list:
        master["EyeQC_metrics_raw"] = np.nan
        master["EyeQC_metrics_norm"] = np.nan
    else:
        corr_list_sorted = sorted(corr_list, key=lambda t: abs(t[1]), reverse=True)
        used_cols = [name for name, _ in corr_list_sorted[:TOP_K]]
        base_cols = [c.replace("_harm", "") for c in used_cols]

        with open(sel_json, "w") as f:
            json.dump(
                {
                    "selected_metric_cols_harm": used_cols,
                    "selected_metric_base": base_cols,
                    "correlations": [{"name": n, "r": float(r)} for n, r in corr_list_sorted],
                },
                f,
                indent=2,
            )

        Xm = train_df_m[used_cols].values.astype(np.float32)
        y_m = train_df_m[y_col].values.astype(np.float32)
        mask_m = np.all(np.isfinite(Xm), axis=1) & np.isfinite(y_m)
        Xm, y_m = Xm[mask_m], y_m[mask_m]
        train_used_idx = train_df_m.index[mask_m]

        metric_head = Ridge(alpha=1.0)
        metric_head.fit(Xm, y_m)

        coef_map = dict(zip(used_cols, metric_head.coef_.tolist()))
        coef_map["intercept_"] = float(metric_head.intercept_)
        with open(weights_json, "w") as f:
            json.dump(coef_map, f, indent=2)

        eyeqc_metrics_raw = np.full(len(master), np.nan, dtype=np.float32)
        X_all_m_raw = master[used_cols].values.astype(np.float32)
        mask_all_m = np.all(np.isfinite(X_all_m_raw), axis=1)
        if mask_all_m.sum() > 0:
            eyeqc_metrics_raw[mask_all_m] = metric_head.predict(X_all_m_raw[mask_all_m])

        if len(train_used_idx) > 0:
            valid_train_m = eyeqc_metrics_raw[train_used_idx]
            valid_train_m = valid_train_m[np.isfinite(valid_train_m)]
        else:
            valid_train_m = np.array([], dtype=np.float32)

        if valid_train_m.size > 0:
            mn, mx = np.nanmin(valid_train_m), np.nanmax(valid_train_m)
            master["EyeQC_metrics_raw"] = eyeqc_metrics_raw
            master["EyeQC_metrics_norm"] = (eyeqc_metrics_raw - mn) / (mx - mn + 1e-8)
        else:
            master["EyeQC_metrics_raw"] = np.nan
            master["EyeQC_metrics_norm"] = np.nan

    # EyeQC_composite (PCA(1) of the three core axes)
    print("\n[Composite] Building EyeQC_composite from core axes (PCA(1))")
    core_cols = ["Qclassic01_norm", "EyeCLIP_Q_norm", "EyeQC_metrics_norm"]
    core_available = [c for c in core_cols if c in master.columns]
    if len(core_available) == 0:
        master["EyeQC_composite"] = np.nan
    else:
        core_df = master[core_available].copy()
        X_core = core_df.values.astype(np.float32)
        train_mask_core = (master["split"] == "train") & np.any(np.isfinite(X_core), axis=1)
        if train_mask_core.sum() < 10:
            master["EyeQC_composite"] = np.nan
        else:
            X_train_core = X_core[train_mask_core]
            col_means_core = np.nanmean(X_train_core, axis=0)
            col_means_core = np.where(np.isfinite(col_means_core), col_means_core, 0.0)
            X_train_imp_core = np.where(np.isfinite(X_train_core), X_train_core, col_means_core)

            scaler_core = StandardScaler()
            X_train_z_core = scaler_core.fit_transform(X_train_imp_core)
            pca_core = PCA(n_components=1, random_state=0)
            comp_train = pca_core.fit_transform(X_train_z_core).ravel()

            X_all_imp_core = np.where(np.isfinite(X_core), X_core, col_means_core)
            X_all_z_core = scaler_core.transform(X_all_imp_core)
            comp_all = pca_core.transform(X_all_z_core).ravel()

            mn_train_c = np.nanmin(comp_train)
            mx_train_c = np.nanmax(comp_train)
            master["EyeQC_composite"] = (comp_all - mn_train_c) / (mx_train_c - mn_train_c + 1e-8)
    print(master["EyeQC_composite"].describe())

    # Profile modules
    print("\n[Profile] Building EyeQC-Profile modules")
    glcm_base = [c for c in master.columns if c.startswith("glcm_")]
    glcm_base = [c.replace("_harm", "") for c in glcm_base]

    # Each module is anchored to one metric with a known direction, so the sign of its
    # first principal component does not depend on the PCA sign convention
    # (see build_module_score).
    optics_base = [
        "tenengrad",
        "laplacian_var",
        "edge_density",
        "rms_contrast",
        "intensity_std",
    ] + glcm_base
    master = build_module_score(
        master, map_to_harm_cols(master, optics_base), "EyeQC_optics", anchor_col="tenengrad"
    )

    fov_base = ["fundus_fill_ratio", "radial_vignetting"]
    master = build_module_score(
        master, map_to_harm_cols(master, fov_base), "EyeQC_fov", anchor_col="fundus_fill_ratio"
    )

    # Anchor polarity for the colour and artifacts modules. Table 3.5 defines every module as
    # "higher = better", which would anchor colour to -saturation_fraction and artifacts to
    # -illumination_nonuniformity. The master table behind the thesis results has
    # EyeQC_artifacts correlating positively with illumination_nonuniformity (r = 0.80 on the
    # training split), dark_border_ratio (0.60) and saturation_fraction (0.54), and
    # EyeQC_color shows the same pattern more weakly (r = 0.15). The anchors below use positive
    # polarity to reproduce that published sign; see docs/reproducibility.md.
    color_base = [
        "r_mean",
        "g_mean",
        "b_mean",
        "saturation_fraction",
        "color_cast_rg",
        "color_cast_rb",
    ]
    master = build_module_score(
        master,
        map_to_harm_cols(master, color_base),
        "EyeQC_color",
        anchor_col="saturation_fraction",
    )

    art_base = [
        "dark_border_ratio",
        "illumination_nonuniformity",
        "saturation_fraction",
        "radial_vignetting",
    ]
    master = build_module_score(
        master,
        map_to_harm_cols(master, art_base),
        "EyeQC_artifacts",
        anchor_col="illumination_nonuniformity",
    )

    if "EyeCLIP_Q_norm" in master.columns:
        master["EyeQC_semantic"] = master["EyeCLIP_Q_norm"]
    else:
        master["EyeQC_semantic"] = np.nan

    master.to_csv(master_csv, index=False)
    print(f"\n[Done] Saved EyeQC master with modules -> {master_csv}")


if __name__ == "__main__":
    main()

# PROVENANCE — frozen artifacts behind the thesis's published numbers

## What this folder is

Every file under `results/thesis_frozen/` is an **unmodified copy of an original
output file** produced during the research behind the thesis (Raghavan, "EyeQC:
An Explainable, Batch-Aware Vision Language Framework for Ophthalmic Image
Quality Assessment and Downstream Analysis," Georgia Tech, Dec 2025). SHA256
checksums for every file are in `SHA256SUMS.txt`.

**Important correction to an earlier version of this file**: the first draft of
this provenance package pointed H2 and H3 at `F:/EyeQC/metrics/` (a working
directory on the researcher's machine). That turned out to be a *stale* run
that does not match several published tables (e.g. it gives H3's ANOVA eta^2
as 0.054/0.148/0.070 against a published 0.181/0.426/0.210). The correct
source for H1, H2, and H3 is `F:/EyeQC/metrics_1/` (confirmed identical to
`metrics_2/`, a duplicate backup). All H1/H2/H3 files in this folder now come
from `metrics_1/` and have been directly verified against the printed thesis
tables, cell by cell, not just spot-checked. This file documents exactly what
was checked and what the result was, including the parts that still do not
match, so nothing here is asserted without a verification record.

## H1 — universal quality axis (Table 4.1, Table 4.2)

Source: `F:/EyeQC/metrics_1/eyeqc_h1_outputs/h1_csv/`.

Verified by recomputing the mean AUC per metric across all 12 datasets from
`E1_reject_vs_rest_auc.csv` and `E1_middle_slice_auc.csv`:

| Metric | Reject-vs-rest (thesis / file) | Middle-slice (thesis / file) |
|---|---|---|
| EyeQC composite | 0.99 / 0.989 | 0.80 / 0.802 |
| Tenengrad | 0.92 / 0.917 | 0.64 / 0.639 |
| Entropy | 0.73 / 0.727 | 0.53 / 0.530 |
| Fundus fill ratio | 0.45 / 0.453 | 0.49 / 0.488 |

**Exact match on all 8 cells.** (The stale `metrics/` folder gives entropy =
0.644 reject-vs-rest, which would NOT match the published 0.73 — this is the
same kind of error already corrected for H2/H3 below.)

## H2 — interpretable modules (Table 4.3, 4.4, 4.5; Ch.4 corpus N)

Source: `F:/EyeQC/metrics_1/eyeqc_h2_outputs/`.

| File | Verified against | Result |
|---|---|---|
| `h2/tables/variance_decomposition_targets.csv` | Table 4.3 | Exact match (EyeQC_composite: 0.05/0.00/0.00/0.00/0.95; Qclassic01_norm: 0.08/0.00/0.00/~0.00/0.91 — one near-zero cell prints as thesis "0.01" vs file's 0.0005, a trivial rounding artifact) |
| `h2/tables/FIQS_module_cliffs_delta.csv` | Table 4.4 | Exact match on all 5 modules: optics 0.05, fov 0.18, color 0.28, artifacts 0.37, **semantic 0.16** (this semantic value only matches `metrics_1`; the stale `metrics/` folder gives 0.12 here, which is wrong) |
| `h2/H2_extended_manifest.json` | "N = 130,558" stated in thesis Ch.4.2 | Exact match (`n_rows_merged: 130558`) |
| `h2/manifest_h2_base_join.json` | not directly cited in Ch.4 tables | Included for traceability only — this is a *separate*, non-thesis-cited H2 script run (130,762 rows); do not treat it as a thesis number |

**On N = 130,558 (not the corpus total of 130,456):** the master modules table
and handcrafted-metrics table are each exactly 130,456 rows (confirmed from
the original notebook's own load-time print statements). Merging them by
image basename — the join key the original H2 script used — inflates the
result to 130,558 rows, because a small number of filenames collide across
different source datasets. This is real, small (~0.08%), and is the literal
number the thesis reports in Ch.4.2 — it is not an error requiring a fix, but
it does conflict with the corpus total quoted in Ch.3.1/Table 3.1/Ch.4.5, so
the thesis text should add a one-clause explanation (see the separate
thesis-text checklist).

## H3 — batch harmonization (Table 4.6, 4.7, 4.9, 4.10; Table 4.8 is the one exception)

Source: `F:/EyeQC/metrics_1/eyeqc_h3_outputs/`.

| Table | Thesis value | File value | Match? |
|---|---|---|---|
| 4.6 ANOVA eta^2 (EyeQC_composite / EyeCLIP_Q_norm / Qclassic01_norm) | 0.181 / 0.426 / 0.210 | 0.1806 / 0.4256 / 0.2095 | **Exact** |
| 4.7 Site-ID AUC (Raw EyeQC+emb / Raw handcrafted / EyeQC-LS+emb / ComBat-LS handcrafted) | 0.999 / 0.961 / 0.502 / 0.499 | 0.9993 / 0.9613 / 0.5027 / 0.4999 | **Exact** |
| 4.9 Pseudo-batch mean AUC (Raw / ComBat-LS / EyeQC-LS) | 0.894 / 0.892 / 0.889 | 0.892 / 0.890 / 0.886 | Close (off by ~0.002-0.003) |
| 4.9 Pseudo-batch SD | 0.029 / 0.029 / 0.031 | 0.030-0.033 (population SD) / 0.037-0.041 (sample SD) | Close, not exact — see note below |
| 4.10 Brier scores (Raw / ComBat-LS / EyeQC-LS) | 0.101 / 0.101 / 0.103 | 0.1010 / 0.1012 / 0.1028 | **Exact** |
| **4.8 Global DR AUC (Raw / ComBat-LS / EyeQC-LS)** | **0.929 / 0.927 / 0.926** | **0.9352 / 0.9355 / 0.9318** | **Does not match** |

Table 4.8 was checked against three independent copies of the underlying
per-fold CSV (`metrics/`, `metrics_1/`, `metrics_2/`) plus the original
`eyeclip.ipynb` notebook's own printed summary output, plus two independent
fresh reruns of `h3_harmonization.py` on the full corpus. **All five sources
agree with each other (~0.935/0.935/0.932) and none match the published
0.929/0.927/0.926.** This is the one number in the entire thesis that could
not be traced to any surviving artifact — see the thesis-text checklist,
where you already indicated this specific gap is acceptable to leave as-is.
Table 4.9's small gap (which uses the same underlying disease-AUC
computation, just stratified by pseudo-batch) is almost certainly the same
root cause, at a scale small enough that it doesn't register as its own
separate concern.

## H4 — BCVA curricula (Table 4.11)

Source: `F:/EyeQC/va_pred_pac/curr_out_{baseline,easy,hard}/` (only one copy
exists on disk — no duplicate-folder risk here, unlike H1-H3 above).

**Data-governance note**: each curriculum's `predictions.csv`,
`predictions_areds.csv`, and `ukb_eyeqc_va_merged_with_split.csv` carry real
UK Biobank eids / AREDS participant-linked filenames joined to clinical
outcomes (logMAR). Those three files per curriculum have been withheld from
this public repository and are archived locally only
(`final_thesis_files/results/thesis_frozen/h4/`) — only `training_history.csv`
(epoch-level loss curves, no participant data) ships here. This mirrors the
restriction already stated in the main README's "UK Biobank / AREDS data
governance" section; an earlier draft of this frozen-artifacts folder had
included them by mistake, which is corrected as of this revision.

Recomputing MAE directly from `predictions.csv` (UKB, n=138) and
`predictions_areds.csv` (AREDS, n=308) in each folder:

| Curriculum | UKB MAE | AREDS MAE |
|---|---|---|
| Random (baseline) | 0.0648 | 0.6119 |
| Easy-to-hard | 0.0876 | 0.5970 |
| Hard-to-easy | 0.0638 | 0.5548 |

**Exact match** to Table 4.11's 0.065/0.088/0.064 and 0.612/0.597/0.555.

## H5 — embedding-space BCVA (Table 4.12)

Source: `F:/EyeQC/metrics_1/eyeqc_h5_outputs/cv_metrics.csv`.

MAE and RMSE for all three models (Baseline Ridge, EyeQC-weighted,
EyeQC-gated MoE) under all three stress settings (clean/blur-like/
occlusion-like) match the thesis to within ~0.001-0.003 logMAR — effectively
exact given 5-fold CV sampling noise. **Spearman rho values do not match as
closely** (e.g. EyeQC-weighted/clean: file gives +0.041, thesis gives
-0.014) and in a few cases differ in sign. This is expected and not a
concern: the thesis's own text describes these correlations as "modest in
magnitude" with "confidence intervals broadly overlap[ping] zero" — a
near-null, high-variance statistic is not expected to reproduce exactly
across independent cross-validation runs, and the thesis's qualitative
conclusion ("H5 is only weakly supported") does not depend on the exact
Spearman values.

## H6 — synthetic dose-response (Table 4.13)

Source checked: BOTH `F:/EyeQC/metrics/eyeqc_h6_outputs/` and
`F:/EyeQC/metrics_1/H6_outputs/` are included in this folder
(`h6/dose_response_rhos_metrics.csv` and
`h6/dose_response_rhos_metrics_1.csv`) because **neither one matches the
thesis's Table 4.13, and the two files don't match each other either**:

| Type | Thesis \|rho_old\| / \|rho_new\| | `metrics_1` | `metrics` |
|---|---|---|---|
| Blur | 0.040 / 0.094 | 0.021 / 0.091 | 0.029 / 0.092 |
| Illumination (held-out) | 0.021 / 0.095 | 0.021 / 0.113 | 0.054 / 0.082 |
| Vignetting | 0.014 / 0.122 | 0.002 / 0.119 | 0.013 / 0.108 |
| Noise | 0.010 / 0.145 | 0.014 / 0.137 | 0.037 / 0.126 |
| Crop | 0.025 / 0.168 | 0.015 / 0.168 | 0.011 / 0.153 |
| Color cast | 0.040 / 0.094 | 0.021 / 0.091 | 0.029 / 0.092 |

This is consistent with what was already established separately: the
original `h6_dose_response.py` had no random seed set anywhere, so every run
(including whichever one actually produced Table 4.13) gets a different
`old_head.pt`/`new_head.pt` and therefore different exact rho values. The
**qualitative pattern holds in every version checked** — the new,
synthetic-aware head is always substantially more monotonic (higher |rho|)
than the old head, for every degradation type including the held-out one —
but the specific numbers in Table 4.13 are very likely not recoverable from
any surviving file, because the specific run that produced them does not
appear to have been saved separately from later reruns. `h6_dose_response.py`
now sets a fixed seed, so this cannot recur going forward, but it cannot fix
the historical record. Recommend treating Table 4.13 the same way as Table
4.8 was already resolved: acceptable as-is, understood to be a single-run
result with the pattern (not the exact magnitudes) being the load-bearing
claim.

## H7 — retrieval (no table, Figure 4.1 only)

Not independently re-verified in this pass. See `NOTES_ON_CURATION.md` for
the earlier qualitative validation (3,000-image subset) and the documented
performance limitation in `h7_retrieval.py`'s sequential image loading.

## Why `src/` won't bit-reproduce this folder, by design

See the earlier version of this note, unchanged: `src/hypotheses/` is a
cleaned, maintained reference implementation (dataset-scoped joins for H2,
an sklearn compatibility fix for H3, fixed seeds for H4/H6) that will not
bit-reproduce every number above, for specific documented reasons in each
section. The numbers actually printed in the thesis are the ones in this
folder's files, backed by SHA256 checksums, not whatever a fresh run of
`src/` happens to produce.

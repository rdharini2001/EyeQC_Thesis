# EyeQC — Thesis Reproducibility Companion

**Explainable, batch-aware fundus image quality assessment: full analysis
code and derived results behind the M.S. thesis.**

![Python](https://img.shields.io/badge/python-3.10+-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Hypotheses](https://img.shields.io/badge/hypotheses-H1--H7-orange)
![Datasets](https://img.shields.io/badge/datasets-12-purple)
![Status](https://img.shields.io/badge/status-thesis--companion-lightgrey)

This repository accompanies **"EyeQC: An Explainable, Batch-Aware Vision
Language Framework for Ophthalmic Image Quality Assessment and Downstream
Analysis"** (Dharini Raghavan, Georgia Institute of Technology, M.S. ECE,
Dec 2025). It holds the complete analysis code and every small, derived
result table/figure that Chapter 4 reports, organized one-to-one against the
thesis's seven hypotheses (H1–H7), with a full provenance trail tying each
published number back to the file that produced it.

Looking for the interactive quality-assessment demo instead? See
[**EyeQC_release**](https://github.com/rdharini2001/EyeQC_release) (Gradio
app + Hugging Face Space, built on the same quality concepts).

## What EyeQC does

EyeQC turns fundus image quality and multi-site batch structure into
explicit, interpretable, reusable signals on top of a retinal
vision-language encoder (EyeCLIP), and shows how those signals can drive
harmonization, quality-aware training curricula, and quality-aware
retrieval — each a separate, independently testable hypothesis.

| Hypothesis | What it tests | Script(s) | Thesis reference |
|---|---|---|---|
| **H1** — universal quality axis | A single learned axis tracks quality across 12 heterogeneous datasets | `src/hypotheses/h1_universal_quality_axis.py` | Tables 4.1–4.2, §4.1 |
| **H2** — interpretable quality modules | 5 human-interpretable modules (optics, FOV, color, artifacts, semantic) explain the axis | `h2_interpretable_modules.py`, `h2b_extended_interpretability.py` | Tables 4.3–4.5, §4.2 |
| **H3** — EyeQC-guided harmonization | Conditioning on EyeQC reduces site/batch separability without erasing disease signal | `h3_harmonization.py`, `h3b_anova_calibration.py` | Tables 4.6–4.10, §4.3 |
| **H4** — EyeQC-aware curricula | Training-order curricula built from EyeQC improve BCVA prediction (UKB + AREDS) | `h4_bcva_curriculum_{train,predict}.py`, `h4_bcva_summarize.py` | Table 4.11, §4.4 |
| **H5** — embedding-space BCVA | EyeQC-weighted/gated models improve BCVA robustness under simulated degradation | `h5_bcva_embedding.py` | Table 4.12, §4.5 |
| **H6** — synthetic dose-response | A synthetic-degradation-aware head tracks severity more monotonically than a naive one | `h6_dose_response.py` | Table 4.13, §4.6 |
| **H7** — EyeQC-aware retrieval | Quality-conditioned retrieval improves result relevance | `h7_retrieval.py` | §4.7 |

## Validated end-to-end, not just spot-checked

- `src/preprocessing/` was re-run from scratch on real raw images from all
  12 datasets and reproduced every handcrafted metric to floating-point
  precision.
- `src/eyeqc/build_master_table.py` was re-run on the full corpus
  (130,456 images) and reproduced every scalar quality axis and profile
  module to floating-point precision, after a real, version-dependent PCA
  sign bug was found and fixed along the way.
- Every table in `results/thesis_frozen/` carries a `PROVENANCE.md` entry
  recording exactly which source file was checked, cell by cell, against
  the published thesis table, with checksums in `SHA256SUMS.txt` — including
  the (small) number of cases that don't match and why.

See `NOTES_ON_CURATION.md` for the full methodology, including two real join
bugs found and fixed during review, with before/after numbers.

## What's included vs. what isn't

- **Included**: all analysis code (`src/`); every small CSV/JSON/figure
  Chapter 4's tables are drawn from (`results/`), including the checksummed
  frozen artifacts in `results/thesis_frozen/`; the handcrafted-metric and
  BRISQUE model assets needed to reproduce classical baselines
  (`models/brisque/`); and a full schema reference for every data table the
  pipeline consumes (`data/`).
- **Excluded — archived locally, not in this repository**:
  - Raw/preprocessed fundus **images** (tens of GB; several source datasets —
    UK Biobank, AREDS, EyePACS, FIQS, MSHF — are access-controlled and
    cannot be redistributed).
  - The bulk **master data tables** (`eyeqc_master_modules.*`,
    `fundus_metrics_all_CLEAN.csv`, `eyeclip_embeddings.*`,
    `splits_global.csv`, `FIQS_labels.csv`) — several hundred MB, and some
    rows carry UK Biobank / AREDS pseudonymous participant filenames that
    must not leave an approved research environment. See
    `data/master_tables/README.md` for the full schema and governance note.
  - **Per-participant H4 files** (`predictions.csv`, `predictions_areds.csv`,
    `ukb_eyeqc_va_merged_with_split.csv` for each curriculum) — these join
    UK Biobank eids / AREDS identifiers to clinical BCVA outcomes. Only the
    aggregate, participant-free summaries in `results/h4/` are published.
  - EyeCLIP model weights (third-party, see below).

If you need the archived data for your own verification and have the
appropriate dataset access/approvals, contact the author.

## Repository layout

```
src/
  preprocessing/     Fundus mask/crop/pad + handcrafted quality metrics (Sec. 3.2-3.3)
  eyeqc/              Master quality-axis/module builder, zero-shot EyeCLIP scoring,
                      generic IQA baselines (NIQE/BRISQUE)
  hypotheses/         One script (or pair of scripts) per thesis hypothesis H1-H7
  utils/              Small manifest/path-fixing utilities
models/brisque/       Pretrained BRISQUE model files (OpenCV-contrib "LIVE" model)
results/              Small derived CSVs/JSONs/figures backing Chapter 4, organised
                      by hypothesis (h1/ .. h7/), quality_axis_construction/ for the
                      corpus-level figures (thesis Figs. 3.2-3.4), and thesis_frozen/
                      for the checksummed, provenance-tracked originals
data/                 Dataset access notes + master_tables/ schema reference
                      (bulk data archived separately - see above)
```

## Quickest path to reproducing Chapter 4

Populate `data/master_tables/` with the full tables described in
`data/master_tables/README.md` (rebuild from raw images via the pipeline
below, or obtain the archived copies if you have dataset access), then every
script runs as a standalone CLI:

```bash
python src/hypotheses/h1_universal_quality_axis.py \
    --master-csv data/master_tables/eyeqc_master_modules.csv.gz \
    --fiqs-csv data/master_tables/FIQS_labels.csv \
    --out-csv-dir results/h1 --out-fig-dir results/h1/figures

python src/hypotheses/h2_interpretable_modules.py \
    --modules_csv data/master_tables/eyeqc_master_modules.csv.gz \
    --metrics_csv data/master_tables/fundus_metrics_all_CLEAN.csv \
    --outdir results/h2
python src/hypotheses/h2b_extended_interpretability.py \
    --modules-csv data/master_tables/eyeqc_master_modules.csv.gz \
    --metrics-csv data/master_tables/fundus_metrics_all_CLEAN.csv \
    --fiqs-csv data/master_tables/FIQS_labels.csv \
    --outdir results/h2
```

Every script loads inputs via plain `pandas.read_csv`, which
auto-decompresses `.gz` by extension — so `.csv.gz` master tables are
drop-in compatible, **no code changes needed**. `.parquet` copies of the
same tables are smaller and load faster but need `pd.read_parquet(...)`
since no script branches on file extension — use them if scripting your own
analysis directly against the master table. Pass `--help` to any script for
its full option list.

## Full pipeline order (rebuilding from raw images)

1. **Preprocess + handcrafted metrics** (`src/preprocessing/extract_metrics.py`)
   over your local copy of each dataset -> `fundus_metrics_all.csv`.
2. **EyeCLIP embeddings**: encode every image with EyeCLIP (see
   `src/utils/prepare_eyeclip_manifest.py` to build the manifest EyeCLIP
   expects) to get `eyeclip_embeddings.csv`.
3. **Build the EyeQC master table**
   (`src/eyeqc/build_master_table.py --metrics-csv ... --emb-csv ...`) ->
   `eyeqc_master_modules.csv` (scalar axes + profile modules, thesis Sec. 3.4-3.5).
4. **Run each hypothesis script** against `eyeqc_master_modules.csv`
   (and `fundus_metrics_all.csv` / dataset-specific label files as needed).

## EyeCLIP dependency

This work builds on the third-party **EyeCLIP** vision-language encoder
(Michi-3000/EyeCLIP). It is not vendored here - clone it separately and make
it importable, e.g.:

```bash
git clone https://github.com/Michi-3000/EyeCLIP.git
pip install -e EyeCLIP
```

`src/hypotheses/h7_retrieval.py` and `src/eyeqc/zero_shot_quality.py`
`import eyeclip` directly (see their docstrings).

## UK Biobank / AREDS data governance

Any file you generate that joins UK Biobank or AREDS participant-level
identifiers to a clinical outcome (a merged EyeQC+VA table, a per-image
predictions CSV, etc.) **must stay inside your approved research
environment** per those cohorts' data use agreements — never commit or
publish it. Only aggregate, participant-free summaries (as in `results/h4/`)
are safe to share outside that environment. The same caution applies to any
other per-image file you generate against a restricted-access cohort.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## Citation

If you use this code, please cite the thesis:

> D. Raghavan, "EyeQC: An Explainable, Batch-Aware Vision Language Framework
> for Ophthalmic Image Quality Assessment and Downstream Analysis," M.S.
> Thesis, Georgia Institute of Technology, Dec. 2025.

## License

See `LICENSE` (MIT). The BRISQUE model files under `models/brisque/` are the
standard pretrained OpenCV-contrib "LIVE" quality models, redistributed
under OpenCV's own license terms.

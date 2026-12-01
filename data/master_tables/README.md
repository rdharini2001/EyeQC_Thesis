# Master tables (schema reference — bulk files archived separately)

This folder documents the data artifacts every `src/hypotheses/*.py` script
expects as input. The bulk files themselves are **not stored in this
repository** — they total several hundred MB and several of them embed
UK Biobank / AREDS pseudonymous participant filenames (`<eid>_21015_0_0`,
`61646 QUA F2 RE LS`, ...), which must not be redistributed outside an
approved research environment under those cohorts' data use agreements.
FIQS's human labels are similarly withheld pending the originating study's
own redistribution terms. They are archived locally (`final_thesis_files/`)
and are available on request for anyone with the appropriate dataset access.

Only the small, non-identifying global config files ship here:
`eyeqc_metric_weights_global.json`, `eyeqc_selected_metrics_global.json`.

## What the withheld files contain

| File | Rows x cols | What it is |
|---|---|---|
| `eyeqc_master_modules.{csv.gz,parquet}` | 130,456 x 568 | The single, verified-clean master table: `dataset`, `image_id`, `image_path`, all 20 handcrafted metrics, 512 EyeCLIP embedding dims (`emb_0`..`emb_511`, populated for the subset of images that have embeddings, `NaN` elsewhere), `split`, `Qclassic01[_norm]`, `EyeCLIP_Q_pred/norm`, 20 dataset-harmonised (`_harm`) metric columns, `EyeQC_metrics_raw/norm`, `EyeQC_composite`, and the 5 profile modules. This is the direct output of `src/eyeqc/build_master_table.py` and the exact input every H1-H7 script's `--modules-csv`/`--master-csv` argument expects. |
| `fundus_metrics_all_CLEAN.csv` | 130,456 x 23 | `dataset`, `image_id`, `image_path` + the 20 raw handcrafted metrics only, column-sliced directly from the master table above (i.e. guaranteed to be exactly the same 130,456 images, one row each). Use this for any script's `--metrics-csv` argument. |
| `eyeclip_embeddings.{csv.gz,parquet}` | 26,911 x 513 | `image_path` + `emb_0..emb_511`, for the subset of the corpus with computed EyeCLIP embeddings (this is intentionally a subset - see note below). |
| `splits_global.csv` | 130,456 rows | `image_path`, `split` (train/val/test), matching the master table 1:1. Subject-grouped within each dataset where a participant ID column was available at extraction time (thesis Section 3.4). |
| `FIQS_labels.csv` | 2,246 rows | Human quality labels for the FIQS dataset: `file_name`, `qualityLevel` (0/1/2 = Reject/Usable/Good), `meanOpinionScore` (MOS), plus intermediate rater columns. Used by `h1_universal_quality_axis.py --fiqs-csv` and `h2b_extended_interpretability.py --fiqs-csv`. |

Rebuilding these from raw images yourself (see the main README's "Full
pipeline order") reproduces them exactly — this was independently verified
end-to-end during curation (see `NOTES_ON_CURATION.md`).

## Two formats for the large files, if you regenerate them yourself

The two big tables (master, embeddings) are easiest to keep in both formats:

- **`.csv.gz`**: plain gzip-compressed CSV. Every script in `src/` loads its
  inputs via `pandas.read_csv`, which auto-decompresses `.gz` by file
  extension — so this format is **drop-in compatible with every script as
  shipped, no code changes needed**. This is what the main README's
  "Quickest path" examples use.
- **`.parquet`** (snappy-compressed, 2-3x smaller again and faster to load):
  needs `pandas.read_parquet(...)` (requires `pyarrow`, already in
  `requirements.txt`) since none of these scripts branch on file extension.
  Convert to CSV yourself with
  `pd.read_parquet(f).to_csv(f.replace('.parquet', '.csv'), index=False)` if
  you need a script to consume it that way.

Both formats were generated from, and verified to round-trip to, the exact
same DataFrame (same shape, same `image_path` values) — they are not
independent re-extractions.

## Data-integrity note: do not use the original loose `fundus_metrics_all.csv`

If you have access to the original, larger working directory this release
was curated from, note that its loose `metrics/fundus_metrics_all.csv` (not
included here) is **corrupted**: it is a concatenation of two incompatible
extraction runs with different column counts (23 vs. 24 fields), spliced
together at row 130,457. Only the first 130,456 rows of that file belong to
the corpus that actually produced this thesis's reported numbers.
`fundus_metrics_all_CLEAN.csv` was derived directly from the verified-clean
`eyeqc_master_modules.parquet` specifically to sidestep that corrupted file -
use `fundus_metrics_all_CLEAN.csv`, not any copy of the original loose file,
as the `--metrics-csv` input everywhere. See `NOTES_ON_CURATION.md` for the
full investigation.

## Why the embeddings file only covers 26,911 of 130,456 images

`eyeclip_embeddings.parquet` was computed for a subset of the corpus (UK
Biobank plus other embedding-dependent analyses); `eyeqc_master_modules.parquet`
already has these same embeddings left-joined in (`emb_0`..`emb_511` are
`NaN` for images without a computed embedding). Both files are kept as
standalone artifacts because some scripts (e.g. `h6_dose_response.py`)
expect embeddings as a standalone file.

## UK Biobank / AREDS / FIQS governance

`image_id`/`image_path` for UKB rows are the pseudonymous filenames used
throughout the corpus (e.g. `<eid>_21015_0_0`); AREDS rows carry that
study's own participant-linked filenames (e.g. `61646 QUA F2 RE LS`). These
are kept out of this public repository, full stop — not just the explicitly
clinical-outcome files. Any UKB- or AREDS-derived row you export further
(e.g. joining in BCVA labels for H4) must stay inside your own approved
research environment under those cohorts' data use agreements; see the main
README's "UK Biobank / AREDS data governance" section. FIQS labels are
withheld for the separate reason that the originating study's own
redistribution terms were never independently confirmed.

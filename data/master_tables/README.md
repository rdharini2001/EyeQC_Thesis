# Master tables

This folder documents the tables that every script in `src/hypotheses/` reads. The tables
themselves are not stored in this repository. They total several hundred megabytes, and several
of them contain UK Biobank and AREDS pseudonymous participant filenames (for example
`<eid>_21015_0_0`), which cannot be redistributed outside an approved research environment. The
FIQS labels are withheld until the originating study's redistribution terms are confirmed. The
files are available on request to anyone with the appropriate dataset access.

Two small, non-identifying configuration files are included:
`eyeqc_metric_weights_global.json` and `eyeqc_selected_metrics_global.json`.

## Contents of the withheld tables

| File | Size | Description |
|---|---|---|
| `eyeqc_master_modules.csv.gz` or `.parquet` | 130,456 rows, 568 columns | The master table written by `src/eyeqc/build_master_table.py`. It holds dataset, image ID and path, the 20 handcrafted metrics, the 512 EyeCLIP dimensions (`emb_0` to `emb_511`, empty for images without an embedding), the split, the four scalar quality axes, the 20 dataset-harmonized metric columns and the five profile modules. It is the input for the `--modules-csv` and `--master-csv` arguments. |
| `fundus_metrics_all_CLEAN.csv` | 130,456 rows, 23 columns | Dataset, image ID, image path and the 20 raw handcrafted metrics, sliced from the master table so that the images match one to one. Use it for `--metrics-csv`. |
| `eyeclip_embeddings.csv.gz` or `.parquet` | 26,911 rows, 513 columns | Image path and `emb_0` to `emb_511` for the subset of images with computed embeddings. The master table already contains the same values. |
| `splits_global.csv` | 130,456 rows | Image path and train, validation or test split, grouped by participant within each dataset where an identifier was available (thesis Section 3.4). |
| `FIQS_labels.csv` | 2,246 rows | FIQS quality class (0, 1, 2 for Reject, Usable, Good), mean opinion score and rater columns, read through `--fiqs-csv` in H1 and H2. |

Rebuilding these tables from raw images with the pipeline in the main README reproduces them; see
[`docs/reproducibility.md`](../../docs/reproducibility.md) for the comparison.

## CSV and Parquet

The two large tables are convenient in both formats. Every script loads its inputs with
`pandas.read_csv`, which decompresses `.csv.gz` by extension, so the compressed CSV works without
any change. Parquet files are smaller and load faster but need `pandas.read_parquet` (the
`pyarrow` package is listed in `requirements.txt`). To use a Parquet file with a script, convert it:

```python
pd.read_parquet("eyeqc_master_modules.parquet").to_csv("eyeqc_master_modules.csv", index=False)
```

## A corrupted metrics file

If you work from a larger copy of the original project, avoid its loose `fundus_metrics_all.csv`.
It concatenates two extraction runs with different column counts (23 and 24 fields) from row
130,457 onward. Only the first 130,456 rows belong to the corpus behind the thesis. Use
`fundus_metrics_all_CLEAN.csv` instead.

## Why the embeddings cover 26,911 images

EyeCLIP embeddings were computed for a subset of the corpus, mainly UK Biobank and the
embedding-dependent analyses. The master table already includes them, and the standalone file is
kept because some scripts, such as `h6_dose_response.py`, read embeddings separately.

# Dataset manifest

The EyeQC master table (thesis Table 3.1) is built from 12 fundus cohorts.
**The raw images themselves are not redistributed here** - obtain each from
its own source and place it under a common root (`--image-root` for
`src/preprocessing/extract_metrics.py`); a sample `datasets.json` mapping is
provided in this folder for that purpose.

You only need to do that if you're rebuilding the master table from scratch.
`master_tables/README.md` in this same folder documents the schema of every
table the H1-H7 scripts expect (the master quality-axis/module table,
handcrafted metrics, EyeCLIP embeddings, splits, FIQS human labels) — the
bulk files themselves are archived outside this repository rather than
committed here, both for size and because several of them carry UK Biobank /
AREDS pseudonymous participant filenames that must not be redistributed
outside an approved research environment (see that folder's README for the
full governance note). Rebuilding them from raw images via the pipeline
below reproduces them exactly, which was independently verified during
curation (`NOTES_ON_CURATION.md`).

| Dataset | Access | Notes |
|---|---|---|
| AI-READI | Public (AI-READI consortium) | |
| AREDS | Controlled (dbGaP) | Requires an approved data access request. |
| UK Biobank (UKB) | Controlled | Requires an approved UK Biobank application; fundus images are under Category 100017 (fields 21015/21016 for BCVA). |
| MESSIDOR | Public | |
| APTOS | Public (Kaggle "APTOS 2019 Blindness Detection") | Ships with `train.csv`/`test.csv` used directly by `h3_harmonization.py`. |
| EyePACS | Public (Kaggle "Diabetic Retinopathy Detection" / EyePACS) | |
| FIQS | Restricted / by request from the originating study | Used only for human-label alignment in H1/H2 (`--fiqs-csv`); optional. |
| MSHF | Restricted / institutional | Includes human quality-rating ground truth. |
| Real_Fundus | Public/aggregated real-world set | |
| REFUGE2 | Public | |
| RFMiD | Public | |
| ORD | Public (Kaggle "Ocular Disease Recognition (ODIR-5K)") | "ORD" is this thesis's shorthand for ODIR-5K; `full_df.csv`'s `filepath` column and its N/D/G/C/A/H/M/O label columns are ODIR-5K's own schema. Thesis Table 3.1's "internal institutional" description for this row is a documentation slip - the underlying data is public, not institutional. |

## Expected layout

`extract_metrics.py` resolves every path in `datasets.json` under
`--image-root`, e.g.:

```
<image-root>/
  AI_READI/images/*.jpg
  AREDS/images/*.jpg
  UKB/images/*.png
  MESSIDOR/images/*.jpg
  APTOS/images/*.png   (+ APTOS/train.csv, APTOS/test.csv)
  EyePACS/train/*.jpeg
  EyePACS/test/*.jpeg
  FIQSDataset/images/*.jpg
  MSHF/images/*.jpg
  Real_Fundus/images/*.jpg
  REFUGE2/images/*.jpg
  RFMiD/images/*.png
  ORD/images/*.jpg
```

See `datasets.json` in this folder for the exact mapping consumed by
`extract_metrics.py --datasets-json`.

## UK Biobank / AREDS derived data

Any file you generate that carries UK Biobank or AREDS participant-level
identifiers (a merged EyeQC+VA table, a per-image predictions CSV, etc.)
must stay inside your approved research environment per those cohorts' data
use agreements. Only aggregate, participant-free summaries (as in
`results/h4/`) are safe to publish. See the README's "UK Biobank / AREDS
data governance" section.

# Data

The EyeQC master table is built from 12 fundus cohorts (thesis Table 3.1). The images are not
redistributed here. Obtain each cohort from its own source and place it under one root folder,
which is passed as `--image-root` to `src/preprocessing/extract_metrics.py`. [`datasets.json`](datasets.json)
maps each cohort to its folder.

You only need the images to rebuild the master table from scratch. The tables that the H1 to H7
scripts read are described in [`master_tables/README.md`](master_tables/README.md); the large files
are kept outside this repository.

| Dataset | Access | Notes |
|---|---|---|
| AI-READI | Public (AI-READI consortium) | |
| AREDS | Controlled (dbGaP) | Needs an approved data access request. |
| UK Biobank (UKB) | Controlled | Needs an approved application. Fundus images are in Category 100017, and best-corrected visual acuity is in fields 21015 and 21016. |
| MESSIDOR | Public | |
| APTOS | Public (Kaggle, APTOS 2019 Blindness Detection) | `train.csv` and `test.csv` are read by `h3_harmonization.py`. |
| EyePACS | Public (Kaggle, Diabetic Retinopathy Detection) | |
| FIQS | Restricted, from the originating study | Human quality labels, used only for the FIQS alignment in H1 and H2 (`--fiqs-csv`). |
| MSHF | Restricted, institutional | Includes human quality ratings. |
| Real Fundus | Public, aggregated | |
| REFUGE2 | Public | |
| RFMiD | Public | |
| ORD | Public (Kaggle, ODIR-5K) | "ORD" is the thesis shorthand for ODIR-5K. Table 3.1 describes this row as an institutional dataset, which is a documentation slip. |

## Expected layout

`extract_metrics.py` resolves every folder in `datasets.json` under `--image-root`:

```
<image-root>/
  AI_READI/images/*.jpg
  AREDS/images/*.jpg
  UKB/images/*.png
  MESSIDOR/images/*.jpg
  APTOS/images/*.png        (and APTOS/train.csv, APTOS/test.csv)
  EyePACS/train/*.jpeg
  EyePACS/test/*.jpeg
  FIQSDataset/images/*.jpg
  MSHF/images/*.jpg
  Real_Fundus/images/*.jpg
  REFUGE2/images/*.jpg
  RFMiD/images/*.png
  ORD/images/*.jpg
```

## UK Biobank and AREDS data

Files that carry UK Biobank or AREDS participant identifiers, such as a merged EyeQC and visual
acuity table or a per-image prediction file, must stay inside your approved research environment
under the data use agreements of those cohorts. Only aggregate, participant-free summaries, like
those in `results/h4/`, can be shared.

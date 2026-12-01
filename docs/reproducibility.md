# Reproducibility notes

This page records how the code and results in this repository were checked against the thesis,
which parts reproduce exactly, and where they differ. It is meant for anyone who wants to rerun
an analysis or extend the work.

## What was traced to the thesis

Every number in Chapter 4 (Tables 4.1 to 4.13 and the retrieval results) was matched to the
output file that produces it, and the script that wrote that file is the one in
`src/hypotheses/`. The matching outputs are stored unmodified in
[`results/thesis_frozen/`](../results/thesis_frozen/) with SHA-256 checksums, and
[`PROVENANCE.md`](../results/thesis_frozen/PROVENANCE.md) lists the cell-by-cell comparison with
the printed tables.

| Hypothesis | Script | Thesis tables |
|---|---|---|
| H1 | `h1_universal_quality_axis.py` | 4.1, 4.2 |
| H2 | `h2_interpretable_modules.py`, `h2b_extended_interpretability.py` | 4.3 to 4.5 |
| H3 | `h3_harmonization.py`, `h3b_anova_calibration.py` | 4.6 to 4.10 |
| H4 | `h4_bcva_curriculum_train.py`, `h4_bcva_curriculum_predict.py`, `h4_bcva_summarize.py` | 4.11 |
| H5 | `h5_bcva_embedding.py` | 4.12 |
| H6 | `h6_dose_response.py` | 4.13 |
| H7 | `h7_retrieval.py` | Section 4.7 |

## Known differences from the thesis

Most values match to the reported precision. The exceptions are small:

- **Table 4.2.** The median specificity of the transferred threshold is 0.768 in the output file,
  against 0.80 in the thesis. Every other cell in the table matches.
- **Table 4.3.** The artifacts weight for the `Qclassic01_norm` target is 0.0005 in the output
  file and 0.01 in the thesis. Both are negligible.
- **Table 4.8.** The referable-DR AUCs on APTOS are about 0.935, 0.935 and 0.932 (raw,
  ComBat-LS, EyeQC-LS) in every surviving output and in two fresh reruns, against 0.929, 0.927
  and 0.926 in the thesis. No surviving artifact reproduces the printed values. The conclusion is
  unchanged, since all three strategies remain within a few thousandths of each other. Table 4.9,
  which uses the same computation by pseudo-batch, differs by 0.002 to 0.003.
- **Table 4.12.** MAE and RMSE agree to within 0.001 to 0.003 logMAR. The Spearman correlations
  hover around zero and differ between cross-validation runs, as the thesis text anticipates.
- **Table 4.13.** Rerunning the head training gives the same qualitative result, with a more
  monotonic dose-response for every degradation including the held-out one, but different exact
  values (for example blur |rho_new| 0.091 to 0.116 against 0.094). The script now seeds PyTorch,
  which makes later reruns repeatable.

## Join keys across datasets

Image basenames are not unique across cohorts. FIQS and Real_Fundus share 51 of them, for
example `00001.png`. The original H2 and FIQS analyses joined on the basename alone, which
produced a merged table of 130,558 rows (the corpus has 130,456 images) and added 153 rows to the
FIQS label analysis (2,399 instead of 2,246). Those are the numbers printed in the thesis.

The scripts in this repository join on dataset and basename, and select FIQS rows explicitly
before merging labels. With the stricter join:

- the merged table has 130,456 rows and 579 handcrafted metric columns;
- Table 4.3 is unchanged to three decimals;
- Table 4.4 shifts modestly, with absolute Cliff's delta of 0.048 (optics), 0.171 (field of
  view), 0.289 (colour), 0.400 (artifacts) and 0.163 (semantic), against 0.05, 0.18, 0.28, 0.37
  and 0.16 in the thesis. The ranking and signs are the same;
- the site-wise correlation between EyeQC and MOS in Section 4.1.4 has a single site. FIQS is the
  only cohort with human opinion scores, and the second "site" in the original analysis (Real
  Fundus, rho of about +0.09) came entirely from the 51 colliding filenames. The stricter join
  gives rho = -0.181 for FIQS (n = 2,246).

`results/h1/E3_sitewise_spearman_eyeqc_mos.csv` and `E3_monotonicity_stats.csv` hold the
corrected single-site version. The figure `H1_F9_sitewise_spearman_eyeqc_mos.png` was drawn from
the earlier two-site table and has not been redrawn.

`results/thesis_frozen/` keeps the original outputs, so both versions are available.

## Direction of the colour and artifacts modules

Table 3.5 defines every profile module so that a higher value means better quality. In the master
table the thesis results were computed from, two modules do not follow that direction. On the
training split `EyeQC_artifacts` correlates positively with illumination non-uniformity
(r = 0.80), dark-border ratio (0.60) and saturation fraction (0.54), so a higher value means more
artifacts. `EyeQC_color` shows the same pattern more weakly (r = 0.15 with saturation fraction).
`EyeQC_optics` (r = 0.84 with Tenengrad) and `EyeQC_fov` (r = 0.57 with fundus fill ratio) follow
the documented direction.

`build_master_table.py` anchors the two modules so that they reproduce the published sign. The
anchor argument of `build_module_score` also fixes a separate problem: the sign of a principal
component is arbitrary and can flip between scikit-learn versions, which inverted three of the
four PCA-based modules in test rebuilds. Anyone who prefers the documented convention can negate
the two anchors, but Tables 4.3 to 4.5 would then change for those modules. The signed Cliff's
delta values are in `results/h2/tables/FIQS_module_cliffs_delta.csv`.

## Rebuilding from raw images

Three checks were run on the real data.

1. **Handcrafted metrics.** Three images per dataset (36 in total, fixed seed) were processed
   from raw pixels through `fundus_prep.py` and `quality_metrics.py`. 35 reproduced all 20
   metrics to a relative error of about 1e-7. The 36th, a UK Biobank image, could not be located
   locally.
2. **Master table.** `build_master_table.py` was run on all 130,456 images and compared with the
   original table. The train, validation and test split matches exactly. The scalar axes and four
   modules agree to between 1e-7 and 1e-3, and the composite, EyeCLIP and semantic scores to
   within 1.8e-3 (correlation above 0.99999), consistent with solver differences between
   scikit-learn versions.
3. **EyeCLIP embeddings.** 22 images from 11 datasets were encoded from scratch with the released
   checkpoint. The cosine similarity with the stored embedding exceeds 0.9999996 for every image.

A share of the UK Biobank paths in the master table point to files that are no longer on the
machine used for these checks (347 of a 3,000-image sample, about 12%), so a complete
re-extraction of that cohort needs the original files.

## Rerunning the experiments

- **H3.** Recent scikit-learn versions removed the `multi_class` argument of
  `LogisticRegression`, so the multinomial solver is now used. The multi-class site-ID AUCs
  move by 0.007 to 0.008, and the binary disease AUCs are unaffected.
- **H5.** Starting from the participant-level visual-acuity file, the script reproduces the same
  784-image, 760-participant cohort and MAE values equal to Table 4.12 at the reported precision.
- **H7.** `encode_images()` loads images one at a time, which is slow on an external drive. A
  3,000-image subset reproduced the ordering baseline < gated < weighted, but not the absolute
  mean EyeQC values, which depend on the candidate pool.
- **H4.** The original checkpoints and prediction files reproduce Table 4.11 exactly: recomputing
  the MAE gives 0.0648, 0.0876 and 0.0638 on UK Biobank (n = 138) and 0.6119, 0.5970 and 0.5548
  on AREDS (n = 308). Retraining from scratch is a different matter. The training script
  originally set no random seed, and cuDNN selects convolution algorithms non-deterministically,
  so two identically configured runs differed. The script now takes `--seed` and enables
  deterministic algorithms, after which repeated runs are bit-identical. A fresh run with seed 42
  and 40 epochs gave the following.

  | Curriculum | UK Biobank MAE (n = 155) | AREDS MAE (n = 1,541) |
  |---|---|---|
  | Random | 0.1285 | 0.5344 |
  | Easy to hard | 0.1315 | 0.4648 |
  | Hard to easy | 0.1360 | 0.5250 |

  Errors are about twice those in Table 4.11, the evaluation sets are different sizes, and
  easy-to-hard generalizes best to AREDS in this run, where the thesis reports hard-to-easy. The
  H4 comparison should therefore be read as one training run on a small cohort. Reporting a mean
  and standard deviation over several seeds is the natural next step.

## Compatibility changes

- Checkpoints are loaded with `weights_only=False` because they contain NumPy scalars; they are
  only ever produced by this pipeline.
- Scripts that print Greek symbols switch stdout to UTF-8 on Windows consoles.
- `requirements.txt` pins `matplotlib<3.9`, because several scripts pass `labels=` to
  `boxplot`, which newer releases renamed.
- `zero_shot_quality.py` wrote to a string path with `.write_text()`; it now uses a `Path`.

## What is not included

- A superseded H4 variant that trained a curriculum for diabetic retinopathy classification on
  APTOS and RFMiD. Its outputs do not correspond to Table 4.11.
- A later, separate project that builds on the thesis for a journal manuscript, and an OCTA
  dataset that lies outside the thesis scope.
- Raw and preprocessed images, the EyeCLIP checkpoint, and the per-participant UK Biobank and
  AREDS prediction files (see the data governance section of the README).
- The label "H6" in one intermediate folder actually held retrieval results, which are H7 here.

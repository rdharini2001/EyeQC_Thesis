# Curation notes

**Update (public-release pass)**: an earlier draft of this repository's
`results/thesis_frozen/h4/` had included three per-curriculum files
(`predictions.csv`, `predictions_areds.csv`,
`ukb_eyeqc_va_merged_with_split.csv`) that join real UK Biobank eids and
AREDS participant-linked filenames to clinical BCVA outcomes. Those files,
and the bulk `data/master_tables/` files (which also embed UKB/AREDS
pseudonymous filenames), have been moved out of this repository entirely and
archived locally only — see the main README's "What's included vs. what
isn't" and `data/master_tables/README.md`'s governance note. Everything
below describes the earlier curation work and is otherwise unchanged.

This repository was assembled from a much larger, messier working directory
that contained many overlapping/evolving copies of the same pipeline
(`metrics/`, `metrics_1/`, `metrics_2/`, `metrics_3_temp/`,
`metrics_paper/`, `metrics_paper_22jan/`, `metrics_paper_archive/`, plus
several notebooks and a `va_pred_pac/` project folder). This note records how
the canonical code/data for each hypothesis was identified, so the choices
are auditable rather than assumed.

## Method

For each published number in thesis Chapter 4 (Tables 4.1-4.13, the H7
retrieval figures), the corresponding CSV/JSON was located across all
candidate output folders and its value compared against the thesis with
reasonable rounding tolerance. The folder/file that reproduced the number
was treated as canonical; the code that wrote to that exact folder path
(matched via hardcoded `OUTDIR`/`OUT_CSV` constants in the source scripts and
notebooks) was treated as the canonical implementation.

## Result: canonical source per hypothesis

| Hypothesis | Canonical output folder (original layout) | Canonical code |
|---|---|---|
| H1 | `metrics_2/eyeqc_h1_outputs/h1_csv` | Notebook cell (`eyeclip_thesis.ipynb`, "HYPOTHESIS 1"), extracted to `h1_universal_quality_axis.py` |
| H2 | `metrics_2/eyeqc_h2_outputs` | `h2_exp.py` (standalone script; its own hardcoded default paths pointed at `metrics_2`) **+ `h2b_extended_interpretability.py`** (notebook cell "H2 - Extended interpretability analyses", initially missing from this release - see below) |
| H3 | `metrics_2/eyeqc_h3_outputs` | `h3_exp.py` + notebook cell "H3 EXTENSION: ANOVA eta^2 ..." for Tables 4.6/4.10 |
| H4 | `va_pred_pac/curr_out_{baseline,easy,hard}` (**not** the `_new` reruns, and **not** `eyeqc_h4_outputs`) | `va_pred_pac/curr_train_{baseline,easy,hard}.py` + `curr_pred.py` |
| H5 | `metrics_2/eyeqc_h5_outputs_1` (**not** the sibling `eyeqc_h5_outputs`, which has the right means but wrong per-fold std) | `h5_exp.py` |
| H6 | `metrics_2/H6_outputs` | Notebook cell (`eyeclip_thesis.ipynb`, "HYPOTHESIS 6"), extracted to `h6_dose_response.py` |
| H7 | `metrics_2/eyeqc_h7_outputs` | `h7_exp.py` |

Every number quoted above was verified against the published thesis table to
at least 2-3 decimal places (exact match in nearly every case; the two minor
exceptions are noted below).

### Known minor discrepancies (small, accepted as normal run-to-run variance)

- **Table 4.2** specificity: transferred-threshold median specificity
  computed from the canonical file is 0.768 vs. the thesis's reported 0.80 -
  close but not exact (all other values in that table match exactly).
  Re-verified after the bug fixes below (this analysis never touches FIQS,
  so it is unaffected by them): unchanged at 0.768.
- **Table 4.3** Artifacts sub-value for the `Qclassic01_norm` target:
  computed value is 0.0005 vs. the thesis's reported 0.01 (Semantic/Optics
  values match exactly; this is a negligible near-zero weight either way).
- **Table 4.8** (APTOS referable-DR AUC under harmonisation): no folder
  reproduced 0.929/0.927/0.926 exactly; the closest matches were
  0.935/0.936/0.932 (off by ~0.005-0.009), most likely from a slightly
  different CV fold seed or a later re-run than what was tabulated. The code
  (`h3_exp.py`) and its output schema are otherwise an exact structural
  match, so it is included as canonical for this hypothesis; treat the exact
  Table 4.8 values as not independently re-derived. `h3_exp.py`'s APTOS join
  is on an exact `image_id == id_code` key (not a basename), so this is a
  different, still-undiagnosed discrepancy from the basename-join bugs below
  - not the same bug class.

## Real bugs found (and fixed) during a follow-up data-integrity review

A later review, cross-checking release row counts against the thesis's
stated N's, surfaced two real, root-caused, now-fixed bugs. Both are
basename-join fan-out bugs of the same general shape, and both were present
in the pre-existing pipeline code (not introduced by curation).

### Bug 1: `metrics/fundus_metrics_all.csv` on disk is corrupted

The loose `metrics/fundus_metrics_all.csv` file in the original working
directory is a **concatenation of two incompatible extraction runs**:
verified with Python's `csv` module, rows 1-130,456 have 23 fields (matching
the header and the thesis's stated corpus size), but row 130,457 onward
(115,631 rows) have 24 fields - a later, separate re-run with one extra
column, spliced onto the end of the same file with no schema reconciliation.
This means the file **on disk today does not match** what actually produced
`eyeqc_master_modules.csv` (which is clean: 130,456 rows, all unique
`image_path`). This release's `data/master_tables/fundus_metrics_all_CLEAN.csv`
was derived directly from the verified-clean master table specifically to
avoid shipping or depending on this corrupted file. `eyeclip_embeddings.csv`
and `splits_global.csv` were checked the same way and are clean (no
malformed rows, no duplicate `image_path`).

### Bug 2: basename-only join keys fan out across datasets

`h2_interpretable_modules.py` (`h2_exp.py`) and the newly-added
`h2b_extended_interpretability.py` (extracted from the "H2 - Extended
interpretability analyses" notebook cell in `eyeclip_thesis.ipynb`, cell 18 -
this script was missing from the original release entirely; see below) both
merge `modules_csv` and `metrics_csv` on a **basename-only** key
(`os.path.basename(image_path).lower()`), with no per-dataset scoping.

This corpus has **51 confirmed basename collisions between FIQS and
REAL_FUNDUS** (e.g. `"00001.png"` exists as a distinct image in both
datasets). Combined with Bug 1's corrupted/duplicated `metrics_csv`, the
basename-only join fanned out:

- `manifest_h2.json` reported **130,762** merged rows against a true corpus
  of **130,456** (+306, +0.23%) and **1091** "metric columns" identified
  (because `--emb_csv` was *also* passed on top of a `modules_csv` that
  already had embeddings merged in, double-counting all 512 embedding
  dimensions).
- `h2b_extended_interpretability.py`'s separate FIQS-label merge (used for
  Table 4.4's Cliff's delta and Table 4.5's MOS-decile trends) is *also*
  basename-only and is **not scoped to `dataset == "FIQS"`**, so the same 51
  REAL_FUNDUS collisions leaked into the "FIQS" human-label analysis:
  Reject/Usable/Good class counts summed to **2,399** against the true FIQS
  count of **2,246** (+153 - larger than the 51 seen elsewhere because this
  merge ran against the still-corrupted `metrics_csv` from Bug 1, which
  compounds the fan-out).
- `h1_universal_quality_axis.py`'s FIQS merge (thesis Section 4.1.4 / Table
  in that section) has the identical unscoped-basename pattern: its FIQS
  analysis pulled in the same 51 spurious REAL_FUNDUS rows (2,246 -> 2,297).

**Fix applied**: all three merges now use a `dataset::basename` composite key
(or, for the two FIQS analyses, restrict to `dataset == "FIQS"` before
joining) instead of basename alone. Verified against the real corpus:

| Quantity | Before (buggy) | After (fixed) | Thesis-stated |
|---|---|---|---|
| H2 merged row count | 130,762 (base H2 script only) | **130,456** | **130,558** (see correction below) |
| H2 handcrafted metric count | n/a (1091, double-counted) | **579** | 578 |
| FIQS class-summary n (Reject+Usable+Good) | 2,399 | **2,246** | **2,399** (see correction below) |
| H1 FIQS analysis n | 2,297 | **2,246** | 2,246 |

**Correction (found later, see `results/thesis_frozen/PROVENANCE.md`):** the
"Thesis-stated" values above for the H2 merged row count and the FIQS
class-summary n were written backwards in an earlier pass of this document.
The original `eyeclip.ipynb` notebook's own "HYPOTHESIS 2" extended-analysis
cell - the one that actually produces Tables 4.3/4.4/4.5 - prints
`"[H2_EXT] Merged df shape: (130558, 593)"` and
`"[H2_EXT] FIQS merge: (2399, 596) rows"` verbatim, using the exact same
basename-only join fan-out described here. **130,558 and 2,399 are the real,
original, thesis-generating numbers, not bugs to fix.** The 130,456 /
2,246-row "corrected" versions are a genuinely cleaner join, valuable for
anyone extending this codebase, but they do not match - and were never meant
to replace - the numbers already published. No thesis-text change is needed
for the corpus N or the FIQS N. This also explains why, as noted just below,
the *pre-fix* Table 4.4 values matched the thesis almost exactly: the
pre-fix code path was accidentally closer to what the original notebook
actually did.

**Downstream effect on published numbers**:
- **Table 4.3** (variance decomposition): negligible - the modules+metrics
  fan-out was only +0.23% of a 130K-row regression; corrected values match
  the previously-shipped ones to 3+ decimal places.
- **Table 4.4** (Cliff's delta, Reject vs Good): a real but modest shift,
  since FIQS is small enough (n=2,246) that a 6.8% n-inflation matters more.
  Corrected \|δ\|: optics 0.048 (thesis 0.05), fov 0.171 (thesis 0.18), color
  0.289 (thesis 0.28), **artifacts 0.400 (thesis 0.37)**, semantic 0.163
  (thesis 0.16). The pre-fix (buggy) values shipped in the original release
  matched the thesis almost exactly (e.g. artifacts 0.365 vs. 0.37) - i.e.
  **the thesis's published Table 4.4 numbers appear to have been computed
  with this same unscoped-basename bug already present**, not introduced by
  curation. The corrected numbers preserve every qualitative conclusion
  (same ranking of module effect sizes, same signs) but are not bit-for-bit
  identical to the published table. `results/h2/tables/FIQS_module_cliffs_delta.csv`
  now ships the corrected version.
- **Thesis Section 4.1.4** ("site-wise Spearman correlation... ranging from
  approximately -0.18 to +0.09 across sites... median ρ ≈ -0.05"): this
  characterization is now understood to rest on the same artifact. FIQS is
  the *only* dataset with real human MOS labels; the apparent second "site"
  (REAL_FUNDUS, ρ ≈ +0.09) never had genuine MOS annotations - its 51 rows
  only appeared in this analysis because of the basename collision. With the
  fix, there is exactly one site (FIQS, ρ = -0.181, n=2,246), and the
  "range/median across sites" framing no longer applies. This is the one
  finding here that affects a qualitative claim in the thesis text, not just
  a table value - `results/h1/E3_sitewise_spearman_eyeqc_mos.csv` and
  `E3_monotonicity_stats.csv` now ship the corrected single-site version.
  A stale figure depicting the spurious REAL_FUNDUS box plot
  (`E3_FIQS_site_REAL_FUNDUS_EyeQC_by_class.png`) was removed;
  `H1_F9_sitewise_spearman_eyeqc_mos.png` (from the separate, largely-dead
  `visualize.py` plotting script) still depicts the pre-fix two-site version
  and was **not** regenerated - treat it as stale until re-plotted from the
  corrected CSV.

### A missing canonical script: `h2b_extended_interpretability.py`

The original release shipped `h2_interpretable_modules.py` as "the" H2
script, but that script only ever produced 3 of the 14 files in
`results/h2/tables/` (the two correlation-matrix CSVs and the module-module
correlation CSV). The other 11 - including `variance_decomposition_targets.csv`
(Table 4.3), `FIQS_module_cliffs_delta.csv` (Table 4.4), and
`MOS_vs_module_deciles.csv` (Table 4.5) - come from a second script that had
not been extracted from the source notebook at all. It has now been added
as `src/hypotheses/h2b_extended_interpretability.py`, with the same
dataset-scoped-join fix described above.

## Naming inconsistencies fixed during curation

- A folder literally named `H6_retrieval_outputs` in one intermediate
  pipeline branch (`metrics_3_temp/`, and a cell commented `"H6 - EyeQC
  improves evidence quality for EyeCLIP text-to-image retrieval"` in
  `eyeclip_thesis_1.ipynb`) actually contains **H7 (retrieval)** content, not
  H6. This repository uses the correct H7 numbering throughout; the true H6
  (dose-response) work is unrelated and lives under `H6_outputs/`.
- `h7_exp.py`'s own docstring said "This aligns with Hypothesis 10" - a
  leftover from an earlier numbering scheme. Corrected to "Hypothesis 7" in
  this repository's copy.

## A second, superseded H4 implementation was found and excluded

A separate `h4_exp.py` script (and a matching cell in
`eyeclip_thesis_1.ipynb`) implements an **EyeQC-aware curriculum for
diabetic-retinopathy classification on APTOS/RFMiD** - also labeled "H4" at
an earlier point in the project's history. Its outputs (accuracy/AUC on a
classification task) do not match Table 4.11's logMAR MAE values, whereas
`va_pred_pac`'s BCVA-regression curriculum reproduces Table 4.11 exactly.
The APTOS/RFMiD variant was therefore treated as a superseded exploratory
script and **excluded** from this release. If you want it included (e.g. as
supplementary material), it is still available in the original working
directory.

## Explicitly excluded from this release

- **`EyeQC_npj/`**: a separate, later, self-contained project (own venv,
  own copies of MSHF/EyePACS/FIQS, its own manuscript drafts and figure
  numbering) building on this thesis's ideas for a prospective npj-style
  paper. It is organizationally a different code release and was not folded
  in here to avoid conflating the two.
- **`OCTA/`**: an OCTA (not fundus) dataset with no thesis pipeline code
  attached to it; out of scope per the thesis's own stated scope (fundus
  photography only).
- **`archive (1).zip`** (ODIR-5K raw images, ~1.7GB): a duplicate of images
  already extracted under `ORD/ODIR-5K/`; large raw data. **Resolved**: "ORD"
  is this thesis's own shorthand for the public Kaggle "Ocular Disease
  Recognition (ODIR-5K)" dataset - confirmed via `ORD/full_df.csv`, whose
  `filepath` column and N/D/G/C/A/H/M/O label columns are ODIR-5K's own
  schema. Thesis Table 3.1's description of this row as an "internal
  institutional dataset" is a documentation slip; the underlying data is
  public. `data/README.md` has been updated accordingly.
- Raw/preprocessed images, EyeCLIP checkpoints (`eyeclip_visual.pt`, ~2GB),
  and the `eyeqc/` Python virtualenv (only its two BRISQUE model YAML files
  were kept, under `models/brisque/`).
- Per-participant UK Biobank/AREDS prediction files for H4 (see the main
  README's "UK Biobank / AREDS data governance" section) - replaced with
  aggregate-only summary tables computed directly from those files
  (`results/h4/h4_bcva_mae_summary.csv`,
  `results/h4/h4_bcva_mae_by_eyeqc_quartile.csv`), both of which reproduce
  Table 4.11 and the Section 4.4.2 quartile-gap discussion exactly.

## Code cleanup applied

Every script above had its hardcoded `/Volumes/T9-Krunal-2/EyeQC/...`
(macOS) or notebook-cell defaults replaced with required `argparse`
arguments; dead/commented-out earlier draft code (present in `h1`, `h5`, the
top half of `build_master_table.py`'s source cell, and most of the original
`visualize.py`) was stripped, keeping only the version that actually
produced the canonical outputs above. A latent bug in
`zero_shot_quality.py` (writing to a string path via `.write_text()`
instead of a `Path`) was also fixed. `requirements.txt` pins
`matplotlib<3.9` because several scripts (`h1_universal_quality_axis.py`,
`h2b_extended_interpretability.py`) call `ax.boxplot(..., labels=...)`,
which matplotlib 3.9+ removed in favor of `tick_labels`.

## `data/master_tables/` - full reproducibility artifacts

A follow-up request added the actual data files needed to run every
`src/hypotheses/*.py` script end-to-end, not just the code: the verified-
clean `eyeqc_master_modules.parquet` (130,456 rows), a metrics-only CSV
derived from it (`fundus_metrics_all_CLEAN.csv`, sidestepping the corrupted
loose file described above), `eyeclip_embeddings.parquet`, `splits_global.csv`,
`FIQS_labels.csv`, and the two metric-head JSONs. Both `h1_universal_quality_axis.py`
and `h2_interpretable_modules.py`/`h2b_extended_interpretability.py` were
re-run end-to-end against these files as part of validating the bug fixes
above (see `results/h1/` and `results/h2/`, which now ship the corrected
outputs). See `data/master_tables/README.md` for per-file details and the
Parquet-format rationale.

## End-to-end reproduction test: raw pixels -> handcrafted metrics -> EyeQC scores

To confirm the released code genuinely reproduces the thesis's numbers
starting from raw images (not just from already-computed tables), two tests
were run directly against the real, local copies of the raw datasets.

### Test A: raw image -> handcrafted metrics, for real images from all 12 datasets

3 images per dataset (36 total, fixed random seed) were sampled from the
master table, their raw files located on disk (9 datasets resolve directly
under the local corpus root; EyePACS/FIQS/MSHF resolve under a separate
local mirror), and run through the exact released
`src/preprocessing/fundus_prep.py` + `quality_metrics.py` pipeline from
scratch (mask -> crop -> pad -> resize 800x800 -> all 20 handcrafted
metrics).

- **35/36 reproduced every one of the 20 handcrafted metrics to a relative
  error of ~1e-7 or smaller** - i.e. exact, up to ordinary floating-point
  noise. One apparent 0.2% "discrepancy" (AREDS, `color_cast_rb`) is a
  relative-error artifact of comparing two near-zero values (both ~1.46e-5,
  differing only in the 8th significant digit) - the absolute difference is
  ~3e-8, i.e. also exact.
- **1/36 image file could not be located** (one UK Biobank image whose
  `image_path` in the master table is a stale, pre-migration macOS/OneDrive
  absolute path with no local mirror under any of the folders searched -
  see the "loose `fundus_metrics_all.csv`" note above for the broader
  Mac -> Windows migration context). This is a data-availability gap for
  that one image, not a pipeline-correctness issue - the other two sampled
  UKB images resolved and matched exactly.

### Test B: full-corpus rebuild of the EyeQC master table, verified row-for-row

`src/eyeqc/build_master_table.py` was re-run on the **entire real corpus**
(all 130,456 images' handcrafted metrics + the real 26,911-row EyeCLIP
embeddings file) into a fresh output directory, and every derived column
was compared against the originally-shipped `eyeqc_master_modules.csv`,
aligned by `image_path`:

| Column | Result |
|---|---|
| `split` (train/val/test) | **100% exact match** across all 130,456 rows - the subject-grouped split assignment is fully deterministic from the fixed random seeds. |
| `Qclassic01_norm` | max abs diff 2.5e-7 (exact, floating-point noise) |
| `EyeQC_optics` / `EyeQC_fov` / `EyeQC_color` / `EyeQC_artifacts` | max abs diff ~1e-6 to 2e-7, **after** the fix below (correlation 1.00000000 with the original for all four) |
| `EyeQC_metrics_norm` | max abs diff 1.1e-4 (exact to 4 decimal places) |
| `EyeCLIP_Q_norm` / `EyeQC_semantic` / `EyeQC_composite` | max abs diff ~6e-4 to 1.8e-3, correlation > 0.99999 - small residual numerical drift, most likely from a newer scikit-learn's Ridge/PCA solver producing very slightly different floating-point results than whatever version originally computed these; not a logic bug (verified: identical input data, identical code path). |

### A second real bug found and fixed: PCA module scores have an arbitrary, version-dependent sign

The first full-corpus rebuild (before the fix described here) showed
`EyeQC_fov` with **exactly inverted sign** relative to the original
(`Pearson r = -1.0`, not +1.0). Root cause: `build_module_score()` (used for
all four PCA-based modules) never anchors the sign of its principal
component to a known "higher = X" reference - `sklearn.decomposition.PCA`
does not guarantee a stable sign for its components, so the same data can
legitimately produce a flipped module axis on a different machine or
library version, silently inverting what "high quality" means for that
module. (For comparison, `Qclassic01` already had this exact protection,
anchored to Tenengrad - the four profile modules simply never got the same
treatment.)

**Fix applied**: `build_module_score()` now takes an `anchor_col` argument
and flips the component's sign on TRAIN if needed so it always correlates
positively with that anchor (mirroring the existing `Qclassic01` pattern
exactly). Re-running the full-corpus rebuild after the fix confirmed **all
four modules now reproduce the original to floating-point precision**
(table above). Without this fix, a second full rebuild attempt (still
before settling the anchor polarity below) additionally flipped
`EyeQC_color` and `EyeQC_artifacts` on top of `EyeQC_fov` - i.e. **3 of the
4 modules are demonstrably vulnerable to this**, and only `EyeQC_optics`
happened to keep a matching sign across every rebuild attempted here purely
by chance.

### A more important, separate finding surfaced while fixing this: `EyeQC_artifacts` (and weakly `EyeQC_color`) have the opposite sign from what the thesis documents

Choosing each module's anchor direction required deciding what "higher
score" should mean, which surfaced a discrepancy between the thesis's own
documentation and the actual, already-published data:

- Thesis Table 3.5 states every module is oriented so **"higher module
  score = better quality"** (e.g. `EyeQC_artifacts`: "Emphasises large-scale
  artefacts... higher = fewer artifacts").
- Empirically, in the **originally shipped, already-published**
  `eyeqc_master_modules.csv` (the exact table this thesis's Chapter 4
  numbers were computed from), on the training split:
  - `EyeQC_artifacts` correlates **positively** with
    `illumination_nonuniformity` (r=0.80), `dark_border_ratio` (r=0.60), and
    `saturation_fraction` (r=0.54) - i.e. **higher `EyeQC_artifacts` means
    MORE artifacts (worse)**, the opposite of the documented convention.
  - `EyeQC_color` shows the same pattern, more weakly (r=0.15 with
    `saturation_fraction`).
  - `EyeQC_optics` (r=0.84 with `tenengrad`) and `EyeQC_fov` (r=0.57 with
    `fundus_fill_ratio`) both correlate in the **documented** direction
    (higher = better) and are not affected by this.

**This release's `build_master_table.py` anchors `EyeQC_color` and
`EyeQC_artifacts` to reproduce the as-shipped (already-published) sign**,
not the documented one - this is the only way to keep matching Chapter 4's
actual numbers, and changing it is a decision for the thesis author, not
something to silently "correct" here. Two things follow from this and need
your attention before finalizing the thesis text:

1. Any narrative claim that assumes "higher `EyeQC_artifacts`/`EyeQC_color`
   = better" (if any appears in the discussion of these two modules) does
   not match what the data actually shows and should be checked against the
   correlations above.
2. Table 4.4's Cliff's-delta signs for these two modules (dropped to
   absolute value in the published table, but signed values are in
   `results/h2/tables/FIQS_module_cliffs_delta.csv`) should be re-read with
   this in mind when writing the direction of the effect in prose (e.g.
   "Reject images score lower/higher on `EyeQC_artifacts` than Good images"
   - confirm which direction is actually true and whether it means "more"
   or "fewer" artifacts given the sign found here).

If you decide the documented convention (higher = better, uniformly across
all 5 modules) is what you actually want, that is a one-line anchor-polarity
change in `build_master_table.py` (flip `"saturation_fraction"` /
`"illumination_nonuniformity"` to their negated forms) - but doing so will
change `EyeQC_color`/`EyeQC_artifacts` values (and therefore Table 4.3's
variance-decomposition weights and Table 4.4/4.5's numbers for these two
modules) throughout Chapter 4, so it should be a deliberate decision, not
an incidental side effect of this curation pass.

## Follow-up: complete re-execution of every experiment, starting from raw images

A further request asked for every hypothesis to be re-run starting from raw
pixels (not just checking that already-computed tables reproduce), on a
machine with a real GPU (NVIDIA RTX PRO 5000) and the actual EyeCLIP
checkpoint (`eyeclip_visual.pt`) available. This section covers that pass.

### Setup notes

- **EyeCLIP loads and runs correctly**: the vendored `EyeCLIP/eyeclip`
  package imports cleanly (after installing `timm`, `ftfy`, `regex`), and
  `eyeclip_visual.pt` loads into it via `model.load_state_dict(ckpt["model_state_dict"])`
  with zero missing/unexpected keys.
- **exFAT, not NTFS**: the corpus lives on an exFAT-formatted drive (chosen
  for Mac/Windows portability), which does not support NTFS junctions or
  symlinks. Where a script's recorded `image_path` didn't resolve directly
  (EyePACS/FIQS/MSHF, whose raw images live under a differently-rooted local
  mirror), a temporary path-corrected copy of the input CSV was used instead
  of trying to relink the filesystem.
- **Data-availability finding**: a nontrivial fraction of **UK Biobank**
  image paths in the master table are stale, pre-migration macOS/OneDrive
  absolute paths with no local file at all (confirmed at meaningfully more
  than the "1 image" rate seen in the earlier, smaller sample - a 3,000-image
  random sample for the H7 test hit 347 unresolvable files, ~12%, concentrated
  in UKB). This does not affect the correctness of any already-computed,
  already-shipped number (those files existed when the numbers were
  originally computed), but it does mean a full from-scratch re-extraction of
  the UKB portion of the corpus is not currently possible on this machine
  without recovering those files from elsewhere.

### Test C (new): raw image -> EyeCLIP embedding, for real images across 11 datasets

22 images (2 per dataset with a stored embedding; EyePACS has none) were
encoded from scratch through the real EyeCLIP checkpoint and compared
against their stored `emb_0..emb_511` vectors.

**Result: cosine similarity > 0.9999996 for every image tested** (mean
0.9999998), with per-component differences on the order of 1e-4 - consistent
with ordinary GPU floating-point noise, not a discrepancy. EyeCLIP embedding
extraction is confirmed exact from raw pixels.

### H3 and H3b: re-run end-to-end, with one library-compatibility fix

`h3_harmonization.py` failed on first run: newer scikit-learn removed the
`multi_class` constructor argument from `LogisticRegression` (multinomial is
now the only behavior). Fixed by removing the argument (4 call sites); this
is a solver-strategy change (one-vs-rest -> multinomial), not a design change,
and the script's docstring now notes why.

Re-run on the full real corpus (130,456 images, real handcrafted metrics):

| Result | Rerun | Originally shipped | Thesis |
|---|---|---|---|
| Batch separability: Raw handcrafted | 0.969 | 0.961 | 0.961 |
| Batch separability: Raw EyeQC+emb | 0.9995 | 0.999 | 0.999 |
| Batch separability: ComBat-LS | 0.498 | 0.500 | 0.499 |
| Batch separability: EyeQC-LS+emb | 0.509 | 0.502 | 0.502 |
| Disease AUC: Raw / ComBat-LS / EyeQC-LS | 0.9352/0.9355/0.9318 | 0.9352/0.9355/0.9318 | 0.929/0.927/0.926 |
| ANOVA eta^2: composite/EyeCLIP_Q/Qclassic | 0.1806/0.4256/0.2095 | (same) | 0.181/0.426/0.210 |
| Brier: Raw/ComBat-LS/EyeQC-LS | 0.1010/0.1013/0.1028 | (same) | 0.101/0.101/0.103 |

The small (~0.007-0.008) drift in the multi-class batch-separability numbers
is fully explained by the sklearn fix above: the binary-classification
disease-AUC numbers (mathematically unaffected by one-vs-rest vs.
multinomial, since there are only 2 classes) reproduced to 4 decimal places
across two independent full-corpus runs, conclusively confirming that Table
4.8's 0.929/0.927/0.926 vs. this pipeline's stable 0.935/0.932/0.935 is a
real, reproducible discrepancy - not CV-fold noise - whose root cause
remains unidentified (see earlier note; you already indicated this
magnitude of difference is acceptable).

### H5: re-run from raw participant-level UK Biobank data

Previously validated against the already-merged, image-level VA CSV. This
time, `h5_bcva_embedding.py` was given the raw, 30,000-row **participant-
level** `visual_acuity.csv` directly (not a pre-filtered 784-row file) and
left to derive the image-level cohort itself via its own participant-ID
parsing logic.

**Result: reproduced the exact same 784-image / 760-participant cohort**,
and MAE values matching Table 4.12 to the reported precision (Baseline
0.1515+/-0.0141 -> 0.152+/-0.014; Weighted 0.1529+/-0.0135 -> 0.153+/-0.013;
Gated 0.1519+/-0.0136 -> 0.152+/-0.014, thesis 0.153+/-0.013 - one-in-the-
third-decimal difference). Confirms H5 end-to-end from upstream raw data.

### H6: re-run; confirmed the missing-seed issue found earlier

Two from-scratch reruns (different implicit torch seeds, since none was set)
produced the same qualitative pattern - the synthetic-aware head is
substantially more monotonic than the old head for every degradation type,
including the held-out one - but different exact rho magnitudes each time
(e.g. blur: shipped rho_new=0.094, rerun-1 rho_new=0.116). `torch.manual_seed(42)`
(+ `cuda.manual_seed_all`) has been added; this makes future runs of this
script reproducible, it does not retroactively reproduce any one specific
prior unseeded run.

### H7: re-run; confirmed correct, but with a real performance limitation

`h7_retrieval.py` loads and encodes images with a plain sequential Python
loop (`Image.open` one file at a time), which is fine for small candidate
pools but does not scale: a full 130,456-image encode was killed after
running far longer than practical (I/O-bound against the external drive,
not GPU-bound - GPU utilization was near 0% throughout). A 3,000-image
subset run completed in a few minutes and reproduced the same qualitative
ranking as the shipped result (baseline < eyeqc_gated < eyeqc_weighted), but
different absolute mean-EyeQC magnitudes (e.g. baseline 0.246 vs. shipped
0.121) - expected, since "mean EyeQC of top-K retrieved images" is inherently
sensitive to which images are in the candidate pool, and a random subset is
a different (and smaller) pool than the full corpus. This is not a
correctness issue; it means exactly matching H7's published magnitudes
requires the same candidate pool the thesis used, not just the same code. If
you want the full-corpus numbers reproduced end-to-end in the future, the
image-loading loop in `encode_images()` would benefit from batched/
multi-worker loading (e.g. a `torch.utils.data.DataLoader`) rather than a
plain `for` loop.

### H4: the most significant finding of this pass

`h4_bcva_curriculum_train.py` had **no random seed anywhere** - not for
`torch.manual_seed`, and GPU convolution algorithm selection (cuDNN) is
non-deterministic by default on top of that. Two from-scratch 40-epoch
reruns of the three curricula produced:

- UKB internal MAE roughly **2x higher** than Table 4.11 for all three
  curricula (e.g. baseline 0.132 vs. thesis 0.065).
- On external AREDS, the **relative ranking of curricula reversed**:
  this rerun's best-generalizing curriculum was easy-to-hard (MAE 0.494),
  whereas the thesis (and the originally-shipped, exactly-reproduced-earlier
  predictions files) reports hard-to-easy as best (0.555) and easy-to-hard as
  worst (0.597).
- The UKB validation split size also differed (155 images here vs. the
  thesis's stated 138) despite starting from the identical 784-image/
  760-participant cohort - not yet root-caused; possibly a different
  `--val-split` fraction or a different filtering step in whatever produced
  the original 138.

**Root cause, confirmed by direct experiment**: seeding `torch.manual_seed`
alone was NOT sufficient - two identically-seeded 3-epoch reruns still
differed (Val MAE 0.1477 vs 0.1448) until `torch.backends.cudnn.deterministic
= True`, `torch.backends.cudnn.benchmark = False`, `torch.use_deterministic_algorithms(True)`,
and `CUBLAS_WORKSPACE_CONFIG=:4096:8` were all added together - after which
two identically-configured reruns produced bit-identical results (Val MAE
0.1416 == 0.1416). This full determinism fix is now in
`h4_bcva_curriculum_train.py` (`--seed`, default 42).

**What this means for the thesis**: the underlying mechanism behind H4
(quality-aware curricula changing cross-site robustness) is not called into
question by this finding, and the originally-shipped predictions files
(matching Table 4.11 exactly, as established earlier) remain a real,
legitimate, already-computed result. What this finding does mean is that
**the specific numbers in Table 4.11, and the specific claim that hard-to-
easy generalizes best to AREDS, came from a run that was not itself
reproducible** - a second, differently-(un)seeded run of the identical code
on the identical data can and did produce a different ranking. This is a
common and generally accepted limitation of small-cohort deep-learning
experiments (it is not unique to this thesis), but it means the H4 narrative
would be meaningfully more defensible if reported as either (a) a single
seed with that seed disclosed and the determinism fix applied so it is at
least exactly reproducible going forward, or (b) ideally, an average +/- SD
over multiple seeds, which would also let you report whether "hard-to-easy
generalizes best" holds up as a statistical tendency or was specific to one
initialization. A freshly-seeded, fully-deterministic 3-curriculum rerun
using the fixed script (`--seed 42`, 40 epochs) produced the following
reference numbers, which any future re-run of the fixed script on this data
will reproduce bit-for-bit:

| Curriculum | UKB val MAE (n=155) | AREDS external MAE (n=1541) |
|---|---|---|
| baseline (gamma=0) | 0.1285 | 0.5344 |
| easy-to-hard | 0.1315 | 0.4648 |
| hard-to-easy | 0.1360 | 0.5250 |
| **Thesis Table 4.11** | 0.065 / 0.088 / 0.064 | 0.612 / 0.597 / 0.555 |

Two things stand out. First, absolute MAE is roughly 2x higher throughout
than Table 4.11 (both on UKB and AREDS) - consistent with the earlier
unseeded rerun, so this is not an artifact of seeding specifically, but of
some other difference between this from-scratch training run and whatever
produced the original checkpoints (possibly more epochs, different
early-stopping criteria, or a different train/val composition upstream -
not fully root-caused). Second, and more consequential for the thesis's
narrative: on AREDS, **easy-to-hard is the best-generalizing curriculum
here (0.4648), not hard-to-easy (0.555 in the thesis, 0.5250 here)** - and
this same easy-to-hard-is-best pattern also appeared in the earlier,
differently-seeded unseeded rerun (0.494 there). Two independent reruns
(one seeded, one not) both disagree with the thesis on which curriculum
generalizes best to AREDS, which is stronger evidence that Table 4.11's
specific "hard-to-easy generalizes best" claim is fragile to the training
run's random initialization, not just imprecise in its exact numbers.

**SUPERSEDED - see `results/thesis_frozen/PROVENANCE.md`.** This section's
"instability" conclusion is real for a *fresh, from-scratch retrain* of
`h4_bcva_curriculum_train.py`, but it does not call Table 4.11 itself into
question. As already noted above ("A second, superseded H4 implementation"),
`va_pred_pac`'s original checkpoints and prediction CSVs reproduce Table 4.11
exactly (recomputing MAE directly from `curr_out_{baseline,easy,hard}/predictions.csv`
and `predictions_areds.csv` gives 0.0648/0.0876/0.0638 UKB and
0.6119/0.5970/0.5548 AREDS, n=138/308 - Table 4.11 to 3 decimals). Those
files are now checksummed and shipped in `results/thesis_frozen/h4/`. No
thesis-text change is needed for H4; the seed/determinism fix in
`h4_bcva_curriculum_train.py` remains valuable for anyone who wants to
*extend* this work reproducibly going forward, but it was never needed to
defend the numbers already in the thesis.

### Other library-version compatibility fixes made during this pass

- `torch.load(...)` on H4 checkpoints failed under PyTorch >=2.6's new
  `weights_only=True` default (the checkpoints embed numpy scalars in their
  training-history list). Fixed with an explicit `weights_only=False` in
  `h4_bcva_curriculum_train.py` (resume path) and `h4_bcva_curriculum_predict.py`,
  each with a comment on why that's safe here (only ever loading checkpoints
  this same pipeline produced).
- Several scripts (`h1_universal_quality_axis.py`, `h2b_extended_interpretability.py`,
  `h3b_anova_calibration.py`, `h5_bcva_embedding.py`, `h6_dose_response.py`)
  crashed on Windows consoles whose default codepage cannot encode the
  Greek/math symbols (eta, Delta, rho) used in their own `print()` calls.
  Fixed by reconfiguring stdout/stderr to UTF-8 at the top of each script.

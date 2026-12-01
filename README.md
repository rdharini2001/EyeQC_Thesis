<h1 align="center">EyeQC: An Explainable, Batch-Aware Vision Language Framework for Ophthalmic Image Quality Assessment and Downstream Analysis</h1>

<p align="center">
  <a href="https://github.com/rdharini2001/EyeQC_release"><img alt="Interactive tool" src="https://img.shields.io/badge/EyeQC-Interactive%20Tool-f59e0b?style=for-the-badge&logo=github&logoColor=white"></a>
  <a href="#reproducing-chapter-4"><img alt="Reproduce" src="https://img.shields.io/badge/Reproduce-Chapter%204-0ea5a4?style=for-the-badge"></a>
  <a href="#citation"><img alt="Georgia Tech M.S. thesis" src="https://img.shields.io/badge/Georgia%20Tech-M.S.%20Thesis%202025-b3a369?style=for-the-badge"></a>
</p>

<p align="center">
  <img alt="python" src="https://img.shields.io/badge/python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ee4c2c?style=flat-square&logo=pytorch&logoColor=white">
  <img alt="encoder" src="https://img.shields.io/badge/encoder-EyeCLIP-6366f1?style=flat-square">
  <img alt="hypotheses" src="https://img.shields.io/badge/hypotheses-7-f59e0b?style=flat-square">
  <img alt="cohorts" src="https://img.shields.io/badge/fundus%20cohorts-12-0ea5a4?style=flat-square">
  <img alt="photographs" src="https://img.shields.io/badge/photographs-130%2C456-ef4444?style=flat-square">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-14304d?style=flat-square">
</p>

<p align="center">
  <img src="assets/overview.png" width="96%" alt="Overview of the EyeQC framework: 12 fundus cohorts, the EyeQC architecture with four quality axes and five interpretable modules, and the downstream tasks of harmonization, visual acuity prediction and retrieval">
</p>

Deep learning methods have improved the analysis of color fundus photographs for retinal disease screening and risk assessment. Their performance, however, can vary with image quality and differences in acquisition across clinical settings. This repository holds the analysis code and derived results of the M.S. thesis by Dharini Raghavan (Georgia Institute of Technology, December 2025), which asks:

> How can fundus image quality and batch structure be represented, measured, and exploited in a principled, task-agnostic way to make retinal AI more robust, fair, and interpretable?

EyeQC is built on top of a retinal vision-language encoder, EyeCLIP, and is coupled with a compact library of mathematically defined, interpretable quality metrics that capture illumination, contrast, sharpness, texture, field of view, colour cast and artifacts. It was evaluated on a collection of fundus photographs from 12 datasets. The code and results are organized around the seven hypotheses of Chapter 4.

Looking for the interactive tool? See [**EyeQC_release**](https://github.com/rdharini2001/EyeQC_release), which turns the same quality concepts into a calibrated PASS, REVIEW or FAIL triage with defect-specific maps.

## What EyeQC does

EyeQC measures fundus image quality using interpretable image characteristics together with information from EyeCLIP. The resulting scores and quality domains can be examined across cohorts and reused in later image analysis.

1. **Promptable, metric-aligned quality scoring.** EyeCLIP is used in a fundus-focused regime with a family of quality-related text prompts, such as "good-quality macula-centered fundus photograph" or "ungradable fundus photograph with media opacity". The similarity between an image and these prompts gives continuous quality dimensions that apply across cohorts without re-engineering label spaces.
2. **A composite quality axis and five modules.** Four scalar axes combine the handcrafted metrics and the EyeCLIP response (a classical axis, an EyeCLIP axis, a metric-head axis and the EyeQC composite). Five profile modules (optics, field of view, colour, artifacts and semantic) break the score into factors that can be compared with specific image measurements.
3. **Batch-aware harmonization.** The joint EyeCLIP and EyeQC representation is treated as a shared embedding space in which both disease patterns and technical factors are visible. EyeQC-LS, a quality-aware location-scale harmonization, reduces between-site variation while preserving the disease signal.
4. **Quality-aware downstream use.** EyeQC scores drive training curricula for visual acuity prediction, and they re-rank EyeCLIP retrieval so that retrieved exemplars are both relevant and of consistently higher image quality.

## Hypotheses and results

| | Hypothesis | Headline result | Code |
|---|---|---|---|
| **H1** | A single EyeQC axis tracks quality across 12 heterogeneous datasets | Reject-versus-rest AUC 0.99 against 0.92 for the best classical metric (Tenengrad); 0.80 against 0.64 on borderline images; EyeQC ahead of every baseline in all 12 datasets | `h1_universal_quality_axis.py` |
| **H2** | The modules are interpretable quality factors | Each module correlates most strongly with its expected metric family, and the associations are stable across cohorts (median cross-dataset \|rho\| about 0.90 for optics and 0.97 for colour) | `h2_interpretable_modules.py`, `h2b_extended_interpretability.py` |
| **H3** | EyeQC-guided harmonization reduces batch effects without erasing disease signal | Site-ID AUC falls from 0.999 to 0.502, matching ComBat-LS on handcrafted metrics (0.499); referable-DR AUC on APTOS and its calibration are unchanged | `h3_harmonization.py`, `h3b_anova_calibration.py` |
| **H4** | EyeQC-aware curricula improve BCVA robustness | Hard-to-easy lowers the external AREDS error from 0.612 to 0.555 logMAR, about 9%, with internal error unchanged (0.064 against 0.065) | `h4_bcva_curriculum_*.py` |
| **H5** | EyeQC-guided models are robust in embedding space | Weighted and gated models match the baseline (MAE about 0.15 logMAR); the differences are small | `h5_bcva_embedding.py` |
| **H6** | A synthetic-degradation-aware head tracks severity more monotonically | Mean \|rho\| rises from 0.025 to 0.120, including for the held-out illumination degradation | `h6_dose_response.py` |
| **H7** | EyeQC-aware retrieval improves the quality of retrieved evidence | Mean EyeQC of the top-K images rises from 0.12 to 0.39 (weighted) and 0.30 (gated), without retraining the backbone | `h7_retrieval.py` |

<p align="center">
  <img src="assets/results_at_a_glance.png" width="96%" alt="Headline result of each hypothesis: AUC of quality metrics, site-ID AUC before and after harmonization, BCVA error of the three curricula, BCVA error under embedding stress, dose-response by degradation type and the quality of retrieved evidence">
</p>

The figure is drawn from the CSV tables in `results/` by `scripts/make_readme_figures.py`.

### How to read these results

- The H1 labels come from a handcrafted composite, so they test agreement with a classical reference rather than with clinicians. Against the human quality scores of FIQS the association was modest, because the three-level labels and a continuous score express different aspects of quality.
- H4 is a single training run on a small cohort. Retraining from scratch with the seeded script gives a different ordering of the curricula on AREDS, so the comparison should be treated as exploratory. [`docs/reproducibility.md`](docs/reproducibility.md) has the numbers.
- In H5 the quality-aware models behave as mild regularizers. They do not harm performance, but the gains are numerically small.
- The thesis reports referable-DR AUCs of 0.929, 0.927 and 0.926 in Table 4.8. Every surviving output and two fresh reruns give about 0.935, 0.935 and 0.932; the conclusion is the same, and the difference is listed with the other known differences in the reproducibility notes.

## Repository layout

```
src/
  preprocessing/     fundus mask, crop and padding, and the handcrafted quality metrics (Sections 3.2-3.3)
  eyeqc/             master table builder, zero-shot EyeCLIP scoring, NIQE and BRISQUE baselines
  hypotheses/        one script, or a pair of scripts, for each of H1 to H7
  utils/             manifest and path helpers
scripts/             figure script for this README
models/brisque/      pretrained BRISQUE files (OpenCV-contrib LIVE model)
results/             derived tables and figures behind Chapter 4, by hypothesis (h1/ to h7/),
                     quality_axis_construction/ for the corpus-level figures (Figures 3.2-3.4),
                     and thesis_frozen/ for checksummed copies of the original outputs
data/                dataset access notes and the schema of the master tables
docs/                reproducibility notes
assets/              figures used in this README
```

## Reproducing Chapter 4

```bash
git clone https://github.com/rdharini2001/EyeQC_Thesis.git
cd EyeQC_Thesis
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The hypothesis scripts read the master tables described in [`data/master_tables/README.md`](data/master_tables/README.md). Rebuild them from raw images with the pipeline below, or request the archived copies if you have access to the datasets. Each script is a standalone command-line program, and `--help` lists its options:

```bash
python src/hypotheses/h1_universal_quality_axis.py \
    --master-csv data/master_tables/eyeqc_master_modules.csv.gz \
    --fiqs-csv data/master_tables/FIQS_labels.csv \
    --out-csv-dir results/h1 --out-fig-dir results/h1/figures

python src/hypotheses/h2_interpretable_modules.py \
    --modules_csv data/master_tables/eyeqc_master_modules.csv.gz \
    --metrics_csv data/master_tables/fundus_metrics_all_CLEAN.csv \
    --outdir results/h2
```

### Rebuilding from raw images

1. **Handcrafted metrics.** `src/preprocessing/extract_metrics.py` preprocesses every image under your dataset root and writes `fundus_metrics_all.csv`.
2. **EyeCLIP embeddings.** Encode every image with EyeCLIP. `src/utils/prepare_eyeclip_manifest.py` builds the manifest that EyeCLIP expects.
3. **Master table.** `src/eyeqc/build_master_table.py --metrics-csv ... --emb-csv ...` writes `eyeqc_master_modules.csv` with the scalar axes and profile modules (Sections 3.4 and 3.5).
4. **Hypotheses.** Run the script for each hypothesis against the master table.

### EyeCLIP

EyeCLIP ([Michi-3000/EyeCLIP](https://github.com/Michi-3000/EyeCLIP)) is a third-party model and is not included. Install it separately; `h7_retrieval.py` and `zero_shot_quality.py` import it directly:

```bash
git clone https://github.com/Michi-3000/EyeCLIP.git
pip install -e EyeCLIP
```

### Verification

Every table in `results/thesis_frozen/` has a `PROVENANCE.md` entry recording which file was compared with the printed thesis table, and a checksum in `SHA256SUMS.txt`. Sampled images from all 12 datasets reproduced their handcrafted metrics from raw pixels, the master table builder reproduced the scores of all 130,456 images to within small numerical differences, and EyeCLIP embeddings were reproduced to a cosine similarity above 0.9999996. [`docs/reproducibility.md`](docs/reproducibility.md) describes these checks and the few places where a value differs from the thesis.

## What is and is not included

**Included:** all analysis code, every small CSV, JSON and figure behind Chapter 4, the checksummed originals in `results/thesis_frozen/`, the BRISQUE model files, and the schema of every table the pipeline reads.

**Not included:**

- Fundus images. Several source datasets (UK Biobank, AREDS, EyePACS, FIQS and MSHF) are access-controlled and cannot be redistributed.
- The bulk master tables, which are several hundred megabytes and contain pseudonymous participant filenames from UK Biobank and AREDS.
- The per-participant H4 prediction files, which join participant identifiers to clinical outcomes. Only participant-free summaries are published in `results/h4/`.
- EyeCLIP weights.

If you hold the appropriate dataset access and need the archived tables for verification, contact the author.

## Data governance

Any file that links UK Biobank or AREDS participant identifiers to a clinical outcome, such as a merged EyeQC and visual acuity table or a per-image prediction file, has to stay inside your approved research environment. Never commit or publish it. The same applies to any per-image file generated for another restricted-access cohort. Aggregate summaries without participant identifiers, as in `results/h4/`, are safe to share.

## Citation

If you use this code, please cite the thesis:

```bibtex
@mastersthesis{raghavan2025eyeqc,
  author = {Raghavan, Dharini},
  title  = {{EyeQC}: An Explainable, Batch-Aware Vision Language Framework for
            Ophthalmic Image Quality Assessment and Downstream Analysis},
  school = {Georgia Institute of Technology},
  type   = {M.S. thesis},
  year   = {2025},
  month  = dec
}
```

## Acknowledgments

This work was carried out in the Madabhushi Lab under the supervision of Dr. Anant Madabhushi, with thesis committee members Dr. Omer Inan, Dr. Ghassan AlRegib and Dr. Pamela Bhatti. It relies on the datasets collected and curated by many clinicians, patients and data managers, and on the EyeCLIP encoder.

## License

Released under the [MIT License](LICENSE). The BRISQUE model files in `models/brisque/` are the standard OpenCV-contrib LIVE quality models and remain under OpenCV's own license terms.

# How Much Does Data Leakage Inflate Breast Histopathology Classification?

Code, per-image predictions, and analysis scripts for the article

> M. M. Saleh, W. A. M. Ahmed, and M. A. A. Ahmed, "How Much Does Data Leakage Inflate Breast Histopathology Classification? A Patient-Level Benchmark of CNNs, Vision Transformers, and Pathology Foundation Models on BreakHis," *IEEE Access*, 2026 (accepted for publication; the DOI will be added here once the article is online).

The study trains the same model under four evaluation protocols on the official BreakHis patient-level folds (image-level split, within-patient overlap ablation, test-set model selection, and a clean patient-level protocol) at 200x/400x and 40x/100x, benchmarks a CNN trained from scratch, ResNet-50, EfficientNetV2-B0, ConvNeXt-T, ViT-S/16 and Swin-T (three training seeds each) and four pathology foundation models with linear probes (Phikon, Phikon-v2, UNI, CONCH) under the clean protocol, evaluates nested patient-grouped threshold selection, audits the dataset for duplicate images, and validates the models of all folds externally on BACH. Every number, table, and figure in the article can be regenerated from the files in this repository.

**Key results (clean protocol unless stated):** the image-level split inflated the AUC from 0.948 to 0.993 at 200x/400x (3.8 times the seed-to-seed SD) and by 0.075 at 40x/100x; the pretrained networks and foundation models reached AUCs of 0.933-0.958 with no significant difference after Holm correction; on BACH, the mean AUC over all folds fell to 0.59-0.72 for the trained networks, whereas UNI and CONCH retained 0.84 and 0.89 at the pre-specified scale (all four foundation models reached 0.84-0.93 closer to the training resolution), and recalibrating the operating point on 40 labelled BACH images raised balanced accuracy to 56.5-80.1% but could not recover the lost discrimination; identifier 14-13412 consists of two pixel-identical image sets that cross the official partitions in folds 1, 3, and 5.

## Contents
| Folder | Content |
|---|---|
| `notebooks/breakhis_benchmark_pytorch.ipynb` | Complete experiment pipeline (Google Colab, T4 GPU): data loading, all protocols (P1, P1b, P2, P3), training of all models, Phikon probe, Grad-CAM, BACH external validation. Resumable. |
| `notebooks/breakhis_duplicate_audit.ipynb` | Duplicate and identifier audit (CPU): byte-, pixel- and near-duplicate scan of all 7,909 BreakHis images and pair-by-pair audit of identifier 14-13412. |
| `notebooks/earlier_pipeline_breast_tumor_detection.ipynb` | The first author's earlier Keras pipeline (fold 2, 200x and 400x) that the benchmark re-evaluates; its network is the baseline CNN. |
| `results/runs/` | Per-image validation and test predictions of all 55 runs (one CSV per model x protocol x fold; columns include file name, patient identifier, magnification, subtype, label, probability, threshold). `*_history.csv`: training curves. |
| `results/external/bach_predictions.csv` | Per-image predictions of all models on the 400 BACH images at all four scales. |
| `results/audit/` | Split accounting (image/patient/class counts of every subset, protocol and fold) and the 14-13412 audit (file names, fold assignments, checksums). `content_scan/` holds the output of the duplicate-audit notebook: `audit_summary.json`, all pixel-identical pairs (`duplicates_exact_pixels.csv`), the confirmed near-duplicate pairs with their fold crossings (`duplicates_near.csv`), and the same-name ductal/lobular comparison for 14-13412 (`audit_14-13412_pairs.csv`). |
| `results/config.json`, `results/versions.json` | Hyper-parameters, seeds, timm model identifiers; software versions and GPU. |
| `analysis/analysis.py` | Computes every number in the paper from `results/` (patient-cluster bootstrap that accounts for patients recurring across folds) and writes `numbers.json`. |
| `analysis/verify_stats.py` | Independent re-implementation (sklearn metrics, loop-based bootstrap) used to verify the key estimates, CIs and p-values; output in `verification_bootstrap.csv`. |
| `analysis/tables.py`, `analysis/figures.py` | Regenerate all LaTeX tables and figures from `numbers.json`. |
| `analysis/reconstruct_splits.py` | Rebuilds the exact image membership of every train/validation/test subset from the official `Folds.csv` and `results/runs/`. |
| `analysis/threshold_analysis.py` | Simulation of Youden-threshold estimation from k benign patients and the intraclass correlation of image scores. |
| `notebooks/breakhis_revision_experiments.ipynb` | Additional experiments (Google Colab): two further training seeds, the leakage experiment at 40x/100x, nested threshold selection, the foundation models Phikon-v2, UNI and CONCH, and external validation of every fold's models. |
| `results_revision/` | Per-image predictions and training curves of the 125 additional runs, BACH predictions of every fold and scale, configuration and software versions. |
| `analysis/analysis_revision.py`, `analysis/analysis_revision2.py`, `analysis/nested_fm.py`, `analysis/tables_revision.py` | Analysis, tables and figure of the additional experiments; outputs in `analysis/revision_outputs/`. |
| `analysis/bach_recalibration.py` | Label-light recalibration of the BACH operating point (Table 16). |
| `tools/find_duplicates.py` | Standalone duplicate-screening script for any image dataset (see below). |

## Reproduce the tables and figures from the saved predictions (no GPU, ~2 min)
```bash
pip install numpy pandas scipy scikit-learn matplotlib
export RES=results NUMBERS=numbers.json PER_RUN=per_run_metrics.csv TABLES=tables FIGS=figs OUT=.
python analysis/analysis.py        # -> numbers.json, per_run_metrics.csv
python analysis/tables.py          # -> tables/*.tex (identical to the manuscript tables)
python analysis/figures.py         # -> figs/*.pdf
RES=results NUMBERS=numbers.json OUT_CSV=verification.csv python analysis/verify_stats.py   # independent check (~6 min)
```

## Rebuild the exact splits
Download BreakHis (Kaggle `ambarish/breakhis`), then
```bash
python analysis/reconstruct_splits.py --folds-csv /path/to/Folds.csv --runs results/runs --out splits.csv
```

## Re-run the experiments
Open `notebooks/breakhis_benchmark_pytorch.ipynb` in Google Colab with a GPU runtime and select *Run all*
(about 4-5 GPU hours for the full study; every finished run is saved and skipped on re-run). Seed: 51432.

## Data
BreakHis (Spanhol et al., IEEE TBME 2016) and BACH (Aresta et al., Med. Image Anal. 2019, CC BY-NC-ND 4.0) are not
redistributed here; the notebooks download them from their public sources.

## Citation
If you use this code or data, please cite the article (see `CITATION.cff`):

> M. M. Saleh, W. A. M. Ahmed, and M. A. A. Ahmed, "How Much Does Data Leakage Inflate Breast Histopathology Classification? A Patient-Level Benchmark of CNNs, Vision Transformers, and Pathology Foundation Models on BreakHis," *IEEE Access*, 2026.

## License
Code: MIT License (see `LICENSE`). Predictions and audit files: CC BY 4.0.

## Screening a dataset for duplicate images (`tools/find_duplicates.py`)
A standalone, CPU-only script that finds byte-identical, pixel-identical (re-encoded) and near-identical images
(mean absolute pixel difference <= 2 on a 0-255 scale) and reports pairs that cross a data split or link different
patients:
```bash
python tools/find_duplicates.py --images /path/to/BreaKHis_v1 --splits /path/to/Folds.csv \
       --group "SOB_[BM]_[A-Z]+-(.+)-\d+-\d+\.\w+$" --out duplicates.csv
```
`--splits` also accepts any CSV with columns `name,split`; `--group` takes a regular expression whose first group is
the subject/patient ID in the file name. Requirements: numpy, pandas, pillow.

## Additional experiments
`notebooks/breakhis_revision_experiments.ipynb` adds two training seeds, the leakage experiment at 40x/100x, nested threshold selection and the foundation models Phikon-v2, UNI and CONCH (UNI and CONCH require approved Hugging Face access and an `HF_TOKEN`). Its outputs are in `results_revision/` (the foundation-model embeddings are omitted for size and are regenerated by the notebook).

```bash
RES=results REV=results_revision NUMBERS=analysis/numbers.json OUT_DIR=analysis/revision_outputs python analysis/analysis_revision.py
REV=results_revision RES=results OUT_DIR=analysis/revision_outputs python analysis/analysis_revision2.py   # balanced BACH, 40x/100x reference
```
`analysis/nested_fm.py` runs the nested threshold selection of the foundation-model probes on CPU from the embeddings; `analysis/tables_revision.py` builds the revision tables and figure (paths at the top of the file).

### BACH recalibration (sensitivity analysis, Table 16)
`analysis/bach_recalibration.py` re-estimates the operating point of every BACH model instance on a small labelled calibration subset (20, 40 or 80 images, equal numbers per class, 500 repetitions), either as a Youden threshold or as a single logit offset (prevalence/intercept adjustment), and evaluates the remaining images. It runs on CPU from the saved predictions in `results_revision/external/` and writes `analysis/revision_outputs/bach_recalibration_results.csv`. This analysis was not pre-specified.

```bash
REV=results_revision OUT_DIR=analysis/revision_outputs python analysis/bach_recalibration.py
```

## Contact
Mushtaq Mahyoob Saleh  
Email: mushtaqbme2022@gmail.com

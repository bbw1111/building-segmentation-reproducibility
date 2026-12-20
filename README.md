# Building Segmentation Reproducibility

## 1. Overview

This repository accompanies a controlled study of semantic recovery, independent RGB structural branches, auxiliary supervision, and feature reuse in high-resolution remote-sensing building segmentation. For the WHU test results reported in Table 6, start with [CANONICAL_RESULTS.csv](CANONICAL_RESULTS.csv) and [WHU_21_run_index.csv](WHU_21_run_index.csv).

## 2. Repository Structure

### 2.1 Experimental Notebooks

- [WHU seed 42 experiments](whu_seed42_experiments.ipynb)
- [WHU seed 2026 experiments and baselines](whu_seed2026_and_baselines.ipynb)
- [Edge supervision ablation](edge_supervision_ablation.ipynb)

These notebooks document experimental configurations and earlier stages of the study. Use the final result files in Section 2.3 for the current WHU comparison.

### 2.2 Dataset Splits

The [Inria split protocol](inria_split/README_Inria_Split_Protocol.md) describes source-tile separation between training and validation. The WHU train, validation, and test inventories and their checksums are in the supplementary archive (Online Resource 1).

### 2.3 Final WHU Results and Historical Records

The final comparison covers seven variants, each trained with seeds 42, 123, and 2026. The main segmentation objective is cross-entropy plus per-image Dice averaged across the batch (Dice A). Checkpoints selected by validation Building IoU were evaluated on the same 2,416 WHU test patches using a common FP32 procedure.

- [CANONICAL_RESULTS.csv](CANONICAL_RESULTS.csv) reports three-seed means and sample standard deviations for the seven variants in Table 6.
- [WHU_21_run_index.csv](WHU_21_run_index.csv) lists each model and seed, its checkpoint SHA-256 and test-input fingerprint, and its evaluation record. Record paths are relative to the supplementary archive (Online Resource 1).
- [WHU18 summary](result/whu18/summary.csv) covers the first 18 runs in the final evaluation. The three X1-decoder runs are documented in `X1decoder/summary.csv` inside the supplementary archive (Online Resource 1).

The earlier validation and test tables and the nine-checkpoint WHU summary are historical records. Some earlier configurations used Dice B. The two root-level CSVs above identify the results used for the current Table 6.

## 3. Datasets

The study uses the [WHU Building Dataset](https://gpcv.whu.edu.cn/data/building_dataset.html) and the [Inria Aerial Image Labeling Benchmark](https://project.inria.fr/aerialimagelabeling/). The Inria validation follows a separate single-seed protocol on sampled patches, as described in the manuscript.

## 4. Environment and Evaluation Code

[requirements.txt](requirements.txt) and [ENVIRONMENT.md](ENVIRONMENT.md) document dependencies and environments from the experiment archive. The final WHU test evaluation ran on Kaggle with PyTorch 2.11.0+cu130 and CUDA 13.0. The repository provides the [18-checkpoint evaluator](evaluation/whu18/evaluate_whu18.py), its [manifest](evaluation/whu18/manifest.json), and the [Kaggle notebook](evaluation/whu18/WHU18_Kaggle.ipynb). The X1-decoder evaluator is in the supplementary archive (Online Resource 1).

## 5. Reproducibility Notes

To trace a result in Table 6, select its model and seed in the run index and open the corresponding summary and per-patch record in the supplementary archive (Online Resource 1). To repeat inference, use the checkpoint matching the listed SHA-256 and the test split matching the input fingerprint. Regional metrics use pooled confusion counts. Boundary F1 and BB-IoU are averaged across test patches.

## 6. Data and Code Availability

The supplementary archive (Online Resource 1) `ESM_1.zip` contains all 21 WHU per-patch records and evaluation summaries, evaluation scripts, WHU split inventories, X1-decoder training and checkpoint selection records, and the supporting Inria validation records. Original images and model weights are excluded from the repository and supplementary archive (Online Resource 1).

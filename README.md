# Building Segmentation Reproducibility

## 1. Overview

This repository accompanies a controlled experimental study of semantic recovery, structural branches, auxiliary supervision, and feature reuse in high-resolution remote-sensing building segmentation. It provides experimental notebooks, dataset split documentation, evaluation code, and results for inspection.

For the current manuscript, start with [CANONICAL_RESULTS.csv](CANONICAL_RESULTS.csv), which contains the seven model rows in Table 6, and [WHU_21_run_index.csv](WHU_21_run_index.csv), which identifies the 21 evaluated checkpoints. Earlier notebooks and tables document previous stages of the study.

## 2. Repository Structure

### 2.1 Experimental Notebooks

- `whu_seed42_experiments.ipynb` records WHU experiments with seed 42.
- `whu_seed2026_and_baselines.ipynb` records additional WHU experiments and baseline comparisons.
- `edge_supervision_ablation.ipynb` records auxiliary supervision experiments.
- `inria_legacy_experiments.ipynb` records early Inria experiments. The split documentation in Section 2.2 and the supplementary archive describe the Inria validation reported in the manuscript.

### 2.2 Dataset Split Information

The [inria_split/](inria_split/) directory documents the separation of source tiles between training and validation. It contains [the protocol overview](inria_split/README_Inria_Split_Protocol.md), `split_protocol.txt`, `tile_split_master.txt`, and `tile_patch_mapping_generator.py`. The supplementary archive provides the WHU train, validation, and test file inventories and the corresponding checksums.

### 2.3 Experimental Results

The final WHU comparison covers X0, X0-decoder, X1, X1-decoder, X2-region, X2, and X2-shallow, each trained with seeds 42, 123, and 2026. The main segmentation loss is cross-entropy plus Dice A, computed per image and then averaged across the batch. Checkpoints are selected by validation Building IoU. All 21 selected checkpoints are evaluated on the same 2,416 WHU test patches using a common FP32 inference and evaluation procedure.

- [CANONICAL_RESULTS.csv](CANONICAL_RESULTS.csv) reports the three-seed means and sample standard deviations for Table 6. Metric columns are expressed as percentages.
- [WHU_21_run_index.csv](WHU_21_run_index.csv) identifies each model and seed, the checkpoint SHA-256, the test-input fingerprint, and the corresponding evaluation record. Paths in the index are relative to the supplementary archive.
- [result/whu18/summary.csv](result/whu18/summary.csv) contains the first 18 runs from the final evaluation. The corresponding results for the three X1-decoder runs are in `X1decoder/summary.csv` inside the supplementary archive.

The earlier summaries in `result/independent_test/`, `result/validation/`, and `result/validation_final/`, and the nine-checkpoint WHU summary, document previous analysis stages. Some historical configurations used Dice B. The two root-level CSVs above identify the results used for the current Table 6.

## 3. Datasets

The experiments use the [WHU Building Dataset](https://gpcv.whu.edu.cn/data/building_dataset.html) and the [Inria Aerial Image Labeling Benchmark](https://project.inria.fr/aerialimagelabeling/). The manuscript reports Inria separately as a single-seed, within-dataset validation on sampled patches.

## 4. Environment and Dependencies

`requirements.txt` and `ENVIRONMENT.md` document dependencies and environments from the experiment archive. The final WHU test evaluation ran on Kaggle with PyTorch 2.11.0+cu130 and CUDA 13.0. The [18-checkpoint evaluator](evaluation/whu18/evaluate_whu18.py), its [manifest](evaluation/whu18/manifest.json), and the Kaggle notebook are available in `evaluation/whu18/`. The X1-decoder evaluator is included in the supplementary archive.

## 5. Reproducibility Notes

To trace a Table 6 result, select the model and seed in the run index, then open the referenced summary and per-patch record in the supplementary archive. To repeat inference, use the checkpoint matching the listed SHA-256 and the WHU test split matching the recorded input fingerprint. Regional metrics are calculated from pooled confusion counts. Boundary F1 and BB-IoU are averaged across test patches.

## 6. Data and Code Availability

The supplementary archive, `WHU_DiceA_21运行与Inria_投稿核验版.zip`, includes all 21 WHU per-patch and summary records, evaluation scripts, split inventories, and the X1-decoder training and checkpoint selection records. It also includes the Inria validation metrics and supporting split records. Original images and model weights are excluded from the repository and archive.

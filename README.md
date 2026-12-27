# Skin Lesion Segmentation — ISIC 2016 + 2017

A PyTorch segmentation pipeline that automatically delineates skin lesions in dermoscopy images. It uses a compact U-Net-style network (**1,265,825 parameters**) with a multi-scale dilated bottleneck and boundary-aware skip fusion, trained on a leakage-audited combined ISIC 2016 + 2017 dataset and evaluated on both official test sets.

**Headline result:** **0.852 macro-average Dice** across the official ISIC 2016 (379 images) and ISIC 2017 (600 images) test sets (Protocol A, τ = 0.50).

## Live demo

**[Launch EBSF-Net on Streamlit](https://skin-lesion-segmentation123.streamlit.app/)**

Upload a permitted, de-identified dermoscopic image to generate a lesion mask and overlay. For research and education only; not a diagnostic tool.

---

## Results

### Official test sets — Protocol A (primary)

Predictions are bilinearly upsampled to the original ground-truth resolution, thresholded at τ = 0.50, and scored per image. All values below come from the final combined model (checkpoint = epoch 27).

| Metric | ISIC 2016 (n = 379) | ISIC 2017 (n = 600) | Macro average |
|---|---|---|---|
| **Dice** | **0.8868 ± 0.1279** (95% CI 0.8736–0.8992) | **0.8173 ± 0.1916** (95% CI 0.8017–0.8328) | **0.8521** |
| IoU | 0.8145 | 0.7266 | 0.7705 |
| Accuracy | 0.9423 | 0.9198 | 0.9311 |
| Sensitivity | 0.8837 | 0.8058 | 0.8448 |
| Specificity | 0.9762 | 0.9715 | 0.9739 |
| Precision | 0.9249 | 0.9085 | 0.9167 |
| Pixel AUROC | 0.9836 | 0.9602 | — |
| Pixel AP | 0.9654 | 0.9108 | — |

Pooled pixel-level (micro) Dice across all 979 test images: **0.8500**. Full per-image metrics, threshold sweeps, bootstrap CIs, and manifests are in [`results/official_test_2016/`](results/official_test_2016/), [`results/official_test_2017/`](results/official_test_2017/), and [`results/official_test_combined/`](results/official_test_combined/).

### Validation (combined 284-image pool)

- Best checkpoint: **epoch 27**, validation Dice **0.8648** (256×256, τ = 0.50)
- Validation-selected threshold: **τ\* = 0.35** (combined validation Dice 0.8661)
- Per-dataset validation at τ = 0.50: ISIC 2016 (135) Dice 0.9025 · ISIC 2017 (149) Dice 0.8307

### Validation-gated inference enhancements

8-transform TTA and morphological post-processing (hole filling + largest connected component) were tested on the validation pool and **rejected** by the pre-registered gate (mean Dice gain > 0.005 and paired-bootstrap 95% CI excluding zero):

| Mode | Validation Dice (n = 284) | Δ vs plain | 95% CI of Δ |
|---|---|---|---|
| Plain (selected) | 0.8647 | — | — |
| TTA | 0.8661 | +0.0014 | [−0.0014, +0.0039] |
| Post-processing | 0.8660 | +0.0013 | [−0.0009, +0.0037] |
| TTA + post-processing | 0.8667 | +0.0020 | [−0.0016, +0.0054] |

Reported test numbers therefore use plain inference. Details: [`results/inference_enhancements_validation.json`](results/inference_enhancements_validation.json), [`results/inference_config.json`](results/inference_config.json).

---

## Model

`SkinLesionSegmentationNet` (defined in Section 6 of the notebook):

- **Encoder:** 4 stages of two 3×3 Conv–BN–ReLU blocks, channels 24 → 48 → 96 → 192, each followed by 2× max pooling
- **LMDC Bottleneck:** Lightweight Multi-scale Dilated Convolution at 16×16 — four parallel branches (1×1 projection plus depthwise 3×3 convolutions with dilation r = 1, 2, 4) fused to 384 channels with a residual shortcut
- **Decoder:** 4 stages of bilinear upsampling → **EBSF** skip fusion → dual depthwise-separable convolution. EBSF (Edge-Boundary Spatial Feature Fusion) computes channel-wise average/max pooled spatial attention (7×7 conv + sigmoid) to modulate encoder features before fusion
- **Output:** 1×1 conv + sigmoid → 256×256 lesion probability map

![Learning curves](results/learning_curves.png)

---

## Training

| Setting | Value |
|---|---|
| Input | 256 × 256 RGB, bicubic resize, train-split standardization |
| Augmentation (train split only) | Horizontal/vertical flips (p = 0.5), random 90° rotations (p = 0.5), small affine (±10° rotation, ±5% translation) |
| Loss | 0.5 · BCE + 0.5 · Soft Dice (smoothing 1.0) |
| Optimizer | Adam, lr 1e-3, weight decay 1e-4 |
| Scheduler | ReduceLROnPlateau (factor 0.5, patience 3) on validation Dice |
| Batch size / epochs | 8 / 30 (early stopping disabled; best checkpoint restored) |
| Seed | 42 |
| Checkpoint selection | Best validation Dice (epoch 27) |

Augmentation is applied to the training split only. The full epoch-by-epoch history is in [`results/training_history.csv`](results/training_history.csv).

---

## Dataset and leakage control

ISIC 2016 and ISIC 2017 were released from the same image archive and overlap substantially. Before building the combined pool, all cross-release overlaps are identified and removed:

| Split | Images |
|---|---|
| Combined training pool | **1,712** (763 from ISIC 2016 + 949 from ISIC 2017-only) |
| — ISIC 2017 training images removed (present in ISIC 2016 test) | 305 |
| — ISIC 2017 training images removed (present in ISIC 2016 validation) | 116 |
| — ISIC 2016 training images removed (present in ISIC 2017 validation) | 2 |
| Combined validation pool | **284** (135 ISIC 2016 + 149 ISIC 2017; one shared ID counted once) |
| Official ISIC 2016 test | 379 |
| Official ISIC 2017 test | 600 |

The notebook verifies that both official test sets are completely disjoint from training, validation, and each other (Section 3.5). Neither test set is used for training, model selection, threshold tuning, or the TTA/post-processing decision.

Raw datasets and the trained checkpoint are **not** included in this repository — download the official releases from the [ISIC Archive](https://challenge.isic-archive.com/data/).

---

## Repository structure

```
.
├── skin_lesion_segmentation_final.ipynb   # Full pipeline: EDA, preprocessing, model, training, evaluation
├── results/
│   ├── training_history.csv
│   ├── learning_curves.png
│   ├── threshold_tuning_validation.{csv,png}
│   ├── validation_by_dataset.{csv,json,png}
│   ├── inference_enhancements_validation.{csv,json,png}
│   ├── inference_config.json
│   ├── official_test_2016/          # per_image_metrics, summary_metrics, threshold_sweep,
│   │                                # run_manifest, dice_analysis, qualitative_predictions
│   ├── official_test_2017/
│   └── official_test_combined/      # macro / pooled comparison tables and figure
└── README.md
```

The notebook is organised into 13 sections:

1. Dataset integrity verification (file counts, pairing, dimensions, mask values, duplicates)
2. Exploratory data analysis
3. Preprocessing to 256×256 and the cross-release leakage audit / combined split
4. Architecture justification
5. Dataset and DataLoader construction
6. Model implementation and verification
7. Loss, optimizer, scheduler, and training configuration
8. Training and validation loop
9. Learning-curve export
10. Checkpoint analysis
11. Validation-only threshold tuning and TTA/post-processing gate
12. Official ISIC 2016 / 2017 test evaluation (Protocols A and B, bootstrap CIs)
13. Reporting guide and artifact checklist

The final notebook includes saved cell outputs. Exported evaluation artifacts live in `results/`.

---

## Reproducing

1. Open [`skin_lesion_segmentation_final.ipynb`](skin_lesion_segmentation_final.ipynb) in Jupyter or Google Colab.
2. Download the ISIC 2016 and ISIC 2017 releases from the [ISIC Archive](https://challenge.isic-archive.com/data/) and place them in the project root using the directory names checked in Section 1 (e.g. `ISBI2016_ISIC_Part1_Training_Data/`, `ISIC-2017_Training_Data/`, …). The notebook resolves the project root portably (Colab Drive, local checkout, or `SKIN_PROJECT_ROOT`).
3. Run the cells in order. Preprocessing in Section 3 builds the 256×256 `processed_dataset_256/` cache and the combined split manifest.
4. Training is executed from the control cell in Section 8.7 (`RUN_TRAINING = True`) and takes roughly 30 epochs on a GPU; checkpoints are written to `checkpoints/`.
5. Run Section 11 (validation threshold and inference gate) and Section 12 (official test evaluation) to regenerate everything in `results/`.

Dependencies: `torch`, `torchvision`, `numpy`, `pandas`, `pillow`, `matplotlib`, `tqdm` (all pre-installed in Colab; a local venv works too).

---

## Notes and limitations

- Protocol A scores upsampled predictions at the original annotation resolution; the large resolution gap between ISIC 2016 and ISIC 2017 (up to 4288 × 2848) and differing annotation granularity make ISIC 2017 harder.
- Some images (large ruler/frame artifacts, very small lesions) produce near-zero per-image Dice, which is why per-image dispersion and confidence intervals are reported alongside means.
- τ = 0.50 is the prespecified primary operating point; τ\* = 0.35 is a secondary validation-selected threshold.

## Status

Ongoing research project — manuscript in preparation (not yet published). This repository holds the code and evaluation artifacts for the current experiments.

## Contributions

- **Architecture design:** proposed by the research project team.
- **Implementation, training, and evaluation:** Samveg Jain — implemented the network architecture and training pipeline in PyTorch, extended the data preprocessing from ISIC 2016-only to ISIC 2017 (including the cross-release leakage audit and combined train/validation split), trained the models, and built the evaluation suite (validation-only threshold tuning, validation-gated TTA/post-processing, and official ISIC 2016/2017 test evaluation).

## Maintainer

Samveg Jain

# Advanced Vision Architecture Segmentation and Analysis Pipeline

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python Version">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch Version">
  <img src="https://img.shields.io/badge/CUDA-GPU%20Accelerated-76B900?logo=nvidia&logoColor=white" alt="CUDA Accelerated">
  <img src="https://img.shields.io/badge/HMB%20Helpers-Integrated-2D963D?logo=python&logoColor=white" alt="HMB Helpers">
  <img src="https://img.shields.io/badge/License-Academic%20and%20Non--Commercial-orange" alt="License">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Architectures-UNet%20%7C%20TransUNet%20%7C%20AttentionUNet%20%7C%20VNet-8A2BE2" alt="Supported Architectures">
  <img src="https://img.shields.io/badge/Analysis-Calibration%20%7C%20Robustness%20%7C%20Uncertainty%20%7C%20Cartography-FFD700" alt="Analysis Suite">
</p>

<p align="center">
  <a href="https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/">
    <img src="https://img.shields.io/badge/docs-ReadTheDocs-8ca1af?logo=readthedocs" alt="Documentation">
  </a>
  <a href="https://hossambalaha.github.io/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/">
    <img src="https://img.shields.io/badge/project_site-GitHub_Pages-0f6cbd?logo=github" alt="Project Site">
  </a>
  <a href="https://www.buymeacoffee.com/hossammbalaha">
    <img src="https://img.shields.io/badge/Buy_Me_A_Coffee-say_thanks-FFDD00?logo=buy-me-a-coffee&logoColor=black" alt="Buy Me A Coffee">
  </a>
</p>

<p align="center">
  <a href="https://hossambalaha.github.io/">
    <img src="https://img.shields.io/badge/Author-Hossam%20Magdy%20Balaha-1DA1F2?logo=github" alt="Author">
  </a>
</p>

## Table of Contents

- [Introduction](#introduction)
- [Author Information](#author-information)
- [Documentation](#documentation)
- [Environment Setup](#environment-setup)
- [Dataset Organization](#dataset-organization)
- [Configuration Guide](#configuration-guide)
- [Execution Instructions](#execution-instructions)
- [Outputs and Interpretation](#outputs-and-interpretation)
- [Advanced Features & Architectures](#advanced-features--architectures)
- [The Analysis Suite at a Glance](#the-analysis-suite-at-a-glance)
- [Interpretation & Visualization Features](#interpretation--visualization-features)
- [Execution Timing & Power Consumption Monitoring](#execution-timing--power-consumption-monitoring)
- [Featured Projects](#featured-projects)
- [Support This Work](#support-this-work)
- [License](#license)
- [Change Log](CHANGELOG.md) · [Architecture](ARCHITECTURE.md) · [Commands](Commands.md) · [Attribution](ATTRIBUTION.md) · [Contributing](CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Security](SECURITY.md) · [Disclaimer](DISCLAIMER.md) · [Known Issues](KNOWN-ISSUES.md) · [Updates](UPDATES.md) · [Feature Matrix](FEATURE-MATRIX.md) · [IP Notice](IP_NOTICE.md) · [Citation](CITATION.cff)

---

## Introduction

This repository provides a production-grade PyTorch pipeline for image segmentation built on the U-Net family of
architectures and the analysis tooling of
the [HMB Helpers Package](https://github.com/HossamBalaha/HMB-Helpers-Package).
It is the segmentation sibling of the
[Advanced Vision Architecture Classification and Analysis Pipeline](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline):
the same configuration-driven experiment grid, the same multi-seed statistical protocol, and the same
phase-per-analysis repository design, applied to dense prediction.

The pipeline supports sixteen U-Net family architectures (from the original U-Net through attention-gated,
recurrent-residual, transformer-hybrid, boundary-aware, and V-Net variants), seven segmentation losses, ten modern
optimizers, paired image-mask augmentation, automatic dataset splitting, mixed precision, weight averaging, gradient
accumulation, and a complete per-split evaluation bundle — pixel confusion matrices, per-class Dice/IoU tables,
per-sample detailed predictions, boundary metrics, and exported prediction masks, overlays, and error maps.

The numbered analysis sequence continues after training with seventeen analysis phases built on the exported
artifacts of the experiments: interpretation visualizations, pixel calibration, robustness and perturbation analysis,
representation-learning embeddings, minority-class precision-recall curves, cross-experiment statistics, inference
efficiency profiling, threshold optimization, error stability, ablation decomposition, uncertainty decomposition,
dataset cartography, selective prediction, accuracy-efficiency Pareto fronts, and boundary agreement. The repository
additionally ships the model-zoo and fusion layer for architecture-selection studies as two alternative-approach
scripts. All of these scripts are self-contained: the engines live as functions inside the phase files (no `src/` or
`utils/` directory is needed), and the analysis phases import their shared engines directly from
`Phase1_PyTorchUNetSegmentationPipeline.py`.

**Every phase, every configuration key, and every output artifact is documented in depth on the
[ReadTheDocs documentation](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/)
— one dedicated page per phase, a full configuration reference, and the results & outputs map.** See the
[Change Log](CHANGELOG.md) for the latest changes and [KNOWN-ISSUES.md](KNOWN-ISSUES.md) for the current known
issues and workarounds.

## Author Information

- **Author:** Hossam Magdy Balaha
- **Online CV:** [https://hossambalaha.github.io/](https://hossambalaha.github.io/)

## Documentation

- **ReadTheDocs documentation:**
  [advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/)
  — the guided onboarding path
  ([Getting Started](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/getting-started/)
  guide: environment, dataset layouts, first run, troubleshooting), the
  [Phase Inventory](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/phases/)
  with **one dedicated page per phase** (what it does, when to run it, inputs, outputs, configuration keys), the
  complete [Configuration Reference](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/configuration/)
  (every key of `config.pytorch.yaml` described on a single page), and the
  [Results & Outputs](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/outputs/)
  artifact map. Built with Sphinx, MyST, and the Furo theme from this repository's `docs/` directory;
  `.readthedocs.yaml` wires the build and `docs/requirements.txt` pins the toolchain.
- **Project site on GitHub
  Pages:** [hossambalaha.github.io/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline](https://hossambalaha.github.io/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/)
  — published automatically on every push to `master` that touches `docs/` (see `.github/workflows/gh-pages.yml`).
- **Local documentation build:**

  ```bash
  # Install the pinned documentation toolchain.
  pip install -r docs/requirements.txt

  # Build the ReadTheDocs pages locally into _build/.
  sphinx-build -M html docs _build
  ```

The step-by-step execution sequence is in [Commands.md](Commands.md), the design view is in
[ARCHITECTURE.md](ARCHITECTURE.md), and the curated learning-resource library behind every technique lives on the
[Learning Resources](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/resources/)
documentation page.

## Environment Setup

### 1. Install Python

Navigate to [Python.org](https://www.python.org/downloads/) and download Python 3.10 or newer. **Critical for Windows
Users:** Ensure the checkbox labeled "Add Python to PATH" is selected during installation. **Alternative:**
Download [Anaconda](https://www.anaconda.com/download) for a pre-configured scientific environment.

### 2. Install Required Libraries

Open your Command Prompt (Windows) or Terminal (Mac/Linux) and execute the following commands:

```bash
# Install the core required libraries.
pip install numpy seaborn matplotlib scikit-learn pillow pyyaml tqdm pandas scipy

# Install PyTorch (CPU build shown; GPU users see the note below).
pip install torch torchvision

# Install the optional resource-monitoring sensors used by the model-zoo and
# fusion studies (CPU utilization/RAM via psutil, and GPU power draw via NVML).
pip install psutil nvidia-ml-py

# Install the HMB Helpers Package - the plotting, metric, statistical,
# efficiency-profiling, and U-Net-zoo engine of this pipeline.
# IMPORTANT: this pipeline requires the 0.8.0 (or newer) module layout of the
# package (HMB.LoggingHelper, HMB.SerializationHelper, HMB.PlotsHelper, and
# HMB.StringsHelper replaced the retired HMB.Utils umbrella module); version
# 0.8.0 is published on PyPI, so the constraint below installs it directly
# from the index:
pip install "hmb-helpers[cv,pytorch]>=0.8.0"
```

*(Note: For GPU acceleration, visit the [PyTorch installation page](https://pytorch.org/get-started/locally/) to obtain
the correct CUDA command. A CUDA-enabled GPU is strongly recommended for the U-Net family at 256x256 and above.)*

## Dataset Organization

The pipeline automatically manages dataset partitioning. Manual creation of training, validation, and testing
directories is unnecessary.

Prepare a root directory (e.g., `Dataset`) with paired images and masks. Images and masks share basenames; masks are
single-channel integer label maps where `0` is background and every positive value is one class (masks stored in the
common `0`/`255` PNG convention are remapped automatically):

```text
Dataset/
├── Images/          <-- Images of every sample.
│   ├── img1.jpg
│   └── img2.png
└── Masks/           <-- Masks with the matching basenames.
    ├── img1.png
    └── img2.png
```

Upon execution, the code detects the absence of `train`, `val`, and `test` directories and automatically partitions
the pairs using the ratio and seed configured under the optional `DataSplit` section of `config.pytorch.yaml`
(80% training, 10% validation, 10% testing with seed 1337 by default); the split folders are materialized once
under the sibling `SegSplit/` folder together with a `SplitProvenance.json` that records the ratio, seed, source,
and pair count, so a run whose configuration disagrees with an existing split fails loudly instead of silently
reusing it. If the splits already exist, they are utilized directly — an already-split dataset may also be
supplied as `Dataset/train/Images` + `Dataset/train/Masks`, and so on, and is then read from `DataDir` itself.

The task mode is resolved from the masks: a single positive label trains a binary task on a sigmoid head, and
multiple labels train a multi-class task on a softmax head. The number of classes can also be pinned explicitly with
`NumClasses`.

## Configuration Guide

The pipeline utilizes a YAML configuration file to manage parameters, facilitating reproducible experiments and grid
searches. Create a file named `config.pytorch.yaml` in your working directory:

```yaml
# --- Data and Output Paths ---
DataDir: "/path/to/your/dataset"
OutputDir: "/path/to/your/output"

# --- Experiment Grid ---
ModelName:
  - "UNet"
  - "AttentionUNet"
  - "TransUNet"
Optimizer:
  - "AdamW"
LossFunction:
  - "Dice"
  - "DiceBCE"

# --- Training Hyperparameters ---
ImageSize: 256
BatchSize: 16
LearningRate: 0.0001
NumEpochs: 500
UseAugmentation: true
Device: "cuda"
Patience: 25
Seeds: [ 42, 43, 44, 45, 46 ]
```

The highlights:

- `ModelName`, `Optimizer`, `LossFunction` accept lists — the script automatically iterates through all combinations,
  creating separate output directories for each experiment (`Seg-<Model>-<Optimizer>-<BatchSize>-<Loss>/Seed-<seed>`).
- `BaseChannels`, `Depth`, `UpMode`, `Norm`, `Dropout`, and `InputChannels` shape the architectures through the HMB
  U-Net factory; `NumClasses` pins the class count (leave null to auto-detect from the training masks).
- `UseAmp` / `UseEma` / `AccumulationSteps` toggle the advanced-training machinery (mixed precision, weight averaging,
  simulated larger batches); `UseAugmentation` toggles the paired geometric/photometric augmentation (masks are never
  blended).
- `JudgeBy` selects the checkpoint criterion (`val_dice`, `val_loss`, or `both`); `Seeds` drives the multi-trial
  statistical significance; `DataSplit` controls the automatic split.
- Every analysis phase owns one **optional** YAML section (`Interpretation`, `Calibration`, `Robustness`,
  `MinorityPR`, `ThresholdAnalysis`, `ErrorStability`, `AblationEffect`, `UncertaintyDecomposition`,
  `DatasetCartography`, `SelectivePrediction`, `EfficiencyPareto`, `BoundaryAgreement`, plus the alternative-study
  sections `ModelZoo`, `Fusion`, `Project`, `ResourceMonitoring`, `StatisticalValidation`, `Visualization`) whose keys
  all carry sensible defaults — any section can be omitted entirely.

**The complete reference — every key, its default, and its effect — lives on the
[Configuration Reference](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/configuration/)
documentation page.** Validate your configuration before the first run with `python scripts/VerifyConfig.py`.

## Execution Instructions

### 1. Run the Main Pipeline

```bash
# Execute the main pipeline script.
python Phase1_PyTorchUNetSegmentationPipeline.py
```

*(Ensure your configuration file is named `config.pytorch.yaml` or specify it via `--config YourConfig.yaml`)*

### 2. Monitor Training

The script will print real-time training and validation metrics, automatically save the best model, and generate
visualizations upon completion.

### 3. Result Aggregation (For Multi-Seed Experiments)

```bash
# 1. Collect metrics from all experiment folders into consolidated CSVs.
python Phase2A_CollectIndividualExperimentsResults.py

# 2. Aggregate multi-trial results to compute mean ± standard deviation across seeds.
python Phase2B_CollectMultiTrialsExperimentsResults.py
```

### 4. Execute Advanced Model Analysis (Optional but Recommended)

```bash
# Interpretation visualizations (per-sample sheets and the dataset-wide gallery).
python Phase3A_SegmentationInterpretationVisualizations.py
python Phase3B_AdvancedInterpretationOnDataset.py

# 1. Pixel Calibration Analysis
python Phase4_PixelCalibrationAnalysis.py

# 2. Robustness & Perturbation Analysis
python Phase5_RobustnessPerturbationAnalysis.py

# 3. Representation Learning & Latent Space Analysis
python Phase6_RepresentationLearningEmbeddings.py

# 4. Minority Class Precision-Recall Curves
python Phase7_MinorityClassPrecisionRecallCurves.py

# 5. Cross-Experiment Statistical Analysis (Requires multiple seed folders)
python Phase8_CrossExperimentStatisticalAnalysis.py

# 6. Inference Efficiency Profiling
python Phase9_InferenceEfficiencyProfiling.py

# 7. Threshold Optimization Analysis (per-class probability scales).
python Phase10_ThresholdOptimizationAnalysis.py

# 8. Segmentation Error Stability Analysis (failure and cross-seed stability).
python Phase11_SegmentationErrorStabilityAnalysis.py

# 9. Ablation Effect Decomposition (matched-pair factor effects with bootstrap CIs).
python Phase12_AblationEffectDecomposition.py

# 10. Uncertainty Decomposition (aleatoric vs epistemic across the seed ensemble).
python Phase13_UncertaintyDecompositionAnalysis.py

# 11. Dataset Cartography and Label-Noise Audit (learnability regions + candidates).
python Phase14_DatasetCartographyLabelNoise.py

# 12. Selective Prediction and Risk-Coverage (AURC, E-AURC, coverage targets).
python Phase15_SelectivePredictionRiskCoverage.py

# 13. Accuracy-Efficiency Pareto Front (cross-model trade-off analysis).
python Phase16_AccuracyEfficiencyParetoFront.py

# 14. Boundary Agreement Analysis (boundary F1 sweep, Hausdorff family, region matching).
python Phase17_BoundaryAgreementAnalysis.py

# A1. Model-Zoo Individual Experiments (top-K selection for the fusion study).
python AltPhase1_ModelZooIndividualExperiments.py

# A2. Top-K Fusion Study (six probability-level fusion mechanisms).
python AltPhase2_TopKFusionStudy.py
```

The full step-by-step terminal sequence (environment, dataset, configuration, every phase) is in
[Commands.md](Commands.md); the per-phase behavior — what each phase reads, writes, and needs — is documented on the
[ReadTheDocs phase pages](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/phases/).

## Outputs and Interpretation

The pipeline ships untrained-by-default: it carries no bundled results, and every number it reports comes from the
experiments you run on your own data. A single Phase 1 experiment produces, inside
`Seg-<Model>-<Optimizer>-<BatchSize>-<Loss>/Seed-<seed>/`:

- `BestModelCheckpoint.pth` (the best state dict) and `LastCheckpoint.pth.tar` (the resumable payload).
- `TrainingHistory.json` plus the loss and Dice training-curve figures (`TrainingHistory.pdf/.png`,
  `TrainingHistoryDice.pdf/.png`).
- `MaskClassHistograms.png` — the pixel-class distribution of every split (the class-imbalance record of the labels).
- One folder per split (`Train/`, `Val/`, `Test/`) with:
    - `<Split>EvaluationMetrics.json` — the pixel-level metric block (macro/micro/weighted precision, recall, F1,
      accuracy, specificity, BAC, MCC, Youden's Index, Yule's Q), the per-sample Dice/IoU statistics (mean, median,
      standard deviation), the mean boundary metrics, the per-class table, and the pixel confusion
      matrix.
    - `<Split>DetailedPredictions.csv` — one row per sample: Dice, IoU, precision, recall, F1, pixel accuracy,
      boundary F1, Hausdorff95, surface Dice, and the mean foreground probability.
    - `<Split>PerClassMetrics.csv`, `<Split>CM.csv`, and the `<Split>CM.png` pixel confusion-matrix figure.
    - `Predictions/` — the exported color-coded prediction and ground-truth masks (one fixed palette color per
      class), the raw label-index maps beside them (`*_PredictionIndex.png` / `*_GroundTruthIndex.png`), the
      color-coded overlays, the green/red/blue error maps (TP/FP/FN), and a `ColorLegend.txt` documenting every
      color, bounded by `MaxPredictionExports`.

Each analysis phase then writes its own subfolder (figures, CSV tables, a JSON summary, and a plain-text
`Interpretation.txt` of the findings) next to the analyzed artifacts — the complete map is on the
[Results & Outputs](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/outputs/)
documentation page.

## Advanced Features & Architectures

### Supported Model Architectures

All sixteen architectures are built by the U-Net family factory of the
[HMB Helpers Package](https://github.com/HossamBalaha/HMB-Helpers-Package) and train from scratch on your masks (no
pretrained weights are downloaded):

- `UNet`: The original encoder-decoder with skip connections.
- `DynamicUNet`: Configurable depth, upsampling, normalization, and residual blocks.
- `ResidualUNet`: Residual encoder and decoder blocks for improved gradient flow.
- `AttentionUNet`: Attention gates on the skip connections.
- `MobileUNet`: Depthwise-separable convolutions for lightweight segmentation.
- `SEUNet`: Squeeze-and-Excitation blocks for channel-wise recalibration.
- `ResidualAttentionUNet`: Residual blocks combined with attention gates.
- `MultiResUNet`: Multi-resolution blocks for multi-scale feature extraction.
- `DenseUNet`: Dense connectivity pattern where each layer receives all previous features.
- `R2UNet`: Recurrent residual convolutional blocks.
- `ASPPUNet`: Atrous Spatial Pyramid Pooling in the bottleneck for multi-scale context.
- `TransUNet`: Transformer encoder with a U-Net-style decoder for long-range dependencies.
- `CBAMUNet`: Convolutional Block Attention Module integrated into the U-Net.
- `EfficientUNet`: EfficientNet-based encoder with a lightweight decoder.
- `BoundaryAwareUNet`: Two parallel branches for segmentation and boundary detection.
- `VNet`: The V-Net residual architecture adapted for two-dimensional images.

### Segmentation Losses

- **Pixel-wise:** `CrossEntropy` (the BCEWithLogits baseline on the sigmoid head for binary tasks, the standard
  pixel-wise CrossEntropy on the softmax head for multi-class tasks).
- **Region-based (HMB Helpers):** `Dice`, `DiceBCE`, `Jaccard`, `Tversky`, `Focal`, `GeneralizedDice` — applied on the
  single sigmoid channel for binary tasks and per foreground class channel over one-hot targets for multi-class tasks.

### Advanced Optimizers

- **Standard:** Adam, AdamW, SGD, RMSprop, Adadelta, RAdam.
- **Next-Generation:** `Lion` (EvoLved Sign Momentum), `Prodigy` (auto-tuned learning rate), `ScheduleFreeAdamW`
  (schedule-free optimization), `Sophia` (second-order curvature; implemented in the HMB Helpers to avoid package
  conflicts).

### Paired Augmentation

`UseAugmentation` enables the paired augmentation family: horizontal/vertical flips and 90/180/270-degree rotations
applied identically to the image and the mask (nearest-neighbor semantics — labels are never blended), plus an
optional photometric brightness/contrast jitter of the image only.

## The Analysis Suite at a Glance

The pipeline includes dedicated scripts for comprehensive model evaluation beyond Dice — statistical rigor,
robustness, and deep interpretability for research and production environments. **Each phase has its own dedicated
documentation page** on
[ReadTheDocs](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/phases/):

| Phase                                                                                                                      | Purpose                         | Output highlights                                        |
|----------------------------------------------------------------------------------------------------------------------------|---------------------------------|----------------------------------------------------------|
| [Phase 3A/3B](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/phase-03a/) | Interpretation visualizations   | Five-panel sheets; dataset gallery; error maps           |
| [Phase 4](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/phase-04/)      | Pixel calibration               | Reliability diagrams, ECE, Brier, per-bin Dice           |
| [Phase 5](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/phase-05/)      | Robustness & perturbations      | Degradation curves, severity heatmaps                    |
| [Phase 6](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/phase-06/)      | Representation learning         | Bottleneck t-SNE, cluster quality indices                |
| [Phase 7](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/phase-07/)      | Minority-class precision-recall | Per-class pixel AUPRC with minority highlighting         |
| [Phase 8](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/phase-08/)      | Cross-experiment statistics     | Violin/box figures, paired tests with BH correction      |
| [Phase 9](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/phase-09/)      | Inference efficiency profiling  | Latency, GFLOPs, parameters, memory profiles             |
| [Phase 10](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/phase-10/)     | Threshold optimization          | Per-class scales, bootstrap improvement CIs              |
| [Phase 11](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/phase-11/)     | Error stability                 | Stability classes, pixel confusion pairs, failed samples |
| [Phase 12](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/phase-12/)     | Ablation decomposition          | Matched-pair factor effects, forest plots                |
| [Phase 13](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/phase-13/)     | Uncertainty decomposition       | Aleatoric vs epistemic split, separation test            |
| [Phase 14](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/phase-14/)     | Dataset cartography             | Learnability regions, label-noise candidates             |
| [Phase 15](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/phase-15/)     | Selective prediction            | Risk-coverage curves, AURC/E-AURC, coverage targets      |
| [Phase 16](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/phase-16/)     | Accuracy-efficiency Pareto      | Trade-off fronts, efficiency ratios                      |
| [Phase 17](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/phase-17/)     | Boundary agreement              | Boundary F1 sweep, Hausdorff family, region matching     |
| [Alt 1](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/alt-phase-01/)    | Model-zoo study                 | Fair per-architecture ranking, bootstrap CIs, top-K      |
| [Alt 2](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/alt-phase-02/)    | Top-K fusion                    | Six fusion mechanisms, beats-best-member verdict         |

## Interpretation & Visualization Features

To make segmentation failures spatially legible, the pipeline exports per-sample interpretation artifacts with every
evaluation and through the dedicated interpretation phases:

- **Five-panel sheets (Phase 3A):** the original image, the color-coded ground-truth mask, the predicted mask, the
  blended overlay, and the color-coded error map (green true positives, red false positives, blue false negatives) —
  one sheet per exported sample with its metric block in the title, plus the raw label-index masks.
- **Dataset-wide gallery (Phase 3B):** every exported sample as one row ranked by Dice (failures first), the
  best-vs-worst contrast sheet, and the split's Dice distribution with the exported samples highlighted.
- **Uncertainty panels (Phase 13):** the image, ground truth, ensemble prediction, and epistemic-uncertainty heatmap
  of the most uncertain samples.

Every setting comes from `config.pytorch.yaml` (`TargetSplit`, `Interpretation.MaxSamples`, `MaxImagesPerClass`,
`SpecificCheckpointPath`, `MaxPredictionExports`, `OverlayAlpha`) — see the
[Phase 3A](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/phase-03a/)
and [Phase 3B](https://advanced-vision-architecture-segmentation-and-analysis-pipeline.readthedocs.io/en/latest/phase-03b/)
documentation pages.

## Execution Timing & Power Consumption Monitoring

Every individual model experiment (`AltPhase1`) and every fusion mechanism (`AltPhase2`) is wrapped by a background
resource monitor: it samples CPU utilization and RAM usage through `psutil`, reads the GPU power draw through NVML
(`nvidia-ml-py`, falling back to a torch-utilization estimate against the configured GPU TDP), integrates the power
readings into energy in joules, and estimates the carbon-dioxide footprint from the configured carbon intensity. The
integrated profile lands in `ResourceProfile.json` with per-phase timings; the raw samples land in `ResourceLog.csv`.
Configure everything under `ResourceMonitoring` in `config.pytorch.yaml` and disable globally with
`ResourceMonitoring.Enabled: false`.

## Featured Projects

A curated selection of the author's other pinned repositories — the toolkits and platforms this pipeline's
ecosystem builds on:

- **[HMB Helpers Package](https://github.com/HossamBalaha/HMB-Helpers-Package)**
  ([PyPI](https://pypi.org/project/hmb-helpers/) ·
  [Docs](https://hmb-helpers-package.readthedocs.io/en/latest/)) — well-tested Python utility modules for computer
  vision, deep learning, and text analytics; this pipeline's U-Net zoo, losses, segmentation metrics, plotting,
  statistics, efficiency profiling, and resource monitoring come from it.
-

**[Advanced Vision Architecture Classification and Analysis Pipeline](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Classification-and-Analysis-Pipeline)**
— the classification sibling of this repository: Vision Transformers and other advanced architectures with the same
phase-per-analysis design (XAI battery, calibration, cartography, selective prediction, and the model-zoo/fusion
studies).
-
**[Statistical Inference for AI Experiments, Vol. 1](https://github.com/HossamBalaha/Statistical-Inference-AI-Experiments-Vol1)**
— the companion repository of the author's book *Foundations of Data and Assumption Checking*: production-ready helper
classes and capstone case studies for rigorous ML validation.
-
**[The AI Starter Kit, Vol. 1](https://github.com/HossamBalaha/Machine-Learning-Deep-Learning-Mastery-Volume-1-Foundations-of-Machine-Learning)**
— *From Data to Models with Python*: hands-on machine learning and deep learning foundations in the same
no-shortcuts style.

- **[Praxam](https://github.com/HossamBalaha/Praxam)** — the browser & desktop polyglot IDE: Python first, plus 29+
  languages, with local-first execution, live variable inspection, and collaboration rooms.

## Support This Work

Building and maintaining a production-grade research pipeline — the training grid, the 17-phase analysis suite, the
interpretation battery, and this documentation — takes hundreds of hours. Sponsoring is **entirely optional**: the
pipeline stays free for academic, research, and non-commercial use whether you sponsor or not.

- **[Buy Me A Coffee](https://www.buymeacoffee.com/hossammbalaha)** — the funding badge rides at the top of this
  README and `.github/FUNDING.yml` (GitHub's "Sponsor this project" button).
- **[Sponsor on GitHub](https://github.com/sponsors/HossamBalaha)** — the platform-native sponsorship route.

Other ways to support: star the repository, report issues through the issue tracker (see
[UPDATES.md](UPDATES.md)), or cite the pipeline in your next paper using [CITATION.cff](CITATION.cff).

## License

This project follows an **Academic and Non-Commercial** licensing policy: the software is provided free of charge
for academic, research, and non-commercial purposes, and any commercial use, exploitation, or distribution requires
prior written permission from the copyright holder. The dedicated [LICENSE](LICENSE) file states the full terms, the
[CITATION.cff](CITATION.cff) file provides the machine-readable citation metadata, and the usage caveats are
summarized in the [DISCLAIMER](DISCLAIMER.md); the boundary between what the license gives and what it reserves is
stated in the [IP_NOTICE](IP_NOTICE.md), and the known-issues and workarounds tracker is
[KNOWN-ISSUES.md](KNOWN-ISSUES.md). For commercial licensing inquiries, please contact the author.

---

## Contact

This repository is prepared by `Hossam Magdy Balaha`. For any questions or inquiries, please contact me using the
contact information available on my CV at the following
link: [https://hossambalaha.github.io/](https://hossambalaha.github.io/)

---
*Last Updated: December 2026*

# Commands - Step-by-Step Execution Guide

This file is the copy-pasteable, step-by-step terminal sequence covering the full project lifecycle. Every command
runs from the repository root. The phases are the only scripts of the project (no `src/` or `utils/` directory is
needed), and all settings live in `config.pytorch.yaml` (the single source of truth): the main training grid, the
analysis grids, and the alternative model-zoo and fusion studies all read the same existing configuration keys, and
the `Interpretation` / `Calibration` / `Robustness` / `MinorityPR` / `ThresholdAnalysis` / `ErrorStability` /
`AblationEffect` / `UncertaintyDecomposition` / `DatasetCartography` / `SelectivePrediction` / `EfficiencyPareto` /
`BoundaryAgreement` / `ModelZoo` / `Fusion` / `ResourceMonitoring` / `StatisticalValidation` / `Visualization`
sections only add the genuinely new knobs and optional overrides. Every script below runs with a bare
`python <script>.py` (the optional `--config` flag is the only command-line argument any phase accepts).

## 1. Environment Setup

```bash
# Create and activate a virtual environment.
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Install the core required libraries.
pip install numpy seaborn matplotlib scikit-learn pillow pyyaml tqdm pandas scipy

# Install PyTorch (CPU build shown). GPU users: install the CUDA build instead -
# see https://pytorch.org/get-started/locally/ for the exact command.
pip install torch torchvision

# Install the optional resource-monitoring sensors used by the model-zoo and
# fusion studies (CPU utilization/RAM via psutil, and GPU power draw via NVML).
pip install psutil nvidia-ml-py

# Install the HMB Helpers Package - the U-Net zoo, losses, segmentation metrics,
# plotting, statistics, efficiency-profiling, and resource-monitoring engine of
# this pipeline.
# IMPORTANT: the pipeline requires the 0.8.0 (or newer) module layout of the
# package (HMB.LoggingHelper, HMB.SerializationHelper, HMB.PlotsHelper, and
# HMB.StringsHelper replaced the retired HMB.Utils umbrella module); version
# 0.8.0 is published on PyPI, so the constraint below installs it directly
# from the index:
pip install "hmb-helpers[cv,pytorch]>=0.8.0"
```

## 2. Dataset Preparation

```bash
# Prepare a paired image/mask dataset under DataDir (see config.pytorch.yaml).
#
# Option A (recommended, already split):
#   <DataDir>/train/Images/*.png  +  <DataDir>/train/Masks/*.png
#   <DataDir>/val/Images/*.png    +  <DataDir>/val/Masks/*.png
#   <DataDir>/test/Images/*.png   +  <DataDir>/test/Masks/*.png
#
# Option B (flat pair layout; the pipeline auto-splits it 80/10/10 once):
#   <DataDir>/Images/*.png  +  <DataDir>/Masks/*.png
#
# Masks are single-channel integer label maps (0 = background, one positive
# value per class); masks stored as 0/255 PNGs are remapped automatically.
# Images and masks must share basenames.
```

## 3. Configure the Pipeline

```bash
# Edit the shipped configuration template.
nano config.pytorch.yaml        # Windows: notepad config.pytorch.yaml

# Set at least:
#   DataDir    - your dataset root (Option A or B layout above).
#   OutputDir  - your experiments folder (the pipeline creates the
#                Seg-<Model>-<Optimizer>-<Batch>-<Loss>/Seed-<N> folders
#                under its parent).
#   ModelName  - one or more of the 16 architectures (UNet, DynamicUNet,
#                ResidualUNet, AttentionUNet, MobileUNet, SEUNet,
#                ResidualAttentionUNet, MultiResUNet, DenseUNet, R2UNet,
#                ASPPUNet, TransUNet, CBAMUNet, EfficientUNet,
#                BoundaryAwareUNet, VNet).
#   LossFunction - one or more of CrossEntropy, Dice, DiceBCE, Jaccard,
#                Tversky, Focal, GeneralizedDice.
#   ImageSize  - divisible by 16 (128, 256, 512 are safe).

# Validate the configuration before the first run.
python scripts/VerifyConfig.py
# (The shipped template exits 1 on the two /path/to/ placeholders - that is
#  the designed pre-flight behavior. Fill real paths, then it exits 0.)
```

## 4. Train the Experiment Grid (Phase 1)

```bash
# Run the main training grid: every Model x Optimizer x Loss x Seed combination.
python Phase1_PyTorchUNetSegmentationPipeline.py

# Or point at a specific configuration file.
python Phase1_PyTorchUNetSegmentationPipeline.py --config myconfig.yaml
```

Each experiment lands in `Seg-<Model>-<Optimizer>-<Batch>-<Loss>/Seed-<N>/` with the best checkpoint, the
resumable checkpoint, the training curves, the mask class histograms, `ConfigUsed.yaml`, and the per-split
evaluation bundles (`Train/`, `Val/`, `Test/`: metrics JSON, detailed per-sample predictions, per-class tables,
pixel confusion matrix, and the exported prediction masks/overlays/error maps).

## 5. Aggregate the Results (Phase 2A + 2B)

```bash
# Collect the per-experiment scalar metrics into the split CSVs.
python Phase2A_CollectIndividualExperimentsResults.py

# Aggregate the multi-seed runs into the factor table every analysis phase reads.
python Phase2B_CollectMultiTrialsExperimentsResults.py
# -> RawResults.csv + AggregatedResultsSummary.csv in the results root.
```

## 6. Run the Analysis Suite (Phases 3-17)

```bash
# Interpretation visualizations of the reference experiment.
python Phase3A_SegmentationInterpretationVisualizations.py
python Phase3B_AdvancedInterpretationOnDataset.py

# Pixel calibration (reliability diagrams, ECE, Brier, per-bin Dice).
python Phase4_PixelCalibrationAnalysis.py

# Robustness under the HMB perturbation families.
python Phase5_RobustnessPerturbationAnalysis.py

# Bottleneck embeddings (t-SNE, optional UMAP, cluster quality).
python Phase6_RepresentationLearningEmbeddings.py

# Minority-class pixel precision-recall curves.
python Phase7_MinorityClassPrecisionRecallCurves.py

# Cross-experiment statistics (bootstrap CIs, paired tests, BH correction).
python Phase8_CrossExperimentStatisticalAnalysis.py

# Inference efficiency profiling of every configured architecture.
python Phase9_InferenceEfficiencyProfiling.py

# Per-class probability-scale tuning with bootstrap improvement CIs.
python Phase10_ThresholdOptimizationAnalysis.py

# Cross-seed failure stability (stability classes, pixel confusion pairs).
python Phase11_SegmentationErrorStabilityAnalysis.py

# Ablation effect decomposition of the experiment grid.
python Phase12_AblationEffectDecomposition.py

# Pixel-level aleatoric/epistemic uncertainty decomposition (needs >= 2 seeds).
python Phase13_UncertaintyDecompositionAnalysis.py

# Dataset cartography and the label-noise audit.
python Phase14_DatasetCartographyLabelNoise.py

# Selective prediction (risk-coverage, AURC/E-AURC, coverage targets).
python Phase15_SelectivePredictionRiskCoverage.py

# Accuracy-efficiency Pareto fronts (run Phase 9 first for the shared table).
python Phase16_AccuracyEfficiencyParetoFront.py

# Boundary agreement (boundary F1 sweep, Hausdorff family, region matching).
python Phase17_BoundaryAgreementAnalysis.py
```

The analysis phases resolve the reference experiment from `RawResults.csv` (best row of the configured
`TargetSplit` under the configured `StatMetric`); the ensemble phases (11, 13, 14, 15) need at least two seed runs
of that experiment, and the per-seed phases (3A/3B, 4, 5, 6, 7, 10, 17) process every seed folder of it.

## 7. Run the Alternative Studies (AltPhase1 + AltPhase2)

```bash
# The model-zoo study: every configured architecture as its own complete
# experiment under the identical shared protocol (same split, same optimizer,
# same loss, same seed, same hyperparameters), ranked with bootstrap CIs and
# exported for the fusion study.
python AltPhase1_ModelZooIndividualExperiments.py
# -> UNet-ModelZoo_<Timestamp>/ with one UNet-<Model>/ bundle per architecture,
#    ModelZooRanking.csv/.png, TopKSelection.json, ZooSummary.json.

# The top-K fusion study: probability-level fusion of the zoo's top-K members.
# Six mechanisms, every one fit on the members' Val probabilities and evaluated
# on the held-out Test probabilities, with the pairwise comparisons against
# the best individual member.
python AltPhase2_TopKFusionStudy.py
# -> UNet-ModelZoo-Fusion_<Timestamp>/ with one Fusion-<Mechanism>/ bundle per
#    mechanism plus the comparison artifacts.
```

Both studies write their resource profiles (`ResourceProfile.json` + `ResourceLog.csv`) per model/mechanism;
configure the sampler under `ResourceMonitoring` and disable it globally with `ResourceMonitoring.Enabled: false`.

## 8. Verify and Package

```bash
# Syntax-check every phase script.
python -m compileall -q .

# Validate the configuration contract.
python scripts/VerifyConfig.py

# Validate the repository governance surface (required files, YAML, no placeholders).
python .github/scripts/CheckRepo.py

# Run the lint-warning ratchet (pyflakes against .lint-warning-budget).
python tools/RunLintBudget.py

# Build the release ZIP (excludes caches, IDE folders, and run artifacts).
python tools/PackageRelease.py
```

## 9. Build the Documentation Locally

```bash
# Install the pinned documentation toolchain.
pip install -r docs/requirements.txt

# Build the ReadTheDocs pages locally into _build/.
sphinx-build -M html docs _build
```

## 10. Resume and Housekeeping

```bash
# Resume an interrupted experiment: set ResumeFromCheckpoint: true in
# config.pytorch.yaml - Phase 1 continues from LastCheckpoint.pth.tar with the
# optimizer state, the history, and the best score restored.

# The automatic split materializes train/val/test folders under DataDir once
# (the pairs are copied); delete them to force a fresh split with a new
# DataSplit.Seed.

# Every phase is idempotent over its output folders: re-running a phase
# replaces its previous artifacts.
```

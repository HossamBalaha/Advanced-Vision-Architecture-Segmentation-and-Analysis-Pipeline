# Advanced Vision Architecture Segmentation and Analysis Pipeline - Architecture

This document maps the architecture of the Advanced Vision Architecture Segmentation and Analysis Pipeline:
the design principles every phase follows, the inventory of the phase scripts, the artifact flow between them,
the configuration model, and the repository file layout. The execution sequence itself lives in `Commands.md`,
and the per-phase behavior details live on the ReadTheDocs phase pages (one dedicated page per phase) with
`README.md` as the entry inventory.

## Design Principles

1. **One phase, one standalone script.** The pipeline is a flat sequence of numbered phase scripts
   (`Phase<N>_<Name>.py`) plus two alternative studies (`AltPhase1_...py`, `AltPhase2_...py`). There is no shared
   `src/` package: every phase is self-contained and runs directly with `python <Phase>.py`.
2. **A single configuration source.** Every phase reads the same `config.pytorch.yaml` through the single optional
   `--config` argument (its default). Training keys live at the top level; every analysis phase owns one optional
   yaml section whose keys all carry sensible defaults, so any section can be omitted entirely.
3. **Chaining through experiment artifacts.** Later phases never guess their inputs: the training grid writes the
   experiment folders, the aggregation pair builds `RawResults.csv`, and every analysis phase resolves its
   reference experiment from `RawResults.csv` before touching the per-seed prediction tables or checkpoints.
4. **One frozen engine, imported - not forked.** `Phase1_PyTorchUNetSegmentationPipeline.py` owns the shared
   engines (the model factory over the HMB U-Net zoo, the paired dataset, the data pipeline, the loss registry,
   the logits-to-probability contract, the per-sample metric block, the overlay/error-map renderers, and the
   evaluation exporter). The model-based analysis phases import these functions directly; nothing is duplicated,
   so a contract change lands in exactly one file.
5. **Shared helpers over re-implementation.** Plotting, statistics, segmentation metrics, boundary metrics,
   efficiency profiling, resource monitoring, and image perturbations go through the HMB helpers (`HMB.PlotsHelper`,
   `HMB.StatisticalAnalysisHelper`, `HMB.ImageSegmentationMetrics`,
   `HMB.PyTorchModelMemoryProfiler`, `HMB.ResourceMonitorHelper`, `HMB.ImagesHelper`) with local fallbacks
   whenever a helper returns an invalid measurement (see Phase9/Phase16) - and with local recomputation where a
   helper's encoding is unsuitable for storage (the TP/FP/FN/TN aggregate counters, recomputed in Phase1 because
   the HMB helper returns them through `str()`).
6. **Label-safe data handling.** Masks are resized with nearest-neighbor interpolation only, the `0/255` PNG
   convention is remapped to `0/1` on load, wide-integer masks are read natively, and the paired augmentation
   never blends labels. The class list is auto-detected from the training masks (or pinned with `NumClasses`),
   the task mode (binary sigmoid head vs multi-class softmax head) follows from it, and the resolved
   `ClassNames`/`ClassLabels`/`TaskMode` are recorded inside every exported metrics JSON so the analysis phases
   rebuild the exact evaluation context.
7. **Code style.** `camelCase` variables, `CamelCase` functions/classes/dictionary keys, double-quoted strings,
   parenthesized `if` statements, and a comment ending with a period above every logical statement.

## Phase Inventory

| Phase | File                                                  | Role                                                                                                                                        | Reads                                           | Writes (output folder)                                          |
|-------|-------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------|-----------------------------------------------------------------|
| 1     | `Phase1_PyTorchUNetSegmentationPipeline.py`           | The training grid (model x optimizer x loss x seed) with checkpoints, curves, AMP/EMA/accumulation, and the per-split evaluation bundle     | `config.pytorch.yaml`, dataset                  | `Seg-<Model>-<Optimizer>-<Batch>-<Loss>/Seed-<N>/`              |
| 2A    | `Phase2A_CollectIndividualExperimentsResults.py`      | Collect the per-experiment scalar metrics into split CSVs                                                                                   | experiment folders                              | `ValResults.csv`, `TestResults.csv` (results root)              |
| 2B    | `Phase2B_CollectMultiTrialsExperimentsResults.py`     | Aggregate the multi-seed runs and parse the experiment names into factor columns                                                            | experiment folders                              | `RawResults.csv`, `AggregatedResultsSummary.csv` (results root) |
| 3A    | `Phase3A_SegmentationInterpretationVisualizations.py` | Per-sample interpretation sheets (image, ground truth, prediction, overlay, error map) of the reference experiment                          | `RawResults.csv`, checkpoints, dataset          | `<Exp>/<Seed>/InterpretationVisualizations/`                    |
| 3B    | `Phase3B_AdvancedInterpretationOnDataset.py`          | The dataset-wide gallery, best-vs-worst contrast, and Dice distribution of the reference experiment                                         | `RawResults.csv`, checkpoints, dataset          | `<Exp>/<Seed>/InterpretationOnDataset/`                         |
| 4     | `Phase4_PixelCalibrationAnalysis.py`                  | Pixel-level calibration (reliability diagrams, ECE, adaptive ECE, Brier, per-bin Dice) of the reference experiment                          | `RawResults.csv`, checkpoints, dataset          | `<Exp>/<Seed>/CalibrationAnalysis/`                             |
| 5     | `Phase5_RobustnessPerturbationAnalysis.py`            | Perturbation robustness sweep (HMB perturbation families x severity levels) of the reference experiment                                     | `RawResults.csv`, checkpoints, dataset          | `<Exp>/<Seed>/RobustnessAnalysis/`                              |
| 6     | `Phase6_RepresentationLearningEmbeddings.py`          | Bottleneck embeddings with t-SNE (optional UMAP) and cluster-quality indices of the reference experiment                                    | `RawResults.csv`, checkpoints, dataset          | `<Exp>/<Seed>/RepresentationEmbeddings/`                        |
| 7     | `Phase7_MinorityClassPrecisionRecallCurves.py`        | Per-class pixel precision-recall curves with minority-class highlighting of the reference experiment                                        | `RawResults.csv`, checkpoints, dataset          | `<Exp>/<Seed>/MinorityClassPRAnalysis/`                         |
| 8     | `Phase8_CrossExperimentStatisticalAnalysis.py`        | Cross-experiment statistics (bootstrap CIs, distribution figures, paired tests with BH correction)                                          | `RawResults.csv`                                | `CrossExperimentStatistics/` (results root)                     |
| 9     | `Phase9_InferenceEfficiencyProfiling.py`              | Efficiency profiling of every configured architecture (parameters, latency, GFLOPs, memory)                                                 | `config.pytorch.yaml`, metrics JSONs            | `EfficiencyProfiling/` (results root)                           |
| 10    | `Phase10_ThresholdOptimizationAnalysis.py`            | Per-class probability-scale tuning through coordinate ascent with paired bootstrap improvement CIs                                          | `RawResults.csv`, checkpoints, dataset          | `<Exp>/<Seed>/ThresholdAnalysis/`                               |
| 11    | `Phase11_SegmentationErrorStabilityAnalysis.py`       | Failure structure: stability classes, per-seed error profile, pixel confusion pairs, top failed samples                                     | `RawResults.csv`, detailed predictions, CM CSVs | `<Exp>/ErrorStabilityAnalysis/`                                 |
| 12    | `Phase12_AblationEffectDecomposition.py`              | Matched-pair factor decomposition of the experiment grid (bootstrap CI per comparison; single-seed comparisons stay CI-less)                | `RawResults.csv`                                | `AblationEffectAnalysis/` (results root)                        |
| 13    | `Phase13_UncertaintyDecompositionAnalysis.py`         | Deep-ensemble pixel-level aleatoric/epistemic decomposition of the reference experiment                                                     | `RawResults.csv`, checkpoints, dataset          | `<Exp>/UncertaintyDecomposition/`                               |
| 14    | `Phase14_DatasetCartographyLabelNoise.py`             | Cartography plane, learnability regions, and the label-noise audit across the seed ensemble                                                 | `RawResults.csv`, detailed predictions          | `<Exp>/DatasetCartography/`                                     |
| 15    | `Phase15_SelectivePredictionRiskCoverage.py`          | Risk-coverage curves, AURC/E-AURC, and coverage at target Dice across the seed ensemble                                                     | `RawResults.csv`, detailed predictions          | `<Exp>/SelectivePredictionAnalysis/`                            |
| 16    | `Phase16_AccuracyEfficiencyParetoFront.py`            | Cross-model accuracy-vs-efficiency Pareto fronts and efficiency ratios (inline profiling fallback when Phase9 output is absent)             | `RawResults.csv`, Phase9 table, dataset         | `EfficiencyParetoAnalysis/` (results root)                      |
| 17    | `Phase17_BoundaryAgreementAnalysis.py`                | Boundary agreement: boundary F1 tolerance sweep, Hausdorff family, surface Dice, and connected-region matching of the reference runs        | `RawResults.csv`, checkpoints, dataset          | `<Exp>/<Seed>/BoundaryAgreement/`                               |
| Alt 1 | `AltPhase1_ModelZooIndividualExperiments.py`          | The alternative model-zoo study: every U-Net variant as its own complete experiment under the identical protocol, ranked with bootstrap CIs | `config.pytorch.yaml`, dataset                  | `UNet-ModelZoo_<Timestamp>/` study folders                      |
| Alt 2 | `AltPhase2_TopKFusionStudy.py`                        | The alternative top-K fusion study (soft/hard voting, geometric mean, Borda, 1x1-conv stacking, SE-attention)                               | zoo study folders                               | `UNet-ModelZoo-Fusion_<Timestamp>/` study folders               |

The numbered sequence is the main line: Phase1 trains, Phase2A/2B aggregate, Phase3 to Phase17 analyze, and the
two Alt phases stand outside the numbering as the alternative track.

## Artifact Flow

```text
config.pytorch.yaml
        |
        v
Phase1 (training grid) ---> Seg-<Model>-<Optimizer>-<Batch>-<Loss>/Seed-<N>/
        |                      BestModelCheckpoint.pth, LastCheckpoint.pth.tar,
        |                      TrainingHistory.*, MaskClassHistograms.png,
        |                      ConfigUsed.yaml, and per split:
        |                      <Split>EvaluationMetrics.json (with ClassNames,
        |                      ClassLabels, TaskMode, PixelConfusionMatrix),
        |                      <Split>DetailedPredictions.csv,
        |                      <Split>PerClassMetrics.csv, <Split>CM.csv/.png,
        |                      Predictions/ (masks, overlays, error maps)
        v
Phase2A ----> ValResults.csv / TestResults.csv (results root)
Phase2B ----> RawResults.csv  (ExperimentName, RunName, SplitName, ModelName,
                               OptimizerName, BatchSize, LossFunction,
                               MeanDice, MeanIoU, Weighted F1, Macro F1,
                               Micro Accuracy, Macro MCC)
        |
        +--> per-seed <Split>DetailedPredictions.csv --+--> Phase11 (error stability)
        |                                               +--> Phase13 (uncertainty split)
        |                                               +--> Phase14 (cartography)
        |                                               +--> Phase15 (risk-coverage)
        |
        +--> per-seed <Split>CM.csv ------------------> Phase11 (pixel confusion pairs)
        |
        +--> best experiment + checkpoints + dataset --> Phase3A/3B (interpretation)
        |                                               +--> Phase4 (calibration)
        |                                               +--> Phase5 (robustness)
        |                                               +--> Phase6 (embeddings)
        |                                               +--> Phase7 (minority PR)
        |                                               +--> Phase10 (threshold tuning)
        |                                               +--> Phase13 (uncertainty, model side)
        |                                               +--> Phase17 (boundary agreement)
        |
        +--> RawResults.csv alone ---------------------+--> Phase8 (cross-experiment stats)
        |                                               +--> Phase12 (ablation decomposition)
        |
        +--> RawResults.csv + profiling --------------> Phase9 (efficiency profiling)
                                                        Phase16 (Pareto fronts)

AltPhase1 (zoo study) ---> UNet-ModelZoo_<Timestamp>/UNet-<Model>/... (full Phase1
        |                  bundles + probability extras + resource profiles)
        |                  ModelZooRanking.csv/.png, TopKSelection.json, ZooSummary.json
        v
AltPhase2 (fusion) ------> UNet-ModelZoo-Fusion_<Timestamp>/Fusion-<Mechanism>/
                           (fused Test bundles, learned parameters, fit trajectories,
                           resource profiles) + FusionComparison.csv/.png,
                           PairwiseVsBestMember.csv, MemberAgreementMatrix.csv/.png,
                           FusionSummary.json
```

## Reference-Experiment Resolution

The model-based analysis phases share one resolution contract (implemented locally per the self-containment
rule): read `RawResults.csv`, keep the rows of the configured `TargetSplit`, map the configured `StatMetric`
onto the table column (`Dice` -> `MeanDice`, `IoU` -> `MeanIoU`, `F1` -> `Weighted F1`,
`PixelAccuracy` -> `Micro Accuracy`, `MCC` -> `Macro MCC`, fallback `MeanDice`), select the best row, and resolve
the experiment folder `Seg-<Model>-<Optimizer>-<Batch>-<Loss>`. The seed runs are then processed in sorted order:
the CSV-driven phases (11, 14, 15) align samples by `SampleName` across the seed tables; the ensemble phase (13)
requires at least two seed runs and fails with an explicit message listing what it found; the per-seed phases (3A/3B, 4,
5, 6, 7, 10, 17) rebuild each seed's model from `ConfigUsed.yaml` + `BestModelCheckpoint.pth` and
recover the evaluation context (`TaskMode`, `ClassNames`, `ClassLabels`, `NumClasses`) from the seed's exported
`<Split>EvaluationMetrics.json` - the authoritative record of the head the checkpoint was trained with.

## Configuration Model

`config.pytorch.yaml` is the single source of truth, consumed through `HMB.SerializationHelper.ReadProjectConfig`
:

- **Top level:** `DataDir`, `OutputDir`, the experiment-grid lists (`ModelName`, `Optimizer`, `LossFunction`,
  `Seeds`), the training hyperparameters (`ImageSize`, `BatchSize`, `NumEpochs`, `Patience`, `LearningRate`,
  `WeightDecay`, `Scheduler`), the architecture keys (`BaseChannels`, `Depth`, `UpMode`, `Norm`, `Dropout`,
  `InputChannels`, `NumClasses`), the advanced-training switches (`UseAmp`, `AccumulationSteps`, `UseEma`,
  `MaxGradNorm`, `SaveEvery`, `ResumeFromCheckpoint`, `JudgeBy`), the augmentation keys (`UseAugmentation`,
  `GeometricProbability`, `PhotometricProbability`), the pipeline controls (`MaxPredictionExports`,
  `OverlayAlpha`, `Device`, `NumWorkers`), and the shared analysis keys (`TargetSplit`, `StatMetric`,
  `SpecificCheckpointPath`, `CrossStat*`).
- **Optional sections:** `DataSplit`, `Interpretation`, `Calibration`, `Robustness`, `MinorityPR`,
  `ThresholdAnalysis`, `ErrorStability`, `AblationEffect`, `UncertaintyDecomposition`, `DatasetCartography`,
  `SelectivePrediction`, `EfficiencyPareto`, `BoundaryAgreement`, `Project`, `ModelZoo`, `Fusion`,
  `ResourceMonitoring`, `StatisticalValidation`, `Visualization` - every key inside them carries a default.

The grid lists accept a single value or a list; single values are normalized to lists at load time. The folder
naming `Seg-<Model>-<Optimizer>-<Batch>-<Loss>/Seed-<N>` is the parse contract of Phase2A/2B (the hyphen-split
factor extraction), so the experiment-name format is part of the architecture.

## Repository Files

```text
Advanced Vision Architecture Segmentation and Analysis Pipeline/
├── Phase1..Phase17, AltPhase1, AltPhase2   # The 21 phase scripts (the whole engine).
├── config.pytorch.yaml                      # The single configuration source.
├── scripts/VerifyConfig.py                  # The pre-flight configuration validator.
├── tools/RunLintBudget.py                   # The lint-warning ratchet.
├── tools/PackageRelease.py                  # The release-ZIP packager.
├── docs/                                    # The Sphinx/MyST documentation (one page per phase,
│                                            #   configuration reference, outputs map, resources).
├── .github/workflows/                       # CI (syntax + config + governance), GitHub Pages, release.
├── .github/scripts/CheckRepo.py             # The repository governance validator.
├── README.md, ARCHITECTURE.md, Commands.md  # The entry inventory, this design view, the run book.
├── CHANGELOG.md, CITATION.cff, LICENSE      # Release history, citation metadata, the license terms.
├── CONTRIBUTING.md, CODE_OF_CONDUCT.md      # The contribution contract and community standards.
├── SECURITY.md, DISCLAIMER.md, IP_NOTICE.md, ATTRIBUTION.md   # Security, legal, and IP surface.
├── KNOWN-ISSUES.md, UPDATES.md, FEATURE-MATRIX.md             # Issue trackers and the capability matrix.
└── requirements.txt, .env.example, .gitignore, .readthedocs.yaml, robots.txt, .lint-warning-budget
```

The repository ships no data, no checkpoints, and no pretrained weights: every run reads the user's dataset
through `DataDir` and writes everything under `OutputDir`'s parent (both configured in `config.pytorch.yaml`).

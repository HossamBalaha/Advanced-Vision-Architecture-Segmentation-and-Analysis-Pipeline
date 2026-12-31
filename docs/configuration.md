# Configuration Reference

Every phase reads the same **`config.pytorch.yaml`** through the single optional `--config` argument — one
configuration file is the source of truth for the training grid, the analysis grids, and the alternative
studies. This page describes **every key** of that file, its default, and its effect.

```{note} One file, optional sections
Training keys live at the top level; every analysis phase owns one optional YAML section whose keys all carry
sensible defaults, so **any section can be omitted entirely** and the phase still runs with its defaults. A new
behavior always lands behind a new key with a sensible default inside the owning phase's section — the contract
documented in `CONTRIBUTING.md` and enforced in review.
```

How every phase resolves its configuration at startup:

```mermaid
flowchart LR
    START["Phase invocation: python Phase<N>_<Name>.py"] --> ARG{"--config argument passed?"}
    ARG -->|"No"| DEFAULT["Resolve the default config.pytorch.yaml"]
    ARG -->|"Yes"| CUSTOM["Resolve the given YAML path"]
    DEFAULT --> READ["Load and parse the file (ReadProjectConfig)"]
    CUSTOM --> READ
    READ --> SECT{"Optional analysis section present?"}
    SECT -->|"Yes"| KEYS["Read the section's keys"]
    SECT -->|"No"| FALLBACK["Fall back to every key's documented default"]
    KEYS --> RUN["Run the phase"]
    FALLBACK --> RUN
```

```{contents} Sections
:depth: 1
:local:
```

## Data and output paths

| Key         | Default                              | Description                                                                                                                                                                         |
|-------------|--------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `DataDir`   | `"/path/to/dataset/root"`            | The root directory of your dataset — pre-split `train`/`val`/`test` folders with `Images`/`Masks` pairs, or the flat `Images`/`Masks` pair layout the automatic split materializes. |
| `OutputDir` | `"/path/to/experiments/folder/Seg-"` | The directory receiving the results, models, and logs. Keep the trailing `Seg-` to store the experiments on the `Seg-<Model>-<Optimizer>-<BatchSize>-<LossFunction>` convention.    |

## Model configuration

| Key             | Default                                              | Description                                                                                                                                                                                                                                                                                                            |
|-----------------|------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `ModelName`     | `["UNet", "AttentionUNet", "ResidualAttentionUNet"]` | The architecture list. Passing a list runs every combination — separate output directories per experiment. Accepts all 16 options (see below).                                                                                                                                                                         |
| `BaseChannels`  | `64`                                                 | The base number of encoder channels; the decoder mirrors it (every level doubles). Use 32 for fast prototyping and 64 for production-quality training.                                                                                                                                                                 |
| `Depth`         | `4`                                                  | The depth of the dynamic U-Net encoders (the number of downsampling levels); used by `"DynamicUNet"` and `"VNet"` only. Other variants use their canonical depth.                                                                                                                                                      |
| `UpMode`        | `"transpose"`                                        | The upsampling mode of the decoders: `"transpose"` (ConvTranspose2d) or `"bilinear"`.                                                                                                                                                                                                                                  |
| `Norm`          | `"batch"`                                            | The normalization mode of the configurable blocks (`"batch"` or `"instance"`); used by `"DynamicUNet"` only.                                                                                                                                                                                                           |
| `Dropout`       | `0.0`                                                | The dropout probability of the configurable blocks; used by `"DynamicUNet"` only.                                                                                                                                                                                                                                      |
| `InputChannels` | `3`                                                  | The number of input channels of the images (1 for grayscale, 3 for RGB). Grayscale images are replicated to 3 channels automatically when 3 is set.                                                                                                                                                                    |
| `NumClasses`    | `null`                                               | The number of segmentation classes. `null` auto-detects from the training masks (0/255 binary masks are remapped to 0/1 automatically; soft grayscale masks are binarized with an Otsu threshold). `1` trains the binary sigmoid head; the full class count (background included) trains the multi-class softmax head. |

**The 16 architecture options for `ModelName`:** `UNet`, `DynamicUNet`, `ResidualUNet`, `AttentionUNet`,
`MobileUNet`, `SEUNet`, `ResidualAttentionUNet`, `MultiResUNet`, `DenseUNet`, `R2UNet`, `ASPPUNet`, `TransUNet`,
`CBAMUNet`, `EfficientUNet`, `BoundaryAwareUNet`, `VNet` — every one of them built by the HMB Helpers
`PyTorchUNetModelsZoo` factory.

## Optimization configuration

| Key            | Default               | Description                                                                                                                                                                                                                                                                                                                                                          |
|----------------|-----------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `Optimizer`    | `["AdamW"]`           | The optimizer list: `"Adam"`, `"AdamW"`, `"SGD"`, `"RMSprop"`, `"Adadelta"`, `"RAdam"`, `"Lion"`, `"Prodigy"`, `"ScheduleFreeAdamW"`, `"Sophia"`. Passing a list runs every combination.                                                                                                                                                                             |
| `LossFunction` | `["Dice", "DiceBCE"]` | The loss list: `"CrossEntropy"` (the pixel-wise CrossEntropy / BCEWithLogits baseline), `"Dice"`, `"DiceBCE"`, `"Jaccard"`, `"Tversky"`, `"Focal"`, `"GeneralizedDice"`. The HMB Helpers segmentation losses power every region-based option, applied per class channel on one-hot targets for multi-class tasks and on the single sigmoid channel for binary tasks. |
| `WeightDecay`  | `0.0001`              | The L2 penalty passed to the optimizer.                                                                                                                                                                                                                                                                                                                              |
| `LearningRate` | `0.0001`              | The initial learning rate. Ignored by `"Prodigy"` (it auto-tunes it). `0.0001` suits most tasks; `0.00001` stabilizes larger models.                                                                                                                                                                                                                                 |
| `Scheduler`    | `"None"`              | The learning-rate scheduler: `"None"`, `"StepLR"`, `"CosineAnnealing"`, `"ReduceLROnPlateau"`, `"OneCycle"`, `"Exponential"`, `"CosineAnnealingWarmRestarts"`, `"MultiStepLR"`, `"LambdaLR"`, `"Multiplicative"`, `"Constant"`, `"Linear"`, `"Polynomial"`, `"Cyclic"`.                                                                                              |

## Training hyperparameters

| Key         | Default | Description                                                                                                                                                    |
|-------------|---------|----------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `ImageSize` | `256`   | The input image size (height and width) for resizing during preprocessing. **Must be divisible by 16** for the U-Net family encoders (128, 256, 512 are safe). |
| `BatchSize` | `16`    | The number of samples per batch.                                                                                                                               |
| `NumEpochs` | `500`   | The maximum number of training epochs.                                                                                                                         |
| `Patience`  | `25`    | The early-stopping patience — epochs without improvement before stopping.                                                                                      |

## Advanced training features

| Key                    | Default | Description                                                                                                              |
|------------------------|---------|--------------------------------------------------------------------------------------------------------------------------|
| `UseAmp`               | `true`  | Enable Automatic Mixed Precision — faster training and lower memory usage.                                               |
| `AccumulationSteps`    | `1`     | The number of steps to accumulate gradients before updating weights (simulates a larger batch). 1 = no accumulation.     |
| `UseEma`               | `true`  | Enable the Exponential Moving Average of the model weights for smoother generalization.                                  |
| `MaxGradNorm`          | `null`  | The maximum gradient norm for clipping (prevents exploding gradients); `null` disables clipping.                         |
| `SaveEvery`            | `null`  | Save a checkpoint every N epochs; `null` disables periodic saving (the best-model and last checkpoints are always kept). |
| `ResumeFromCheckpoint` | `false` | If `true`, resume training from the last checkpoint (`LastCheckpoint.pth.tar`) when it exists in the output directory.   |

## Data augmentation & preprocessing

| Key                      | Default | Description                                                                                                                                                                                                                                                                                                          |
|--------------------------|---------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `UseAugmentation`        | `true`  | Apply the paired augmentations during training: the geometric family (horizontal/vertical flips, 90/180/270-degree rotations) transforms the image and the mask identically; the photometric jitter (brightness/contrast) touches the image only. Masks keep nearest-neighbor semantics so labels are never blended. |
| `GeometricProbability`   | `0.5`   | The probability of each geometric augmentation draw (flips and rotations).                                                                                                                                                                                                                                           |
| `PhotometricProbability` | `0.3`   | The probability of the photometric jitter draw (brightness/contrast of the image only).                                                                                                                                                                                                                              |

## Pipeline control parameters

| Key                    | Default      | Description                                                                                                                                                                                                                                                                                                                                                                                                                 |
|------------------------|--------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `JudgeBy`              | `"val_dice"` | The single criterion judging both the best checkpoint and early stopping: `"val_loss"`, `"val_dice"`, or `"both"` (the saved best epoch and the stopping decision always agree).                                                                                                                                                                                                                                            |
| `PosWeight`            | `"Auto"`     | The positive-class weight of the binary `CrossEntropy` (BCEWithLogits) objective: `"Auto"` derives `(1-p)/p` from the training foreground fraction (clamped to `[1, 100]`), a fixed number applies as-is, `null` disables weighting. The region-based losses are unaffected.                                                                                                                                                |
| `MaxPredictionExports` | `25`         | The number of predicted masks, ground-truth maps, overlays, and error maps exported per split during the evaluation (`null` exports every sample).                                                                                                                                                                                                                                                                          |
| `OverlayAlpha`         | `0.45`       | The opacity of the prediction overlay blend (0.0 to 1.0), used by the evaluation exports and the interpretation phases.                                                                                                                                                                                                                                                                                                     |
| `NumDatasetSamples`    | `10`         | The number of training samples drawn on the `DatasetSamples.png` sanity sheet exported right after the mask class histograms (one row per sample: the input image, the input mask, and the colorized class map the model actually sees; sheets with more than 5 samples wrap horizontally into balanced column groups of at most 5 rows placed side by side, so 10 samples render as 5 + 5). `0` or `null` skips the sheet. |

## Experiment management

| Key               | Default                | Description                                                                                                                                                  |
|-------------------|------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `Device`          | `"cuda"`               | The computation device preference: `"auto"`, `"cpu"`, or `"cuda"`.                                                                                           |
| `NumWorkers`      | `2`                    | The number of data loader worker processes (0 loads in the main process).                                                                                    |
| `Seeds`           | `[42, 43, 44, 45, 46]` | The random-seed list for multi-trial execution ensuring statistical significance. Five seeds by default.                                                     |
| `DataSplit.Ratio` | `[0.8, 0.1, 0.1]`      | The train/validation/test ratio of the automatic split (must sum to 1.0), applied when the dataset root contains only the flat `Images`/`Masks` pair layout. |
| `DataSplit.Seed`  | `1337`                 | The seed of the automatic split (which pairs land in each split).                                                                                            |

The `DataSplit` section is ignored whenever the dataset already provides `train`/`val`/`test` folders — the
existing splits are used directly, read from `DataDir` itself. When the automatic split runs, the split folders
are materialized once under the sibling `SegSplit/` folder of `DataDir` and reused on every later run; a
`SplitProvenance.json` beside the folders records the ratio, seed, source directory, and pair count, and a run
whose configuration disagrees with that record fails loudly until the stale folder is deleted.

## Shared analysis keys (Phases 3–17)

The interpretation phases, the pixel calibration, the robustness, the embedding, the minority-class
precision-recall, the cross-experiment statistical, the inference-efficiency, the threshold-optimization, the
error-stability, the ablation-effect, the uncertainty-decomposition, the dataset-cartography, the
selective-prediction, the accuracy-efficiency Pareto, and the boundary-agreement analyses all read these
shared keys:

| Key                         | Default  | Description                                                                                                                                                                                                                          |
|-----------------------------|----------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `TargetSplit`               | `"test"` | The split used for the analysis: `"train"`, `"val"`, or `"test"`.                                                                                                                                                                    |
| `SpecificCheckpointPath`    | `null`   | A path to a specific model checkpoint; `null` uses the best checkpoint of each seed run.                                                                                                                                             |
| `MaxImagesPerClass`         | `5`      | Kept for the shared analysis contract of the pipeline family; the interpretation export budget of this segmentation pipeline is governed by `Interpretation.MaxSamples` (Phases 3A/3B).                                              |
| `StatMetric`                | `"Dice"` | The metric used for the analyses and for resolving the reference experiment — the `StatMetric`-best record of the `TargetSplit` in `RawResults.csv`. One of `"Dice"`, `"IoU"`, `"F1"`, `"Precision"`, `"Recall"`, `"PixelAccuracy"`. |
| `CrossStatBootstrap`        | `true`   | Bootstrap the target split to generate a metric distribution per seed (Phases 8 and 15).                                                                                                                                             |
| `CrossStatBootstrapSamples` | `1000`   | The number of bootstrap resamples drawn per seed.                                                                                                                                                                                    |
| `CrossStatBootstrapSeed`    | `42`     | The seed controlling the bootstrap resampling (shared across seeds for pairing).                                                                                                                                                     |
| `CrossStatAlpha`            | `0.05`   | The significance level of the confidence intervals and hypothesis testing.                                                                                                                                                           |
| `CrossStatPredictionFile`   | `null`   | An optional explicit per-sample metrics filename inside the split folder; `null` auto-detects the detailed prediction tables.                                                                                                        |

## `Interpretation` — Phases 3A/3B

| Key             | Default | Description                                                                     |
|-----------------|---------|---------------------------------------------------------------------------------|
| `MaxSamples`    | `20`    | The maximum number of samples exported per split (`null` exports every sample). |
| `ExportGallery` | `true`  | Export the failure-ranked side-by-side gallery of Phase 3B (png and pdf).       |
| `Dpi`           | `720`   | The figure resolution of the exported figures.                                  |

## `Calibration` — Phase 4

| Key    | Default | Description                                                            |
|--------|---------|------------------------------------------------------------------------|
| `Bins` | `15`    | The number of confidence bins of the reliability diagrams and the ECE. |
| `Dpi`  | `720`   | The figure resolution of the exported figures.                         |

## `Robustness` — Phase 5

| Key              | Default                                                     | Description                                                                                                                          |
|------------------|-------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------|
| `Perturbations`  | `["gaussian", "brightness", "jpeg", "speckle", "contrast"]` | The perturbation families evaluated (the five implemented HMB families; names outside the registry are skipped with a console note). |
| `SeverityLevels` | `[0.1, 0.2, 0.3, 0.4, 0.5]`                                 | The severity levels evaluated per perturbation family (a dimensionless fraction of the native helper parameters).                    |
| `MaxSamples`     | `100`                                                       | The maximum number of samples evaluated per combination (the first samples of the split in sorted file order).                       |
| `Subset`         | `"test"`                                                    | The data split evaluated by the analysis (defaults to the shared `TargetSplit`).                                                     |
| `SamplingSeed`   | `42`                                                        | The seed of the perturbation draws.                                                                                                  |
| `Dpi`            | `720`                                                       | The figure resolution of the robustness figures.                                                                                     |

## `MinorityPR` — Phase 7

| Key                  | Default | Description                                                                       |
|----------------------|---------|-----------------------------------------------------------------------------------|
| `MinorityPrevalence` | `0.05`  | The sample-averaged prevalence fraction below which a class counts as a minority. |
| `Thresholds`         | `50`    | The number of probability thresholds of the swept precision-recall curves.        |
| `Dpi`                | `720`   | The figure resolution of the exported figures.                                    |

## `ThresholdAnalysis` — Phase 10

| Key                      | Default                            | Description                                                                                                                                                                       |
|--------------------------|------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `TuningSplit`            | `"val"`                            | The split whose probability volumes tune the per-class scales.                                                                                                                    |
| `ScaleGrid`              | `[0.5, 0.75, 1.0, 1.25, 1.5, 2.0]` | The candidate scale grid searched per class by the coordinate ascent. 1.0 is the argmax baseline; below 1.0 suppresses a class, above boosts it — useful for minority structures. |
| `CoordinateAscentPasses` | `2`                                | The number of full coordinate-ascent sweeps (stops early when converged).                                                                                                         |
| `BootstrapSamples`       | `1000`                             | The number of paired bootstrap resamples of the target improvement.                                                                                                               |
| `BootstrapSeed`          | `42`                               | The seed controlling the bootstrap resampling.                                                                                                                                    |
| `Dpi`                    | `720`                              | The figure resolution of the exported figures.                                                                                                                                    |

## `ErrorStability` — Phase 11

| Key                | Default | Description                                                                     |
|--------------------|---------|---------------------------------------------------------------------------------|
| `FailureThreshold` | `0.5`   | The mean-Dice level below which a sample counts as a failed segmentation.       |
| `TopConfusedPairs` | `10`    | The number of top confused class pairs reported from the mean confusion matrix. |
| `Dpi`              | `720`   | The figure resolution of the exported figures.                                  |

## `AblationEffect` — Phase 12

| Key                | Default                                                       | Description                                                                                                                                                                                                            |
|--------------------|---------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `Factors`          | `["ModelName", "OptimizerName", "BatchSize", "LossFunction"]` | The experiment-grid factors studied by the decomposition (the factor columns of `RawResults.csv` Phase 2B builds from the experiment names).                                                                           |
| `MinSeedsForCI`    | `2`                                                           | The minimum number of shared seed runs a comparison needs for a bootstrap confidence interval — comparisons with fewer shared seeds keep their mean delta but are reported without a CI and never flagged significant. |
| `BootstrapSamples` | `1000`                                                        | The number of bootstrap resamples of the mean paired deltas.                                                                                                                                                           |
| `BootstrapSeed`    | `42`                                                          | The seed controlling the bootstrap resampling.                                                                                                                                                                         |
| `Dpi`              | `720`                                                         | The figure resolution of the exported figures.                                                                                                                                                                         |

## `UncertaintyDecomposition` — Phase 13

| Key                   | Default | Description                                                                 |
|-----------------------|---------|-----------------------------------------------------------------------------|
| `TopUncertainSamples` | `20`    | The number of most epistemically uncertain samples exported in the summary. |
| `Dpi`                 | `720`   | The figure resolution of the exported figures.                              |

## `DatasetCartography` — Phase 14

| Key             | Default | Description                                                                                |
|-----------------|---------|--------------------------------------------------------------------------------------------|
| `HighDice`      | `0.9`   | The mean-Dice boundary of the easy-to-learn region.                                        |
| `LowDice`       | `0.5`   | The mean-Dice boundary of the hard-to-learn region and the failure threshold of the audit. |
| `StdThreshold`  | `0.1`   | The Dice-spread boundary separating the ambiguous region.                                  |
| `MinAgreement`  | `0.8`   | The minimum fraction of seed runs agreeing on the failure of a label-noise candidate.      |
| `TopCandidates` | `25`    | The number of label-noise candidates exported for manual review.                           |
| `DiceBins`      | `10`    | The number of bins of the correctness profile.                                             |
| `Dpi`           | `720`   | The figure resolution of the exported figures.                                             |

## `SelectivePrediction` — Phase 15

| Key          | Default              | Description                                                     |
|--------------|----------------------|-----------------------------------------------------------------|
| `TargetDice` | `[0.99, 0.95, 0.90]` | The target mean-Dice levels whose minimal coverage is resolved. |
| `Dpi`        | `720`                | The figure resolution of the exported figures.                  |

## `EfficiencyPareto` — Phases 9 & 16

| Key                        | Default                                                                 | Description                                                                                                                                                          |
|----------------------------|-------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `Dimensions`               | `["AverageLatencyMs", "TotalGFLOPs", "ParameterCount", "PeakMemoryMb"]` | The efficiency dimensions of the Pareto fronts (columns of the profiling outputs; a larger `InferenceSamplesPerSec` is better so it is not a Pareto-minimized cost). |
| `LatencyWarmupIterations`  | `10`                                                                    | The warmup forward passes of the local latency re-measurement that backs up the HMB micro-benchmark whenever it returns an invalid latency (zero or non-finite).     |
| `LatencyMeasureIterations` | `100`                                                                   | The timed forward passes of the local latency re-measurement.                                                                                                        |
| `Dpi`                      | `720`                                                                   | The figure resolution of the exported figures.                                                                                                                       |

## `BoundaryAgreement` — Phase 17

| Key                  | Default        | Description                                                              |
|----------------------|----------------|--------------------------------------------------------------------------|
| `Tolerances`         | `[1, 2, 3, 5]` | The tolerance sweep (in pixels) of the boundary F1 and the surface Dice. |
| `RegionIoUThreshold` | `0.5`          | The IoU threshold of the connected-region matching.                      |
| `Dpi`                | `720`          | The figure resolution of the exported figures.                           |

## `Project` — shared by the alternative studies

| Key           | Default | Description                                                                                                                                                                                                              |
|---------------|---------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `ResultsRoot` | `null`  | The root directory receiving the `UNet-ModelZoo_<Timestamp>` and `UNet-ModelZoo-Fusion_<Timestamp>` study folders. `null` places the studies next to the main pipeline's experiment folders (the parent of `OutputDir`). |

## `ModelZoo` — Alternative Study 1

The section **reuses the existing configuration** as its source of truth — the architectures come from
`ModelName`, the shared seed from the first `Seeds` entry, and the protocol from the existing training keys (the
first `Optimizer` and `LossFunction` entries, `NumEpochs`, `BatchSize`, `ImageSize`, `LearningRate`, `Patience`,
`Scheduler`, and `Device`). Every key below only overrides those inherited values when set; leave `null`/empty
to inherit.

| Key               | Default      | Description                                                                                                                                                                                   |
|-------------------|--------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `Models`          | `[]`         | The architectures of the study; empty inherits the existing `ModelName` list (any of the 16 options works here).                                                                              |
| `SelectionMetric` | `"TestDice"` | The ranking metric ordering the finished models and picking the top-K — computed from the exported per-sample prediction tables. One of `TestDice`, `TestIoU`, `TestF1`, `TestPixelAccuracy`. |
| `TopK`            | `3`          | The number of top models selected for the fusion study.                                                                                                                                       |
| `Seed`            | `null`       | The optional shared trial seed overriding the first `Seeds` entry.                                                                                                                            |
| `OptimizerName`   | `null`       | The optional shared-protocol overrides applied identically to every zoo model.                                                                                                                |
| `LossFunction`    | `null`       | As above.                                                                                                                                                                                     |
| `NumEpochs`       | `null`       | As above.                                                                                                                                                                                     |
| `BatchSize`       | `null`       | As above.                                                                                                                                                                                     |
| `ImageSize`       | `null`       | As above.                                                                                                                                                                                     |
| `BaseChannels`    | `null`       | As above.                                                                                                                                                                                     |
| `LearningRate`    | `null`       | As above.                                                                                                                                                                                     |
| `Patience`        | `null`       | As above.                                                                                                                                                                                     |
| `Scheduler`       | `null`       | As above.                                                                                                                                                                                     |
| `Device`          | `null`       | As above.                                                                                                                                                                                     |

## `Fusion` — Alternative Study 2

| Key                           | Default                                                                                 | Description                                                                                                                                                                                                          |
|-------------------------------|-----------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `ZooFolder`                   | `null`                                                                                  | The finished model-zoo study folder feeding the fusion (for example `"Results/UNet-ModelZoo_20261223_101500"`). `null` discovers the newest `UNet-ModelZoo_<Timestamp>` folder under the results root automatically. |
| `Members`                     | `[]`                                                                                    | The member override; an empty list resolves automatically (the zoo's top-K, the configured order, then discovery of member folders).                                                                                 |
| `Mechanisms`                  | `["SoftVoting", "HardVoting", "GeometricMean", "RankBorda", "Stacking", "SEAttention"]` | The fusion mechanisms evaluated by the study.                                                                                                                                                                        |
| `WeightGridStep`              | `0.05`                                                                                  | The simplex grid step of the SoftVoting weight search (0.05 = 5% weight granularity; 0.0 disables the search and falls back to the uniform weighting).                                                               |
| `Stacking.Epochs`             | `40`                                                                                    | The training epoch count of the 1×1-convolution stacking meta-learner.                                                                                                                                               |
| `Stacking.LearningRate`       | `0.01`                                                                                  | The stacking learning rate.                                                                                                                                                                                          |
| `Stacking.WeightDecay`        | `0.0001`                                                                                | The stacking weight decay.                                                                                                                                                                                           |
| `Stacking.BatchSize`          | `8`                                                                                     | The stacking training batch size.                                                                                                                                                                                    |
| `Stacking.Seed`               | `42`                                                                                    | The stacking initialization seed.                                                                                                                                                                                    |
| `SEAttention.HiddenReduction` | `4`                                                                                     | The bottleneck reduction of the SE-attention gate MLP.                                                                                                                                                               |
| `SEAttention.Epochs`          | `200`                                                                                   | The gate training epoch count.                                                                                                                                                                                       |
| `SEAttention.LearningRate`    | `0.01`                                                                                  | The gate training learning rate.                                                                                                                                                                                     |
| `SEAttention.WeightDecay`     | `0.0001`                                                                                | The gate training weight decay.                                                                                                                                                                                      |
| `SEAttention.BatchSize`       | `256`                                                                                   | The gate training batch size.                                                                                                                                                                                        |
| `SEAttention.Seed`            | `42`                                                                                    | The gate initialization seed.                                                                                                                                                                                        |

## `ResourceMonitoring` — Alternative Studies 1 & 2

The sampler logs the CPU utilization (psutil), the GPU power draw (NVML when available), and the RAM usage;
integrates the energy in joules; and estimates the CO2 footprint from the configured carbon intensity.

| Key                       | Default                  | Description                                                                 |
|---------------------------|--------------------------|-----------------------------------------------------------------------------|
| `Enabled`                 | `true`                   | The global switch — `false` disables the monitor for both studies.          |
| `SamplingIntervalSeconds` | `1.0`                    | The sampling interval of the monitor.                                       |
| `CpuTdpWatts`             | `65.0`                   | The CPU thermal design power used for the CPU power estimate.               |
| `GpuTdpWatts`             | `300.0`                  | The GPU thermal design power used as the fallback when NVML is unavailable. |
| `Co2PerKwhKg`             | `0.4375`                 | The carbon intensity (kg CO2 per kWh) of the estimate.                      |
| `LogFileName`             | `"ResourceLog.csv"`      | The raw samples log file name.                                              |
| `ProfileFileName`         | `"ResourceProfile.json"` | The integrated profile file name.                                           |

## `StatisticalValidation` — Alternative Studies 1 & 2

| Key                        | Default | Description                                                                                                                                                                                    |
|----------------------------|---------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `BootstrapSamples`         | `10000` | The bootstrap resample count for the metric intervals of the rankings and the split reports (capped at 2000 by the studies for speed; the bootstrap seed defaults to the first `Seeds` entry). |
| `ConfidenceLevel`          | `0.95`  | The bootstrap coverage probability of every reported interval.                                                                                                                                 |
| `PairwiseBootstrapSamples` | `1000`  | The light bootstrap count for the pairwise zoo/fusion McNemar-style comparisons.                                                                                                               |
| `CalibrationBins`          | `15`    | The number of confidence bins of the reliability diagrams and the ECE.                                                                                                                         |

## `Visualization` — Alternative Studies 1 & 2 (and Phase 6/8 figures)

| Key      | Default | Description                                                                              |
|----------|---------|------------------------------------------------------------------------------------------|
| `Dpi`    | `720`   | The figure resolution in dots per inch — matching the main pipeline's figure convention. |
| `Format` | `"png"` | The figure file extension: `"png"` or `"pdf"`.                                           |

## Verifying your configuration

```{tip} Run the pre-flight validator
`scripts/VerifyConfig.py` parses `config.pytorch.yaml` with the installed YAML reader, checks the essential
top-level keys, the experiment-grid types, and the path placeholders, and confirms the optional analysis
sections are well formed when present:

```bash
python scripts/VerifyConfig.py
```

```

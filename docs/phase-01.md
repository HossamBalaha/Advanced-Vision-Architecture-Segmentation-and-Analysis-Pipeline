# Phase 1 — The Training Grid

> Script: [
>
> `Phase1_PyTorchUNetSegmentationPipeline.py`]
> (https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/Phase1_PyTorchUNetSegmentationPipeline.py)
> · Configuration: top-level training keys of `config.pytorch.yaml` · Prerequisites: a prepared image/mask dataset and a
> valid configuration.

## What it does

Phase 1 is the heart of the pipeline: the configurable **training grid**. The script iterates through every
combination of `ModelName` × `Optimizer` × `LossFunction` × `Seeds`, training each combination as a separate,
fully documented experiment. A single run of this script can therefore produce many experiments, each with its own
output folder, checkpoint, curves, and evaluation artifacts.

Every experiment applies the configured training machinery:

- **Automatic Mixed Precision (AMP)** for faster training and lower memory usage.
- **Exponential Moving Average (EMA)** of the model weights for smoother generalization.
- **Gradient accumulation** for simulating larger batch sizes on limited GPU memory, and optional gradient
  clipping through `MaxGradNorm`.
- **Paired image/mask augmentation** (when enabled): the geometric family — horizontal/vertical flips and
  90/180/270-degree rotations — transforms the image and the mask identically, while the photometric family
  (brightness/contrast jitter) touches the image only so the mask labels are never invalidated. Masks are
  interpolated with nearest-neighbor semantics so labels are never blended.
- Periodic checkpoints (`SaveEvery`), early stopping by the `JudgeBy` criterion (`"val_loss"`, `"val_dice"`, or
  `"both"`), and optional resumption from the last checkpoint (`ResumeFromCheckpoint`).

After training, the phase reloads the best checkpoint and evaluates it on the test, validation, and training
splits, exporting the complete per-split bundle: the pixel confusion matrix (CSV and figures), the per-class
metric table, the CamelCase metrics JSON, the per-sample detailed predictions table, and the bounded set of
prediction exports (label-index maps, ground-truth maps, blended overlays, and color-coded error maps).

## When to run it

Always first — every other phase consumes the artifacts this one produces. Run it once per grid; the numbered
analysis phases then work on the exported results.

## How to run it

```bash
# Execute the main pipeline with the default configuration file.
python Phase1_PyTorchUNetSegmentationPipeline.py

# Or point at an explicit configuration file.
python Phase1_PyTorchUNetSegmentationPipeline.py --config YourConfig.yaml
```

## Inputs

| Input         | Source                                                                                                                       |
|---------------|------------------------------------------------------------------------------------------------------------------------------|
| Dataset       | The `DataDir` directory (pre-split `train`/`val`/`test` pairs, or the flat `Images`/`Masks` layout with the automatic split) |
| Configuration | `config.pytorch.yaml` — the training grid and hyperparameters                                                                |

## Outputs

Each experiment writes to an `OutputDir`-rooted folder named
`Seg-<Model>-<Optimizer>-<BatchSize>-<LossFunction>/Seed-<seed>/`:

```text
Results/Seg-<Model>-<Optimizer>-<BatchSize>-<LossFunction>/Seed-<N>/
 ├── BestModelCheckpoint.pth      # The state_dict of the best model (by JudgeBy)
 ├── LastCheckpoint.pth.tar       # The resumable payload {state_dict, optimizer, epoch, history, bestScore}
 ├── TrainingHistory.json         # The per-epoch loss/Dice/IoU/learning-rate lists
 ├── TrainingHistory.pdf/.png     # The loss curves (HMB HistoryPlotter)
 ├── TrainingHistoryDice.pdf/.png # The Dice and IoU curves
 ├── MaskClassHistograms.png      # The class distribution across the splits
 ├── DatasetSamples.png           # The image / mask / colorized class map sample sheet (NumDatasetSamples rows, wrapped horizontally into column groups of at most 5 rows)
 ├── ConfigUsed.yaml              # The exact effective configuration echo of the run
 ├── Train/                       # The training-split evaluation bundle
 ├── Val/                         # The validation-split evaluation bundle
 └── Test/                        # The test-split evaluation bundle
    ├── TestEvaluationMetrics.json
    ├── TestDetailedPredictions.csv
    ├── TestPerClassMetrics.csv
    ├── TestCM.csv / TestCM.png / TestCM.pdf
    └── Predictions/
       ├── ColorLegend.txt           # The text legend of every color and file naming of the folder
       ├── <Sample>_Prediction.png   # The color-coded predicted mask (RGB, one palette color per class)
       ├── <Sample>_GroundTruth.png  # The color-coded ground-truth mask (the same palette)
       ├── <Sample>_PredictionIndex.png   # The raw predicted label-index map (0 = background, 1..K = classes)
       ├── <Sample>_GroundTruthIndex.png  # The raw ground-truth label-index map
       ├── <Sample>_Overlay.png      # The blended prediction overlay
       └── <Sample>_ErrorMap.png     # The color-coded error map (near-white TN, green TP, red FP, blue FN)
```

The per-split contract of every `<Split>` bundle (`Train`, `Val`, `Test`):

- `<Split>EvaluationMetrics.json` — the scalar pixel metrics (`"Macro F1"`, `"Weighted F1"`, `"Micro Accuracy"`,
  `"Macro MCC"`, `"Class <i> F1"`, ...) plus the segmentation block: `MeanDice`/`StdDice`/`MedianDice`, the IoU
  triple, `MeanBoundaryF1`, `MeanHausdorff95`, `MeanSurfaceDice`, `MeanAverageSurfaceDistance`, `NumSamples`,
  `TaskMode`, `NumClasses`, `ClassNames`, `ClassLabels`, `PerClassMetrics` (per-class Dice/IoU/TP/FP/FN),
  the `PixelConfusionMatrix`, and the TP/FP/FN/TN lists.
- `<Split>DetailedPredictions.csv` — one row per sample with the per-sample metric block: `Split`, `Index`,
  `SampleName`, `Dice`, `IoU`, `Precision`, `Recall`, `F1`, `PixelAccuracy`, `OverallPixelAccuracy`,
  `BoundaryF1`, `Hausdorff`, `Hausdorff95`, `AverageSurfaceDistance`, `SurfaceDice`, `MeanForegroundProbability`.
  This table is the fuel for most later analysis phases (error stability, cartography, risk-coverage).
- `<Split>PerClassMetrics.csv` — `ClassName`, `Dice`, `IoU`, `TP`, `FP`, `FN`.
- `<Split>CM.*` — the pixel-level confusion matrix across all classes.
- `Predictions/` — the exported masks and overlays, bounded by `MaxPredictionExports` (the first samples of the
  split in loader order; `null` exports every sample). The `<Sample>_Prediction.png` and `<Sample>_GroundTruth.png`
  masks are color-coded RGB renders (one fixed palette color per class on a black background, the exact colors the
  overlays use); the raw class-index maps are exported beside them as `<Sample>_PredictionIndex.png` and
  `<Sample>_GroundTruthIndex.png`, and `ColorLegend.txt` documents every color of the folder.

## Configuration

The phase is driven by the top-level training keys — the grid (`ModelName`, `Optimizer`, `LossFunction`, `Seeds`),
the architecture keys (`BaseChannels`, `Depth`, `UpMode`, `Norm`, `Dropout`, `InputChannels`, `NumClasses`), the
optimization keys (`LearningRate`, `WeightDecay`, `Scheduler`), the hyperparameters (`ImageSize`, `BatchSize`,
`NumEpochs`, `Patience`), the advanced-training switches (`UseAmp`, `AccumulationSteps`, `UseEma`, `MaxGradNorm`,
`SaveEvery`, `ResumeFromCheckpoint`), the augmentation keys (`UseAugmentation`, `GeometricProbability`,
`PhotometricProbability`), the control keys (`JudgeBy`, `MaxPredictionExports`, `OverlayAlpha`,
`NumDatasetSamples`), the experiment
keys (`Device`, `NumWorkers`), and the split keys (`DataSplit.Ratio`, `DataSplit.Seed`). See the
{doc}`Configuration Reference <configuration>` for every key, its default, and its effect.

```{note} Supported architectures
The `ModelName` list accepts the 16 U-Net family architectures built by the HMB Helpers
`PyTorchUNetModelsZoo` factory: `UNet`, `DynamicUNet`, `ResidualUNet`, `AttentionUNet`, `MobileUNet`,
`SEUNet`, `ResidualAttentionUNet`, `MultiResUNet`, `DenseUNet`, `R2UNet`, `ASPPUNet`, `TransUNet`,
`CBAMUNet`, `EfficientUNet`, `BoundaryAwareUNet`, and `VNet`. Every model returns raw logits of shape
`(N, C, H, W)` — one sigmoid channel for the binary task, one softmax channel per class (background
included) for the multi-class task.
```

```{tip} The input size contract
`ImageSize` must be divisible by 16 (the encoders downsample four times); 128, 256, and 512 are safe
values. With `NumClasses: null` the class list is auto-detected from the training masks — binary
masks stored in the 0/255 convention are remapped to 0/1 automatically, soft grayscale masks
(anti-aliased edges, rendered confidence shadings) are binarized with an Otsu threshold, and
several positive labels switch the run to the softmax head.
```

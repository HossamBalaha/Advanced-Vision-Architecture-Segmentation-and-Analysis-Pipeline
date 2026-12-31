# Alternative Study 1 — Model-Zoo Individual Experiments

> Script: [
>
> `AltPhase1_ModelZooIndividualExperiments.py`]
> (https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/AltPhase1_ModelZooIndividualExperiments.py)
> · Configuration: the `ModelZoo`, `Project`, `ResourceMonitoring`, `StatisticalValidation`, and `Visualization`
> sections · Prerequisites: the dataset and the shared training configuration.

## What it does

The model-zoo layer answers the question **"which U-Net variant is the best on my dataset?"** with a fair,
leakage-free protocol: every configured architecture runs as its **own complete individual experiment** through
the same pipeline and the **identical shared training protocol** — the same data split and the same loaders (built
exactly once and reused by every model), the same optimizer (the first `Optimizer` entry), the same loss (the first
`LossFunction` entry), the same seed (the first `Seeds` entry, or `ModelZoo.Seed`), and the same
hyperparameters, all inherited from the existing configuration keys.

No model plays the baseline of another model: the zoo treats every architecture as an equal independent
candidate. Each model then owns its full artifact bundle inside `UNet-<ModelName>/` — the complete Phase 1
training and evaluation set (best checkpoint, resumable last checkpoint, histories, the pixel confusion matrix,
the per-class metrics, the per-sample detailed predictions, and the prediction exports) **plus the
probability-level extras**:

- the **pixel reliability diagram** with its bin table and the pixel ECE,
- the **per-class pixel precision-recall curves**,
- the **foreground score distribution** histogram,
- the **failed-samples table** (every Test sample whose Dice falls below 0.5),
- the **bootstrap confidence interval** of the selection metric (`StatisticalValidation.BootstrapSamples`
  resamples, capped at 2000 for speed, drawn from the exported per-sample prediction tables),
- its own `ZooRunReport.json` and its own **resource profile** (`ResourceProfile.json` + `ResourceLog.csv`,
  written by a per-model `ResourceMonitor` while `ResourceMonitoring.Enabled` is on, with the training,
  evaluation, and probability-export phases timed).

Every model runs inside a continuation guard — one failing architecture is recorded under `FailedModels` of the
study summary and never stops the study. Finally, the zoo layer:

- **Ranks the models** by the mean selection metric (`ModelZoo.SelectionMetric`: `TestDice`, `TestIoU`,
  `TestF1`, or `TestPixelAccuracy`), drawn with the bootstrap confidence whiskers and the Top-K highlight.
- **Resolves the top-K members** (`ModelZoo.TopK`) and exports them as the ordered fusion members of
  {doc}`Alternative Study 2 <alt-phase-02>`.

## When to run it

Before the fusion study — it produces the zoo folder `UNet-ModelZoo_<Timestamp>` that AltPhase 2 consumes. It
stands *outside* the numbered analysis sequence as an alternative track.

## How to run it

```bash
# Full zoo study over the existing ModelName list with the shared seed.
python AltPhase1_ModelZooIndividualExperiments.py

# Optional shared-protocol overrides live in the ModelZoo section of config.pytorch.yaml
# (Models, Seed, SelectionMetric, TopK, OptimizerName, LossFunction, NumEpochs, BatchSize,
#  ImageSize, BaseChannels, LearningRate, Patience, Scheduler, Device);
# every null/empty key inherits the existing top-level configuration above.
```

## Inputs

| Input             | Source                                                                                            |
|-------------------|---------------------------------------------------------------------------------------------------|
| Architecture list | The `ModelName` key (or the `ModelZoo.Models` override)                                           |
| Shared protocol   | The existing top-level training keys (first `Optimizer`/`LossFunction` entries, `NumEpochs`, ...) |
| Dataset           | The `DataDir` directories                                                                         |

## Outputs

The study folder layout (under `Project.ResultsRoot`, or next to the main pipeline's experiment folders when
null):

```text
Results/UNet-ModelZoo_<Timestamp>/
 ├── UNet-<Model>/                     (one complete individual experiment per model)
 │   ├── BestModelCheckpoint.pth       (the best trained checkpoint)
 │   ├── LastCheckpoint.pth.tar        (the resumable payload)
 │   ├── TrainingHistory.json / .pdf   (+ TrainingHistoryDice.pdf)
 │   ├── ConfigUsed.yaml               (the per-model configuration echo)
 │   ├── ZooRunReport.json             (the selection metric + its bootstrap CI + the resource profile)
 │   ├── ResourceProfile.json / ResourceLog.csv
 │   ├── PixelReliabilityDiagram.png + PixelReliabilityBins.csv
 │   ├── PixelPRCurves.png
 │   ├── ScoreDistribution.png
 │   ├── FailedSamples.csv
 │   ├── Val/  Test/                   (the SAME evaluation bundle as the main pipeline:
 │   │                                  metrics JSON, detailed predictions, per-class metrics,
 │   │                                  pixel confusion matrix, and the prediction exports)
 ├── ModelZooRanking.csv / ModelZooRanking.png   (ranked metrics + parameters + bootstrap CIs + Top-K highlight)
 ├── TopKSelection.json                (the resolved top-K members for the fusion study)
 ├── ZooSummary.json                   (the study summary incl. FailedModels)
 ├── MaskClassHistograms.png           (the shared split histograms)
 └── Interpretation.txt
```

## Configuration

The `ModelZoo` section only *overrides* the inherited protocol; every key left null or empty inherits the
existing top-level values. See the {doc}`Configuration Reference <configuration>` for the full `ModelZoo`,
`Project`, `ResourceMonitoring`, `StatisticalValidation`, and `Visualization` entries.

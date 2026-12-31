# Phase 5 — Robustness & Perturbation Analysis

> Script: [
>
> `Phase5_RobustnessPerturbationAnalysis.py`]
> (https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/Phase5_RobustnessPerturbationAnalysis.py)
> · Configuration: the optional `Robustness` section and the shared analysis keys · Prerequisites: a finished
> Phase 1 run and the `RawResults.csv` table of Phase 2B.

## What it does

Phase 5 quantifies how the segmentation quality decays under **controlled imaging corruptions**. For every seed
run of the reference experiment it evaluates the perturbation grid — every configured family at every configured
severity — against the clean baseline and reports the Dice/IoU decay:

- The five HMB perturbation families (each applied to the source image before the standard preprocessing):
    - `gaussian` — additive Gaussian noise with the level as the noise sigma (in the 0–255 intensity units of the
      HMB helper),
    - `brightness` — the brightness scaled by `1 + level`,
    - `jpeg` — JPEG compression with quality `max(1, 95 · (1 − level))`,
    - `speckle` — multiplicative speckle noise with the level as the variance,
    - `contrast` — the contrast scaled by `1 + level`.
- The severity sweep: every family is evaluated at each level of `Robustness.SeverityLevels` (a dimensionless
  fraction mapped to the native helper parameters as above).
- The reported decay: the absolute Dice delta and the relative degradation against the clean baseline, the
  per-family degradation curves, and the severity-by-family heatmap of the relative degradation. The summary
  closes with the most and least affected family at the maximum severity.

The evaluated subset is deterministic: the first `Robustness.MaxSamples` samples of the split in the sorted
dataset file order (the loader order of the unshuffled evaluation splits), and `Robustness.SamplingSeed`
controls the random draws inside the perturbation helpers.

## When to run it

Before trusting a model in any safety-critical or clinical setting. A model whose Dice collapses under mild
noise is not deployment-ready regardless of its clean performance.

## How to run it

```bash
python Phase5_RobustnessPerturbationAnalysis.py
```

## Inputs

| Input                | Source                                                                             |
|----------------------|------------------------------------------------------------------------------------|
| Reference experiment | Resolved from `RawResults.csv` (the `StatMetric`-best record of the `TargetSplit`) |
| Checkpoints          | `BestModelCheckpoint.pth` of every seed run (or `SpecificCheckpointPath`)          |
| Dataset              | The `DataDir` split folders                                                        |

## Outputs

| Output                                                                                                                       | Location                          |
|------------------------------------------------------------------------------------------------------------------------------|-----------------------------------|
| `RobustnessResults.csv` (Perturbation, Severity, MeanDice, MeanIoU, DiceDelta, StdDice, NumSamples + the clean baseline row) | `<Exp>/<Seed>/RobustnessAnalysis` |
| `RobustnessDegradationCurves.png`                                                                                            | `<Exp>/<Seed>/RobustnessAnalysis` |
| `RobustnessHeatmap.png`                                                                                                      | `<Exp>/<Seed>/RobustnessAnalysis` |
| `RobustnessSummary.json`                                                                                                     | `<Exp>/<Seed>/RobustnessAnalysis` |
| `Interpretation.txt`                                                                                                         | `<Exp>/<Seed>/RobustnessAnalysis` |

## Configuration

| Key                         | Default                                                     | Description                                                                          |
|-----------------------------|-------------------------------------------------------------|--------------------------------------------------------------------------------------|
| `Robustness.Perturbations`  | `["gaussian", "brightness", "jpeg", "speckle", "contrast"]` | The perturbation families evaluated (unknown names are skipped with a console note). |
| `Robustness.SeverityLevels` | `[0.1, 0.2, 0.3, 0.4, 0.5]`                                 | The severity levels evaluated per family.                                            |
| `Robustness.MaxSamples`     | `100`                                                       | The maximum number of samples evaluated per combination.                             |
| `Robustness.Subset`         | `"test"`                                                    | The evaluated split (defaults to the shared `TargetSplit`).                          |
| `Robustness.SamplingSeed`   | `42`                                                        | The seed of the perturbation draws.                                                  |
| `Robustness.Dpi`            | `720`                                                       | The figure resolution of the robustness figures.                                     |

Every key defaults to a sensible value, so the whole section can be omitted. See the
{doc}`Configuration Reference <configuration>`.

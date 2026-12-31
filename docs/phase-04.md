# Phase 4 — Pixel Calibration Analysis

> Script: [
>
> `Phase4_PixelCalibrationAnalysis.py`]
> (https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/Phase4_PixelCalibrationAnalysis.py)
> · Configuration: the optional `Calibration` section and the shared analysis keys · Prerequisites: a finished
> Phase 1 run and the `RawResults.csv` table of Phase 2B.

## What it does

Phase 4 evaluates whether the model's **per-pixel confidence aligns with its actual correctness** — the
segmentation counterpart of classifier calibration, measured at the pixel level where the deployment decisions
actually happen. For every seed run of the reference experiment (the `StatMetric`-best record of the
`TargetSplit`), the phase streams the split once and bins the foreground probabilities of every pixel:

- **Reliability diagrams** (`ReliabilityDiagrams.png`) — one panel per foreground class plus the overall pool:
  the binned confidence versus the observed per-bin correctness, exposing overconfidence or underconfidence at
  a glance.
- **ECE, Adaptive ECE, and the Brier score** — per class and overall. The equal-width ECE goes through the HMB
  `ComputeECE` helper, the adaptive variant re-bins the sorted probabilities into equal-mass bins, and the
  Brier score goes through the HMB `ComputeBrierScore` helper.
- **Confidence histograms with the per-bin Dice** (`ConfidenceHistograms.png`) — the pixel mass of every
  confidence bin overlaid with the Dice between the bin-membership mask and the binary ground truth, so a
  confidence band can be read as a segmentation-quality band.

## When to run it

After the grid and Phase 2B — a model with a strong Dice but poor pixel calibration produces confident
boundaries in the wrong place; this phase quantifies exactly that. Pair it with the
{doc}`uncertainty decomposition <phase-13>` for the full uncertainty picture.

## How to run it

```bash
python Phase4_PixelCalibrationAnalysis.py
```

## Inputs

| Input                | Source                                                                             |
|----------------------|------------------------------------------------------------------------------------|
| Reference experiment | Resolved from `RawResults.csv` (the `StatMetric`-best record of the `TargetSplit`) |
| Checkpoints          | `BestModelCheckpoint.pth` of every seed run (or `SpecificCheckpointPath`)          |
| Dataset              | The `DataDir` split folders                                                        |

## Outputs

| Output                                                                                                     | Location                           |
|------------------------------------------------------------------------------------------------------------|------------------------------------|
| `ReliabilityDiagrams.png`                                                                                  | `<Exp>/<Seed>/CalibrationAnalysis` |
| `ConfidenceHistograms.png`                                                                                 | `<Exp>/<Seed>/CalibrationAnalysis` |
| `CalibrationResults.csv` (Class, ECE, AdaptiveECE, Brier, MeanProbability, PixelCount + the `Overall` row) | `<Exp>/<Seed>/CalibrationAnalysis` |
| `CalibrationSummary.json`                                                                                  | `<Exp>/<Seed>/CalibrationAnalysis` |
| `Interpretation.txt`                                                                                       | `<Exp>/<Seed>/CalibrationAnalysis` |

## Configuration

| Key                      | Default  | Description                                                              |
|--------------------------|----------|--------------------------------------------------------------------------|
| `Calibration.Bins`       | `15`     | The number of confidence bins of the diagrams and the ECE.               |
| `Calibration.Dpi`        | `720`    | The figure resolution of the exported figures.                           |
| `TargetSplit`            | `"test"` | The split analyzed.                                                      |
| `SpecificCheckpointPath` | `null`   | An explicit checkpoint override; `null` uses each run's best checkpoint. |

Every key defaults to a sensible value, so the whole section can be omitted. See the
{doc}`Configuration Reference <configuration>`.

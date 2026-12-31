# Phase 11 — Segmentation Error Stability Analysis

> Script: [
>
> `Phase11_SegmentationErrorStabilityAnalysis.py`]
> (https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/Phase11_SegmentationErrorStabilityAnalysis.py)
> · Configuration: the optional `ErrorStability` section and the shared analysis keys · Prerequisites: a finished
> Phase 1 run and the `RawResults.csv` table of Phase 2B.

## What it does

Phase 11 answers the question **"which failures are systematic?"** for the reference experiment. No model is
rebuilt: the phase reads the exported `<Split>DetailedPredictions.csv` table of every seed run, aligns the rows
by sample name, and classifies every aligned sample by its cross-seed failure behavior:

- **`StableCorrect`** — the cross-seed mean Dice reaches the fixed 0.9 boundary.
- **`PersistentFailure`** — the per-sample Dice stays at or below `ErrorStability.FailureThreshold` in at least
  80 percent of the seed runs.
- **`Fluctuating`** — every remaining sample: its quality depends on the seed.

On top of the stability classification the phase exports:

- the **per-seed error-rate profile** (the fraction of aligned samples below the failure threshold per seed);
- the **top failed samples** (the ten worst by mean Dice, with their per-seed Dice columns) — the prime
  candidates for the {doc}`Phase 3B best-vs-worst sheets <phase-03b>` and the
  {doc}`cartography audit <phase-14>`;
- the **mean pixel confusion matrix** derived from the per-seed `<Split>CM.csv` exports, whose top off-diagonal
  pairs are reported as the **top confused class pairs** at the pixel level (`ErrorStability.TopConfusedPairs`).

A single-seed experiment is supported with a clear warning: the stability classes degenerate to the mean-Dice
comparison against the failure threshold.

## When to run it

After the grid and Phase 2B, before any per-sample claim — a fluctuating sample is a different finding than a
persistent failure, and only the persistent ones justify dataset or architecture work.

## How to run it

```bash
python Phase11_SegmentationErrorStabilityAnalysis.py
```

## Inputs

| Input                | Source                                                                             |
|----------------------|------------------------------------------------------------------------------------|
| Reference experiment | Resolved from `RawResults.csv` (the `StatMetric`-best record of the `TargetSplit`) |
| Prediction tables    | The `<Split>DetailedPredictions.csv` of every seed run                             |
| Confusion matrices   | The `<Split>CM.csv` of every seed run                                              |

## Outputs

| Output                       | Location                       |
|------------------------------|--------------------------------|
| `SampleStability.csv`        | `<Exp>/ErrorStabilityAnalysis` |
| `StabilityDistribution.png`  | `<Exp>/ErrorStabilityAnalysis` |
| `ErrorRateProfile.png`       | `<Exp>/ErrorStabilityAnalysis` |
| `TopFailedSamples.csv`       | `<Exp>/ErrorStabilityAnalysis` |
| `TopConfusedPairs.csv`       | `<Exp>/ErrorStabilityAnalysis` |
| `ErrorStabilitySummary.json` | `<Exp>/ErrorStabilityAnalysis` |
| `Interpretation.txt`         | `<Exp>/ErrorStabilityAnalysis` |

## Configuration

| Key                               | Default  | Description                                                                     |
|-----------------------------------|----------|---------------------------------------------------------------------------------|
| `ErrorStability.FailureThreshold` | `0.5`    | The mean-Dice level below which a sample counts as a failed segmentation.       |
| `ErrorStability.TopConfusedPairs` | `10`     | The number of top confused class pairs reported from the mean confusion matrix. |
| `ErrorStability.Dpi`              | `720`    | The figure resolution of the exported figures.                                  |
| `TargetSplit`                     | `"test"` | The split whose prediction tables are aligned.                                  |
| `StatMetric`                      | `"Dice"` | The metric resolving the reference experiment.                                  |

Every key defaults to a sensible value, so the whole section can be omitted. See the
{doc}`Configuration Reference <configuration>`.

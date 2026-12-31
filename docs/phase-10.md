# Phase 10 — Threshold Optimization Analysis

> Script: [
>
> `Phase10_ThresholdOptimizationAnalysis.py`]
> (https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/Phase10_ThresholdOptimizationAnalysis.py)
> · Configuration: the optional `ThresholdAnalysis` section and the shared analysis keys · Prerequisites: a
> finished Phase 1 run and the `RawResults.csv` table of Phase 2B.

## What it does

Phase 10 is a **post-hoc per-class decision-threshold analysis**: it turns the predicted probability volumes
into an actionable per-class operating point. One probability scale per class is tuned on the tuning split
(`ThresholdAnalysis.TuningSplit`, the validation split by default) through a **coordinate-ascent search** over
the candidate grid (`ThresholdAnalysis.ScaleGrid`), maximizing the per-sample `StatMetric` of the Phase 1 engine
averaged over the split; the tuned scales are then applied to the `TargetSplit` and compared against the plain
argmax baseline.

The semantics of the scales: values below 1.0 **suppress** a class and values above 1.0 **boost** it —
typically lifting the recall of minority structures at a small precision cost, exactly the operating-point
question left open by the {doc}`Phase 7 precision-recall curves <phase-07>`. The multi-class task multiplies
every class probability channel by its scale and takes the per-pixel argmax; the binary task applies the single
foreground scale to the sigmoid probability before the fixed 0.5 threshold.

Every seed run of the reference experiment reports:

- the tuning-split and target-split objective before and after the tuning, with the full coordinate-ascent
  trajectory;
- the per-sample tuned-versus-baseline comparison table;
- the paired bootstrap confidence interval of the mean target improvement (`ThresholdAnalysis.BootstrapSamples`
  resamples), plus the paired t-test and the Wilcoxon signed-rank test;
- the per-class Dice and IoU profiles before and after the tuning, with the improvement figure.

```{warning} Memory note
The phase caches every per-sample probability volume of both splits in memory — roughly
`numSamples × numChannels × H × W × 4` bytes (about 3 GB for one thousand 512×512 three-class volumes). Keep
the splits bounded or raise the machine's memory for large images.
```

## When to run it

After the grid, when the class imbalance (or a specific cost matrix) makes the argmax rule the wrong operating
point.

## How to run it

```bash
python Phase10_ThresholdOptimizationAnalysis.py
```

## Inputs

| Input                | Source                                                                             |
|----------------------|------------------------------------------------------------------------------------|
| Reference experiment | Resolved from `RawResults.csv` (the `StatMetric`-best record of the `TargetSplit`) |
| Checkpoints          | `BestModelCheckpoint.pth` of every seed run (or `SpecificCheckpointPath`)          |
| Dataset              | The `DataDir` split folders (tuning and target splits are both streamed)           |

## Outputs

| Output                          | Location                         |
|---------------------------------|----------------------------------|
| `LearnedScales.json`            | `<Exp>/<Seed>/ThresholdAnalysis` |
| `ThresholdTuningTrajectory.csv` | `<Exp>/<Seed>/ThresholdAnalysis` |
| `TuningVsBaseline.csv`          | `<Exp>/<Seed>/ThresholdAnalysis` |
| `TuningImprovement.png`         | `<Exp>/<Seed>/ThresholdAnalysis` |
| `ThresholdSummary.json`         | `<Exp>/<Seed>/ThresholdAnalysis` |
| `Interpretation.txt`            | `<Exp>/<Seed>/ThresholdAnalysis` |

## Configuration

| Key                                        | Default                            | Description                                                               |
|--------------------------------------------|------------------------------------|---------------------------------------------------------------------------|
| `ThresholdAnalysis.TuningSplit`            | `"val"`                            | The split whose probability volumes tune the per-class scales.            |
| `ThresholdAnalysis.ScaleGrid`              | `[0.5, 0.75, 1.0, 1.25, 1.5, 2.0]` | The candidate scale grid searched per class (1.0 = the argmax baseline).  |
| `ThresholdAnalysis.CoordinateAscentPasses` | `2`                                | The number of full coordinate-ascent sweeps (stops early when converged). |
| `ThresholdAnalysis.BootstrapSamples`       | `1000`                             | The number of paired bootstrap resamples of the target improvement.       |
| `ThresholdAnalysis.BootstrapSeed`          | `42`                               | The seed controlling the bootstrap resampling.                            |
| `ThresholdAnalysis.Dpi`                    | `720`                              | The figure resolution of the exported figures.                            |
| `CrossStatAlpha`                           | `0.05`                             | The significance level of the improvement interval.                       |

Every key defaults to a sensible value, so the whole section can be omitted. See the
{doc}`Configuration Reference <configuration>`.

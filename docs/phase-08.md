# Phase 8 — Cross-Experiment Statistical Analysis

> Script: [
>
> `Phase8_CrossExperimentStatisticalAnalysis.py`]
> (https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/Phase8_CrossExperimentStatisticalAnalysis.py)
> · Configuration: the shared `CrossStat*` keys · Prerequisites: the `RawResults.csv` table of Phase 2B.

## What it does

Phase 8 is the statistical pass over the **whole experiment grid**: the seed runs of every experiment on the
`TargetSplit` are grouped per experiment name, the configured `StatMetric` column is resolved to its raw column
(`Dice` → `MeanDice`, `IoU` → `MeanIoU`, `F1` → `Weighted F1`, `PixelAccuracy` → `Micro Accuracy`, with
`MeanDice` as the fallback), and the metric is analyzed in four steps:

1. **Descriptive statistics per experiment** — the mean, median, and standard deviation of the seed values plus
   the bootstrap confidence interval of the mean (`CrossExperimentStats.csv`).
2. **The per-experiment distribution figure** (`MetricDistributions.png`) — every experiment as a half-violin (Gaussian
   KDE), a styled box layer, and the jittered individual seed runs on the same axis.
3. **The paired significance tests** (`PairwiseTests.csv`) — over every ordered experiment pair sharing at least
   two paired seed runs: the paired t-test and the Wilcoxon signed-rank test (both through the HMB statistical
   helpers), the paired Cohen's d effect size, the Benjamini-Hochberg corrected p-values, and the significance
   flag at `CrossStatAlpha`. Pairs with fewer than two shared seed runs are skipped and counted.
4. **The normality battery** on every experiment carrying at least three seed values, recorded in the summary.

## When to run it

After the grid and Phase 2B, before quoting any experiment comparison — the paired tests are the difference
between "model A scored higher" and "model A scored significantly higher on this dataset". The
{doc}`Phase 12 ablation decomposition <phase-12>` builds on the same table for the factor-level view.

## How to run it

```bash
python Phase8_CrossExperimentStatisticalAnalysis.py
```

## Inputs

| Input         | Source                                          |
|---------------|-------------------------------------------------|
| Results table | `RawResults.csv` at the results root (Phase 2B) |

## Outputs

| Output                        | Location                                  |
|-------------------------------|-------------------------------------------|
| `CrossExperimentStats.csv`    | `<ResultsRoot>/CrossExperimentStatistics` |
| `PairwiseTests.csv`           | `<ResultsRoot>/CrossExperimentStatistics` |
| `MetricDistributions.png`     | `<ResultsRoot>/CrossExperimentStatistics` |
| `CrossExperimentSummary.json` | `<ResultsRoot>/CrossExperimentStatistics` |
| `Interpretation.txt`          | `<ResultsRoot>/CrossExperimentStatistics` |

## Configuration

| Key                         | Default  | Description                                                                                                                   |
|-----------------------------|----------|-------------------------------------------------------------------------------------------------------------------------------|
| `TargetSplit`               | `"test"` | The split whose records are filtered from `RawResults.csv`.                                                                   |
| `StatMetric`                | `"Dice"` | The analyzed metric, mapped to its raw column.                                                                                |
| `CrossStatBootstrap`        | `true`   | Bootstrap the seed values into a confidence interval of the mean per experiment.                                              |
| `CrossStatBootstrapSamples` | `1000`   | The number of bootstrap resamples (clamped to the HMB helper minimum of 100 when set lower).                                  |
| `CrossStatBootstrapSeed`    | `42`     | The shared bootstrap seed (shared across experiments for pairing).                                                            |
| `CrossStatAlpha`            | `0.05`   | The significance level of the intervals and the tests.                                                                        |
| `CrossStatPredictionFile`   | `null`   | An optional explicit per-sample metrics filename inside the split folder; `null` auto-detects the detailed prediction tables. |
| `Visualization.Dpi`         | `720`    | The figure resolution of the distribution figure.                                                                             |

The phase carries no dedicated section of its own. See the {doc}`Configuration Reference <configuration>`.

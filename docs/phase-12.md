# Phase 12 — Ablation Effect Decomposition

> Script: [
>
> `Phase12_AblationEffectDecomposition.py`]
> (https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/Phase12_AblationEffectDecomposition.py)
> · Configuration: the optional `AblationEffect` section · Prerequisites: the `RawResults.csv` table of Phase 2B.

## What it does

Phase 12 decomposes the experiment grid into **clean single-factor effects** through matched pairs. The records
of the `TargetSplit` are grouped into **matched contexts** — unique combinations of every configured factor —
and within one context every factor except the studied one is identical, so comparing two factor values inside
the same context isolates the marginal effect of that single factor (the batch size being the shared context of
every experiment, the default factors are `ModelName`, `OptimizerName`, and `LossFunction`).

For every matched factor pair:

- the seed runs are **paired by their run names**, and the per-seed metric deltas (`valueB − valueA`) are
  averaged into the mean delta;
- the HMB bootstrap helper resamples the paired deltas into a **confidence interval of the mean effect**
  (`AblationEffect.BootstrapSamples` resamples with `AblationEffect.BootstrapSeed`), and the comparison is
  flagged significant when the interval excludes zero;
- comparisons sharing fewer than `AblationEffect.MinSeedsForCI` seed runs keep their mean delta but are
  reported **without** a confidence interval and never flagged significant.

The phase closes with one **forest plot per factor** (`AblationForest_<Factor>.png`, every comparison as a
delta marker with its interval), the **pooled means of every factor value**
(`AblationPooledMeans.png`), the comparison table, the summary, and the interpretation text. A grid with no
matched pair at all fails with an explicit error explaining what a matched context requires.

## When to run it

After the grid and Phase 2B, whenever the grid varies more than one factor — it converts "the DiceBCE runs
scored higher" into "switching CrossEntropy to DiceBCE, with everything else fixed, changed the mean Dice by
this much (95% bootstrap interval)".

## How to run it

```bash
python Phase12_AblationEffectDecomposition.py
```

## Inputs

| Input         | Source                                          |
|---------------|-------------------------------------------------|
| Results table | `RawResults.csv` at the results root (Phase 2B) |

## Outputs

| Output                                         | Location                               |
|------------------------------------------------|----------------------------------------|
| `AblationComparisons.csv`                      | `<ResultsRoot>/AblationEffectAnalysis` |
| `AblationForest_<Factor>.png` (one per factor) | `<ResultsRoot>/AblationEffectAnalysis` |
| `AblationPooledMeans.png`                      | `<ResultsRoot>/AblationEffectAnalysis` |
| `AblationSummary.json`                         | `<ResultsRoot>/AblationEffectAnalysis` |
| `Interpretation.txt`                           | `<ResultsRoot>/AblationEffectAnalysis` |

## Configuration

| Key                               | Default                                                       | Description                                                                                        |
|-----------------------------------|---------------------------------------------------------------|----------------------------------------------------------------------------------------------------|
| `AblationEffect.Factors`          | `["ModelName", "OptimizerName", "BatchSize", "LossFunction"]` | The experiment-grid factors studied by the decomposition (the factor columns of `RawResults.csv`). |
| `AblationEffect.MinSeedsForCI`    | `2`                                                           | The minimum number of shared seed runs a comparison needs for a bootstrap confidence interval.     |
| `AblationEffect.BootstrapSamples` | `1000`                                                        | The number of bootstrap resamples of the mean paired deltas.                                       |
| `AblationEffect.BootstrapSeed`    | `42`                                                          | The seed controlling the bootstrap resampling.                                                     |
| `AblationEffect.Dpi`              | `720`                                                         | The figure resolution of the exported figures.                                                     |
| `TargetSplit`                     | `"test"`                                                      | The split whose records are decomposed.                                                            |
| `StatMetric`                      | `"Dice"`                                                      | The metric column decomposed (mapped to its raw column).                                           |
| `CrossStatAlpha`                  | `0.05`                                                        | The significance level of the confidence intervals.                                                |

Every key defaults to a sensible value, so the whole section can be omitted. See the
{doc}`Configuration Reference <configuration>`.

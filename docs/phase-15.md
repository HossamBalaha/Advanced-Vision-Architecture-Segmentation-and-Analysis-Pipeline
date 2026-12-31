# Phase 15 — Selective Prediction & Risk-Coverage

> Script: [
>
> `Phase15_SelectivePredictionRiskCoverage.py`]
> (https://github.com/HossamBalaha/Advanced-Vision-Architecture-and-Analysis-Pipeline/blob/master/Phase15_SelectivePredictionRiskCoverage.py)
> · Configuration: the optional `SelectivePrediction` section and the shared `CrossStat*` keys · Prerequisites:
> a finished Phase 1 run and the `RawResults.csv` table of Phase 2B.

## What it does

Phase 15 measures **how much the model earns by abstaining**: the selective-prediction analysis of the reference
experiment. No model is rebuilt — the phase is driven entirely by the exported per-sample prediction tables.
For every seed run of the `StatMetric`-best experiment:

- the `TargetSplit` samples are ranked by the **model confidence** (the exported mean foreground probability of
  the predicted regions);
- the coverage of the most-confident prefix sweeps from zero to one, and the **selective risk** of every prefix
  is `1 − mean per-sample Dice` of the covered samples;
- the **risk-coverage curve** of the seed run is reported together with the **oracle curve** of the ideal
  Dice ordering — the gap between the two curves is the confidence quality;
- the **AURC** (area under the risk-coverage curve) and the **E-AURC** (the oracle AURC) integrate the curves
  through a self-contained composite trapezoid implementation, together with the AURC ratio of the actual
  against the oracle ordering;
- the **minimal coverage reaching every configured target Dice level** is resolved per seed run
  (`SelectivePrediction.TargetDice`), and the **retention profile** at the strictest attainable target shows
  the Dice distribution of the samples that stay covered versus the ones a selective system would reject;
- a per-seed **bootstrap confidence interval of the AURC** over the target sample indices is added when the
  shared bootstrap gate is enabled (`CrossStatBootstrap`).

## When to run it

After the grid and Phase 2B, whenever a downstream consumer can route low-confidence cases to a human or a
second system — the phase tells you the coverage price of every quality target.

## How to run it

```bash
python Phase15_SelectivePredictionRiskCoverage.py
```

## Inputs

| Input                | Source                                                                             |
|----------------------|------------------------------------------------------------------------------------|
| Reference experiment | Resolved from `RawResults.csv` (the `StatMetric`-best record of the `TargetSplit`) |
| Prediction tables    | The `<Split>DetailedPredictions.csv` of every seed run                             |

## Outputs

| Output                                                                  | Location                            |
|-------------------------------------------------------------------------|-------------------------------------|
| `SelectivePrediction.csv` (Seed, AURC, EAURC, AurcRatio)                | `<Exp>/SelectivePredictionAnalysis` |
| `CoverageTargets.csv` (Seed, TargetDice, MinimalCoverage, AchievedDice) | `<Exp>/SelectivePredictionAnalysis` |
| `RiskCoverageCurves.png` (model + oracle curves)                        | `<Exp>/SelectivePredictionAnalysis` |
| `RetentionProfile.png`                                                  | `<Exp>/SelectivePredictionAnalysis` |
| `SelectiveSummary.json`                                                 | `<Exp>/SelectivePredictionAnalysis` |
| `Interpretation.txt`                                                    | `<Exp>/SelectivePredictionAnalysis` |

## Configuration

| Key                              | Default              | Description                                                     |
|----------------------------------|----------------------|-----------------------------------------------------------------|
| `SelectivePrediction.TargetDice` | `[0.99, 0.95, 0.90]` | The target mean-Dice levels whose minimal coverage is resolved. |
| `SelectivePrediction.Dpi`        | `720`                | The figure resolution of the exported figures.                  |
| `TargetSplit`                    | `"test"`             | The split whose prediction tables are ranked.                   |
| `CrossStatBootstrap`             | `true`               | The gate of the per-seed AURC bootstrap interval.               |
| `CrossStatBootstrapSamples`      | `1000`               | The number of AURC bootstrap resamples.                         |
| `CrossStatBootstrapSeed`         | `42`                 | The shared bootstrap seed.                                      |
| `CrossStatAlpha`                 | `0.05`               | The significance level of the AURC interval.                    |

Every key defaults to a sensible value, so the whole section can be omitted. See the
{doc}`Configuration Reference <configuration>`.

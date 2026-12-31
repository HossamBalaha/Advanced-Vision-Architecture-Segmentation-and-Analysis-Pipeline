# Phase 16 — Accuracy-Efficiency Pareto Front

> Script: [
>
> `Phase16_AccuracyEfficiencyParetoFront.py`]
> (https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/Phase16_AccuracyEfficiencyParetoFront.py)
> · Configuration: the optional `EfficiencyPareto` section and the shared analysis keys · Prerequisites: the
> `RawResults.csv` table of Phase 2B (the {doc}`Phase 9 profiling table <phase-09>` is consumed when present).

## What it does

Phase 16 resolves the **accuracy-versus-efficiency trade-off** across the models of the grid. The phase merges
two inputs per model:

- the **accuracy input** — the cross-seed distribution of `RawResults.csv` on the `TargetSplit`: the mean and
  the standard deviation of the `StatMetric` objective mapped to its raw column (`Dice` → `MeanDice`,
  `IoU` → `MeanIoU`, `F1` → `Weighted F1`, `PixelAccuracy` → `Micro Accuracy`, with `MeanDice` as the
  fallback);
- the **efficiency input** — the Phase 9 table `EfficiencyProfiling.csv`; when the table is missing, or a model
  of the grid is absent from it, the same profiling protocol runs **inline** instead of failing.

The merged table powers three analyses:

1. **The Pareto front per efficiency dimension** — a model is dominated when another model reaches at least the
   same accuracy while consuming at most the same cost with at least one strict improvement
   (`ParetoFront_<Dimension>.png` per configured dimension, with the front members highlighted).
2. **The efficiency-ratio rankings** — the metric per millisecond of latency, per GFLOP, per million
   parameters, and per megabyte of memory (`EfficiencyRatios.csv` / `EfficiencyRatios.png`): the "quality per
   unit cost" view that ranks small architectures against large ones.
3. **The merged table itself** (`ParetoTable.csv`) — one row per model with the accuracy statistics and every
   configured efficiency dimension, the input of any further selection study.

`InferenceSamplesPerSec` is a known throughput column of the profiling table, but a larger value is better, so
it is not a Pareto-minimized cost and stays out of the default dimension list.

## When to run it

After the grid, Phase 2B, and Phase 9 — whenever the architecture choice is constrained by a latency, memory,
or energy budget rather than by accuracy alone.

## How to run it

```bash
python Phase16_AccuracyEfficiencyParetoFront.py
```

## Inputs

| Input             | Source                                                                                          |
|-------------------|-------------------------------------------------------------------------------------------------|
| Results table     | `RawResults.csv` at the results root (Phase 2B)                                                 |
| Profiling table   | `<ResultsRoot>/EfficiencyProfiling/EfficiencyProfiling.csv` (Phase 9), or the inline re-profile |
| Architecture keys | `ImageSize`, `InputChannels`, `BaseChannels`, `Depth`, ... for the inline profiling             |

## Outputs

| Output                                                       | Location                                 |
|--------------------------------------------------------------|------------------------------------------|
| `ParetoTable.csv`                                            | `<ResultsRoot>/EfficiencyParetoAnalysis` |
| `ParetoFront_<Dimension>.png` (one per configured dimension) | `<ResultsRoot>/EfficiencyParetoAnalysis` |
| `EfficiencyRatios.csv`                                       | `<ResultsRoot>/EfficiencyParetoAnalysis` |
| `EfficiencyRatios.png`                                       | `<ResultsRoot>/EfficiencyParetoAnalysis` |
| `ParetoSummary.json`                                         | `<ResultsRoot>/EfficiencyParetoAnalysis` |
| `Interpretation.txt`                                         | `<ResultsRoot>/EfficiencyParetoAnalysis` |

## Configuration

| Key                                         | Default                                                                 | Description                                                                        |
|---------------------------------------------|-------------------------------------------------------------------------|------------------------------------------------------------------------------------|
| `EfficiencyPareto.Dimensions`               | `["AverageLatencyMs", "TotalGFLOPs", "ParameterCount", "PeakMemoryMb"]` | The efficiency dimensions of the Pareto fronts (columns of the profiling outputs). |
| `EfficiencyPareto.LatencyWarmupIterations`  | `10`                                                                    | The warmup passes of the inline latency re-measurement.                            |
| `EfficiencyPareto.LatencyMeasureIterations` | `100`                                                                   | The timed passes of the inline latency re-measurement.                             |
| `EfficiencyPareto.Dpi`                      | `720`                                                                   | The figure resolution of the exported figures.                                     |
| `TargetSplit`                               | `"test"`                                                                | The split of the accuracy distribution.                                            |
| `StatMetric`                                | `"Dice"`                                                                | The accuracy objective mapped to its raw column.                                   |

Every key defaults to a sensible value, so the whole section can be omitted. See the
{doc}`Configuration Reference <configuration>`.

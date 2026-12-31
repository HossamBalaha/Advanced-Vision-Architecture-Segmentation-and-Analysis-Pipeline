# Phase 2B — Aggregate Multi-Trial Experiment Results

> Script: [
>
> `Phase2B_CollectMultiTrialsExperimentsResults.py`]
> (https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/Phase2B_CollectMultiTrialsExperimentsResults.py)
> · Configuration: top-level path keys · Prerequisites: at least one finished Phase 1 experiment.

## What it does

Phase 2B turns the per-run metric JSONs of the grid into the two tables the rest of the pipeline reads:

- **`RawResults.csv`** — the factor-encoded long table: one row per experiment and seed run, with the
  columns `ExperimentName`, `RunName`, `SplitName`, `ModelName`, `OptimizerName`, `BatchSize`, `LossFunction`
  (all parsed from the `Seg-<Model>-<Optimizer>-<BatchSize>-<Loss>/Seed-<N>` folder names) followed by the
  segmentation metrics `MeanDice`, `MeanIoU`, `Weighted F1`, `Macro F1`, `Micro Accuracy`, and `Macro MCC`. Each
  run contributes the metrics of the first split file found (Test, then Val, then Train), with `SplitName`
  recording the split the row carries — in practice the Test split, which is the default `TargetSplit` of the
  analysis phases. The values are kept per run — nothing is averaged.
- **`AggregatedResultsSummary.csv`** — the per-experiment summary: every target metric as a
  `"mean ± std"` string across the experiment's seed runs (a single-run experiment reports a zero standard
  deviation).

`RawResults.csv` is the resolution table every analysis phase starts from: the reference experiment of Phases
3–17 is the `StatMetric`-best record of the `TargetSplit` read from this table, and the cross-experiment,
ablation, and Pareto phases consume it directly.

## When to run it

After Phase 2A and before any analysis phase (3–17) — the phases raise an explicit
`RawResults.csv not found` error pointing back here when the table is missing.

## How to run it

```bash
# Aggregate multi-trial results to compute mean ± standard deviation across seeds.
python Phase2B_CollectMultiTrialsExperimentsResults.py
```

## Inputs

| Input              | Source                                                               |
|--------------------|----------------------------------------------------------------------|
| Experiment folders | The `OutputDir`-rooted `Seg-*/Seed-*` directories written by Phase 1 |
| Metrics files      | The `<Split>/<Split>EvaluationMetrics.json` of every run             |

## Outputs

| Output                         | Location     |
|--------------------------------|--------------|
| `RawResults.csv`               | Results root |
| `AggregatedResultsSummary.csv` | Results root |

## Configuration

The phase reads the same top-level `OutputDir` key as the training grid to locate the experiment folders; it
carries no additional knobs. See the {doc}`Configuration Reference <configuration>` for the path keys.

```{note} Direct split folders are handled
The collector also accepts experiments whose `Train`/`Val`/`Test` folders sit directly under the experiment
folder (no seed nesting) — useful for single-run studies — while the standard seed-nested layout remains the
default.
```

# Phase 2A — Collect Individual Experiment Results

> Script: [
>
> `Phase2A_CollectIndividualExperimentsResults.py`]
> (https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/Phase2A_CollectIndividualExperimentsResults.py)
> · Configuration: top-level path keys · Prerequisites: at least one finished Phase 1 experiment.

## What it does

Phase 2A walks the experiment folders produced by the training grid and collects the per-experiment metrics into
two consolidated CSV tables at the results root:

- `ValResults.csv` — the validation-split metrics of every experiment.
- `TestResults.csv` — the test-split metrics of every experiment.

Every experiment contributes its folder-level rows plus one row per seed run (each carrying its `RunName`), and
each row carries the grid factors parsed from the folder name (`ModelName`, `OptimizerName`, `BatchSize`,
`LossFunction`) merged with the scalar metrics of the corresponding
`<Split>EvaluationMetrics.json` (converted to the CamelCase key convention) — so the tables are directly
analyzable in any spreadsheet or statistical tool.

## When to run it

After the main pipeline (and after any additional seeds are appended). It is the first half of the aggregation
pair — run it before Phase 2B, which builds the factor-encoded long table the analysis phases resolve.

## How to run it

```bash
# Collect metrics from all experiment folders into consolidated CSVs.
python Phase2A_CollectIndividualExperimentsResults.py
```

## Inputs

| Input              | Source                                                                                                     |
|--------------------|------------------------------------------------------------------------------------------------------------|
| Experiment folders | The `OutputDir`-rooted `Seg-*/Seed-*` directories written by Phase 1                                       |
| Metrics files      | The `Val/ValEvaluationMetrics.json` and `Test/TestEvaluationMetrics.json` of every experiment and seed run |

## Outputs

| Output            | Location     |
|-------------------|--------------|
| `ValResults.csv`  | Results root |
| `TestResults.csv` | Results root |

## Configuration

The phase reads the same top-level `OutputDir` key as the training grid to locate the experiment folders (the
results root is the parent of `OutputDir`); it carries no additional knobs. See the
{doc}`Configuration Reference <configuration>` for the path keys.

```{note} Idempotent collection
Re-running the collector rewrites the CSVs from the folders on disk (an existing table is removed before the
new one is written), so it is safe to run it any number of times as seeds are added.
```

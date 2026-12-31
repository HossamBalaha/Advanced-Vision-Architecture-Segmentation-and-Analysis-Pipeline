# Phase 9 — Inference Efficiency Profiling

> Script: [
>
> `Phase9_InferenceEfficiencyProfiling.py`]
> (https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/Phase9_InferenceEfficiencyProfiling.py)
> · Configuration: the model keys and the latency keys of the `EfficiencyPareto` section · Prerequisites: none
> beyond the configuration (the phase profiles fresh architectures, no checkpoints are read).

## What it does

Phase 9 profiles the **inference efficiency of every configured architecture**. The trained checkpoints are
deliberately ignored — the efficiency of an architecture does not depend on its trained weights — so the phase
builds one fresh model per `ModelName` entry through the frozen Phase 1 factory and measures it on the
configured device with a dummy input batch of shape `(1, InputChannels, ImageSize, ImageSize)`:

- **Parameter count** — the trainable parameter total of the architecture.
- **Inference cost** — the GFLOPs of one forward pass.
- **Latency and throughput** — the average latency in milliseconds and the samples per second.
- **Memory footprint** — the peak inference memory and the training memory estimate in megabytes.

Two validation guards protect the table against silent profiler failures: a zero or non-finite HMB latency is
re-measured locally with the `MeasureLatency` harness (`EfficiencyPareto.LatencyWarmupIterations` warmup passes
and `EfficiencyPareto.LatencyMeasureIterations` timed passes, stamped `LocalMeasureLatency`, with the raw HMB
value kept in `HmbAverageLatencyMs`), and an unusable inference cost is recounted with the thop-based
`ComputeProfileFLOPs` helper (stamped `ThopFallback`).

The output table feeds the {doc}`Phase 16 accuracy-efficiency Pareto analysis <phase-16>` directly.

## When to run it

Before any architecture-selection decision, and always before Phase 16 — the Pareto phase reads this table and
falls back to an inline re-profile only when a model is missing from it.

## How to run it

```bash
python Phase9_InferenceEfficiencyProfiling.py
```

## Inputs

| Input             | Source                                                                             |
|-------------------|------------------------------------------------------------------------------------|
| Architecture grid | The `ModelName` list of `config.pytorch.yaml`                                      |
| Shape keys        | `ImageSize`, `InputChannels`, `BaseChannels`, `Depth`, `UpMode`, `Norm`, `Dropout` |

## Outputs

| Output                                                                                                                                                      | Location                            |
|-------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------|
| `EfficiencyProfiling.csv` (ModelName, ParameterCount, TotalGFLOPs, AverageLatencyMs, InferenceSamplesPerSec, PeakMemoryMb, TrainingMemoryMb, LatencySource) | `<ResultsRoot>/EfficiencyProfiling` |
| `LatencyVsGFLOPs.png`                                                                                                                                       | `<ResultsRoot>/EfficiencyProfiling` |
| `ParameterCountComparison.png`                                                                                                                              | `<ResultsRoot>/EfficiencyProfiling` |
| `EfficiencySummary.json`                                                                                                                                    | `<ResultsRoot>/EfficiencyProfiling` |
| `Interpretation.txt`                                                                                                                                        | `<ResultsRoot>/EfficiencyProfiling` |

## Configuration

| Key                                         | Default             | Description                                                      |
|---------------------------------------------|---------------------|------------------------------------------------------------------|
| `ModelName`                                 | the configured list | The profiled architecture grid (validated against the registry). |
| `EfficiencyPareto.LatencyWarmupIterations`  | `10`                | The warmup forward passes of the local latency re-measurement.   |
| `EfficiencyPareto.LatencyMeasureIterations` | `100`               | The timed forward passes of the local latency re-measurement.    |
| `EfficiencyPareto.Dpi`                      | `720`               | The figure resolution of the exported figures.                   |

See the {doc}`Configuration Reference <configuration>` for the model keys that define the profiled shapes.

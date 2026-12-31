# Phase 3A — Segmentation Interpretation Visualizations

> Script: [
>
> `Phase3A_SegmentationInterpretationVisualizations.py`]
> (https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/Phase3A_SegmentationInterpretationVisualizations.py)
> · Configuration: the optional `Interpretation` section and the shared analysis keys · Prerequisites: a finished
> Phase 1 run and the `RawResults.csv` table of Phase 2B.

## What it does

Phase 3A exports the **per-sample interpretation sheets** of the reference experiment: for every sample of the
`TargetSplit` it renders the five-panel view — the original image, the color-coded ground-truth mask, the
color-coded predicted mask, the blended overlay, and the color-coded error map (green true positives, red false
positives, blue false negatives) — under a metric block of the per-sample Dice, IoU, precision, recall, F1,
boundary F1, and mean foreground probability.

The phase processes **every seed run** of the reference experiment (the `StatMetric`-best record of the
`TargetSplit` in `RawResults.csv`): each run's model is rebuilt from its `ConfigUsed.yaml`, loaded from its best
checkpoint, and streamed over the split once. A failing seed run is reported and skipped; the phase fails only
when every seed run fails.

Alongside the sheets, the phase exports the raw predicted and ground-truth label-index maps (one PNG per sample,
the exact tensors the metrics were computed on) and the complete per-sample metric table of the whole split —
including the samples beyond the export budget.

## When to run it

After the grid and Phase 2B, whenever you need the sample-level visual evidence of what the model predicts —
case studies, qualitative figures, and the follow-up inspection of the failure samples surfaced by the
{doc}`Phase 11 error stability <phase-11>` and {doc}`Phase 14 cartography <phase-14>` analyses.

## How to run it

```bash
python Phase3A_SegmentationInterpretationVisualizations.py
```

## Inputs

| Input                | Source                                                                                                                          |
|----------------------|---------------------------------------------------------------------------------------------------------------------------------|
| Reference experiment | Resolved from `RawResults.csv` (the `StatMetric`-best record of the `TargetSplit`)                                              |
| Checkpoints          | `BestModelCheckpoint.pth` of every seed run (or `SpecificCheckpointPath`)                                                       |
| Dataset              | The `DataDir` split folders (a flat `Images`/`Masks` layout resolves through the `SegSplit` sibling folder of the training run) |

## Outputs

Every seed run writes its own bundle under `<Exp>/<Seed>/InterpretationVisualizations/`:

| Output                                                                                                 | Location                                    |
|--------------------------------------------------------------------------------------------------------|---------------------------------------------|
| `Sheets/<Sample>_Sheet.png` (the five-panel sheet)                                                     | `<Exp>/<Seed>/InterpretationVisualizations` |
| `Masks/<Sample>_Prediction.png`, `Masks/<Sample>_GroundTruth.png` (the color-coded RGB masks)          | `<Exp>/<Seed>/InterpretationVisualizations` |
| `Masks/<Sample>_PredictionIndex.png`, `Masks/<Sample>_GroundTruthIndex.png` (the raw class-index maps) | `<Exp>/<Seed>/InterpretationVisualizations` |
| `ColorLegend.txt` (the color legend of the panels and mask files)                                      | `<Exp>/<Seed>/InterpretationVisualizations` |
| `InterpretationSummary.csv` (per-sample metric table of the whole split)                               | `<Exp>/<Seed>/InterpretationVisualizations` |
| `Interpretation.txt` (the plain-text interpretation report)                                            | `<Exp>/<Seed>/InterpretationVisualizations` |

## Configuration

| Key                         | Default  | Description                                                                        |
|-----------------------------|----------|------------------------------------------------------------------------------------|
| `Interpretation.MaxSamples` | `20`     | The sheet/mask export budget per split (`null` exports every sample).              |
| `Interpretation.Dpi`        | `720`    | The figure resolution of the sheets.                                               |
| `OverlayAlpha`              | `0.45`   | The opacity of the blended overlay panel.                                          |
| `TargetSplit`               | `"test"` | The split interpreted (the per-sample tables cover it end to end).                 |
| `SpecificCheckpointPath`    | `null`   | An explicit checkpoint override; `null` uses each run's `BestModelCheckpoint.pth`. |

Every key defaults to a sensible value, so the whole section can be omitted. See the
{doc}`Configuration Reference <configuration>`.

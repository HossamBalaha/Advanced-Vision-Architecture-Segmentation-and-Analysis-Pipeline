# Phase 3B — Advanced Interpretation On Dataset

> Script: [
>
> `Phase3B_AdvancedInterpretationOnDataset.py`]
> (https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/Phase3B_AdvancedInterpretationOnDataset.py)
> · Configuration: the optional `Interpretation` section and the shared analysis keys · Prerequisites: a finished
> Phase 1 run and the `RawResults.csv` table of Phase 2B.

## What it does

Phase 3B is the **dataset-wide interpretation pass** of the reference experiment. For every seed run of the
`StatMetric`-best experiment it streams the whole `TargetSplit` once and then exports three views of the split:

- **`InterpretationGallery.png` / `InterpretationGallery.pdf`** — the ranked side-by-side gallery: one row per
  sample (the five-panel image/GT/prediction/overlay/error-map view of {doc}`Phase 3A <phase-03a>`), ordered by
  **ascending Dice so the failure cases appear first**, bounded by `Interpretation.MaxSamples`.
- **`BestVsWorstContrast.png`** — the contrast sheet of the three worst and the three best samples of the split,
  the fastest way to see what separates success from failure.
- **`DiceDistribution.png`** — the histogram of the per-sample Dice over the whole split with the gallery cut
  marked, so the exported rows sit in the context of the full quality distribution.

The gallery is exported in high-resolution `.png` and `.pdf`, ready for publication figures and case studies.
Like Phase 3A, the phase processes every seed run and skips failing runs individually.

## When to run it

After the grid and Phase 2B, when you need the **dataset-level overview** rather than the per-sample sheets:
which samples fail, how the quality distributes, and how the best and worst cases differ. Use
{doc}`Phase 3A <phase-03a>` for the raw label maps and the per-sample metric table; use this phase for the
ranked comparison figures.

## How to run it

```bash
python Phase3B_AdvancedInterpretationOnDataset.py
```

## Inputs

| Input                | Source                                                                                                                          |
|----------------------|---------------------------------------------------------------------------------------------------------------------------------|
| Reference experiment | Resolved from `RawResults.csv` (the `StatMetric`-best record of the `TargetSplit`)                                              |
| Checkpoints          | `BestModelCheckpoint.pth` of every seed run (or `SpecificCheckpointPath`)                                                       |
| Dataset              | The `DataDir` split folders (a flat `Images`/`Masks` layout resolves through the `SegSplit` sibling folder of the training run) |

## Outputs

| Output                                                     | Location                               |
|------------------------------------------------------------|----------------------------------------|
| `InterpretationGallery.png` / `InterpretationGallery.pdf`  | `<Exp>/<Seed>/InterpretationOnDataset` |
| `BestVsWorstContrast.png`                                  | `<Exp>/<Seed>/InterpretationOnDataset` |
| `DiceDistribution.png`                                     | `<Exp>/<Seed>/InterpretationOnDataset` |
| `ColorLegend.txt` (the color legend of the gallery panels) | `<Exp>/<Seed>/InterpretationOnDataset` |
| `Interpretation.txt`                                       | `<Exp>/<Seed>/InterpretationOnDataset` |

## Configuration

| Key                            | Default  | Description                                                                                              |
|--------------------------------|----------|----------------------------------------------------------------------------------------------------------|
| `Interpretation.MaxSamples`    | `20`     | The gallery row budget (`null` renders the whole split into the gallery).                                |
| `Interpretation.ExportGallery` | `true`   | Whether the ranked gallery is exported at all (the contrast sheet and the Dice distribution always are). |
| `Interpretation.Dpi`           | `720`    | The figure resolution of the exported figures.                                                           |
| `OverlayAlpha`                 | `0.45`   | The opacity of the blended overlay panels.                                                               |
| `TargetSplit`                  | `"test"` | The split interpreted.                                                                                   |
| `SpecificCheckpointPath`       | `null`   | An explicit checkpoint override; `null` uses each run's `BestModelCheckpoint.pth`.                       |

Every key defaults to a sensible value, so the whole section can be omitted. See the
{doc}`Configuration Reference <configuration>`.

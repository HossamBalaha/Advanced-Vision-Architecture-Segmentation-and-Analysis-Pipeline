# Phase 17 — Boundary Agreement Analysis

> Script: [
>
> `Phase17_BoundaryAgreementAnalysis.py`]
> (https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/Phase17_BoundaryAgreementAnalysis.py)
> · Configuration: the optional `BoundaryAgreement` section and the shared analysis keys · Prerequisites: a
> finished Phase 1 run and the `RawResults.csv` table of Phase 2B.

## What it does

Phase 17 measures what a Dice score hides: **how well the predicted boundaries agree with the ground truth**.
For every seed run of the reference experiment (the `StatMetric`-best record of the `TargetSplit`) the model is
rebuilt, the split is streamed once, and every sample's predicted and ground-truth label maps are binarized to
the foreground union of the known class labels before the boundary computations. For every sample with two
non-empty unions the phase computes:

- the **boundary F1 at every tolerance** of `BoundaryAgreement.Tolerances` (in pixels, through the HMB
  `ComputeBoundaryF1Score` helper — a tolerance of `T` pixels maps to the helper's dilation ratio
  `T / sqrt(H · W)`, eroding exactly T pixels);
- the **Hausdorff family** — the 95th-percentile Hausdorff distance and the average surface distance (through
  the HMB `BoundaryMetrics` helper);
- the **surface Dice at every tolerance** (through the HMB `ComputeSurfaceDice` helper);
- the **connected-region agreement** (through the HMB `InstanceMetrics` helper at
  `BoundaryAgreement.RegionIoUThreshold`): the matched, predicted, and ground-truth region counts with the
  region-matching average precision.

Degenerate pairs receive documented scores: two empty masks trivially agree, exactly one empty mask records a
complete disagreement with the conservative image-diagonal distance, and a fully-constant mask with an empty
boundary records NaN for the surface distances (counted in the summary, skipped in the figures). The per-seed
outputs aggregate per class and per sample, with the tolerance sweep, the Hausdorff distribution, and the
region-agreement figures.

## When to run it

After the grid and Phase 2B, whenever the boundary matters — clinical structure delineation, object contours,
or any task where a pixel-overlap metric can rate a shifted outline too generously.

## How to run it

```bash
python Phase17_BoundaryAgreementAnalysis.py
```

## Inputs

| Input                | Source                                                                             |
|----------------------|------------------------------------------------------------------------------------|
| Reference experiment | Resolved from `RawResults.csv` (the `StatMetric`-best record of the `TargetSplit`) |
| Checkpoints          | `BestModelCheckpoint.pth` of every seed run (or `SpecificCheckpointPath`)          |
| Dataset              | The `DataDir` split folders                                                        |

## Outputs

| Output                                                                                                                                                                                       | Location                         |
|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------|
| `BoundaryAgreement.csv` (SampleName, `BoundaryF1@<T>` per tolerance, Hausdorff95, AverageSurfaceDistance, `SurfaceDice@<T>` per tolerance, MatchedRegions, PredRegions, GtRegions, RegionAP) | `<Exp>/<Seed>/BoundaryAgreement` |
| `BoundaryF1Sweep.png`                                                                                                                                                                        | `<Exp>/<Seed>/BoundaryAgreement` |
| `HausdorffDistribution.png`                                                                                                                                                                  | `<Exp>/<Seed>/BoundaryAgreement` |
| `RegionAgreement.png`                                                                                                                                                                        | `<Exp>/<Seed>/BoundaryAgreement` |
| `BoundarySummary.json`                                                                                                                                                                       | `<Exp>/<Seed>/BoundaryAgreement` |
| `Interpretation.txt`                                                                                                                                                                         | `<Exp>/<Seed>/BoundaryAgreement` |

## Configuration

| Key                                    | Default        | Description                                                              |
|----------------------------------------|----------------|--------------------------------------------------------------------------|
| `BoundaryAgreement.Tolerances`         | `[1, 2, 3, 5]` | The tolerance sweep (in pixels) of the boundary F1 and the surface Dice. |
| `BoundaryAgreement.RegionIoUThreshold` | `0.5`          | The IoU threshold of the connected-region matching.                      |
| `BoundaryAgreement.Dpi`                | `720`          | The figure resolution of the exported figures.                           |
| `TargetSplit`                          | `"test"`       | The split analyzed.                                                      |
| `SpecificCheckpointPath`               | `null`         | An explicit checkpoint override; `null` uses each run's best checkpoint. |

Every key defaults to a sensible value, so the whole section can be omitted. See the
{doc}`Configuration Reference <configuration>`.

# Phase 14 — Dataset Cartography & Label-Noise Audit

> Script: [
>
> `Phase14_DatasetCartographyLabelNoise.py`]
> (https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/Phase14_DatasetCartographyLabelNoise.py)
> · Configuration: the optional `DatasetCartography` section and the shared analysis keys · Prerequisites: a
> finished Phase 1 run and the `RawResults.csv` table of Phase 2B.

## What it does

Phase 14 audits the **dataset** through the model's own learning behavior — the segmentation adaptation of
dataset cartography. No model is rebuilt: the phase reads the `<Split>DetailedPredictions.csv` table of every
seed run of the reference experiment and aligns the rows by sample name. Every sample is mapped onto the
cartography plane with the **cross-seed mean Dice** as the quality axis and the **cross-seed Dice spread** as
the variability axis, and the plane is partitioned into the canonical learnability regions:

- **`EasyToLearn`** — mean Dice at or above `DatasetCartography.HighDice` with a spread below
  `DatasetCartography.StdThreshold`.
- **`HardToLearn`** — mean Dice below `DatasetCartography.LowDice` with a spread below the same boundary.
- **`Ambiguous`** — a spread at or above `DatasetCartography.StdThreshold`: the seed runs disagree on the
  sample.
- **`Borderline`** — every remaining sample.

On top of the regions, the phase runs the **label-noise audit**: a sample is a candidate when at least
`DatasetCartography.MinAgreement` of the seed runs score it below `LowDice` while its mean foreground
probability stays at or above 0.5 — the confident-but-wrong signature of a mislabeled mask. The candidates are
sorted by the failing-seed agreement and capped at `DatasetCartography.TopCandidates` for manual review
(`LabelNoiseCandidates.csv`).

A single-seed experiment is a documented fallback: the variability axis degenerates to zero, the regions
resolve from the mean Dice alone, and a candidate requires the single seed to fail.

## When to run it

After the grid and Phase 2B — ideally before the {doc}`Phase 11 error stability <phase-11>` conclusions are
quoted, because a cluster of persistent failures in the hard-to-learn region with high confidence is label
noise, not a model limitation.

## How to run it

```bash
python Phase14_DatasetCartographyLabelNoise.py
```

## Inputs

| Input                | Source                                                                             |
|----------------------|------------------------------------------------------------------------------------|
| Reference experiment | Resolved from `RawResults.csv` (the `StatMetric`-best record of the `TargetSplit`) |
| Prediction tables    | The `<Split>DetailedPredictions.csv` of every seed run                             |

## Outputs

| Output                                                                 | Location                   |
|------------------------------------------------------------------------|----------------------------|
| `Cartography.csv` (SampleName, MeanDice, StdDice, Region, IsCandidate) | `<Exp>/DatasetCartography` |
| `CartographyMap.png` (the cartography plane)                           | `<Exp>/DatasetCartography` |
| `CartographyRegions.png` (the region partition)                        | `<Exp>/DatasetCartography` |
| `ConfidenceProfile.png` (the `DiceBins` correctness profile)           | `<Exp>/DatasetCartography` |
| `LabelNoiseCandidates.csv`                                             | `<Exp>/DatasetCartography` |
| `CartographySummary.json`                                              | `<Exp>/DatasetCartography` |
| `Interpretation.txt`                                                   | `<Exp>/DatasetCartography` |

## Configuration

| Key                                | Default  | Description                                                                 |
|------------------------------------|----------|-----------------------------------------------------------------------------|
| `DatasetCartography.HighDice`      | `0.9`    | The mean-Dice boundary of the easy-to-learn region.                         |
| `DatasetCartography.LowDice`       | `0.5`    | The mean-Dice boundary of the hard-to-learn region and the audit threshold. |
| `DatasetCartography.StdThreshold`  | `0.1`    | The Dice-spread boundary separating the ambiguous region.                   |
| `DatasetCartography.MinAgreement`  | `0.8`    | The minimum fraction of seed runs agreeing on the failure of a candidate.   |
| `DatasetCartography.TopCandidates` | `25`     | The number of label-noise candidates exported for manual review.            |
| `DatasetCartography.DiceBins`      | `10`     | The number of bins of the correctness profile.                              |
| `DatasetCartography.Dpi`           | `720`    | The figure resolution of the exported figures.                              |
| `TargetSplit`                      | `"test"` | The split whose prediction tables are mapped.                               |

Every key defaults to a sensible value, so the whole section can be omitted. See the
{doc}`Configuration Reference <configuration>`.

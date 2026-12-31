# Phase 13 — Uncertainty Decomposition Analysis

> Script: [
>
> `Phase13_UncertaintyDecompositionAnalysis.py`]
> (https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/Phase13_UncertaintyDecompositionAnalysis.py)
> · Configuration: the optional `UncertaintyDecomposition` section and the shared analysis keys ·
> Prerequisites: a finished Phase 1 run with **at least two seed runs** (the seed ensemble) and the
> `RawResults.csv` table of Phase 2B.

## What it does

Phase 13 splits the **predictive uncertainty of the seed ensemble** into its two canonical components, at the
pixel level. Every seed model of the reference experiment is rebuilt from its `ConfigUsed.yaml`, loaded from
its best checkpoint, and streams the `TargetSplit` once; the per-pixel class probabilities of every seed form a
deep ensemble over the identical aligned split. The decomposition of every pixel's total uncertainty:

- **Aleatoric** — the mean entropy of the individual seed distributions,
  `A(x) = (1/S) · Σ_s H[p_s(x)]`: the irreducible data noise the ensemble members agree on.
- **Epistemic** — the mutual information between the seed members and the label,
  `I(x) = H[(1/S) · Σ_s p_s(x)] − A(x)`: the reducible model uncertainty that disappears when the members
  agree.

The phase reports the per-sample decomposition (mean total/aleatoric/epistemic over the sample, with the single
seed's and the ensemble's Dice), the per-class profiles, and:

- the **uncertainty landscape** (`UncertaintyLandscape.png`) — the aleatoric-versus-epistemic plane of every
  sample, colored by the ensemble Dice;
- the **epistemic separation test** (`EpistemicSeparation.png`) — the epistemic values of the correctly
  segmented samples (ensemble Dice ≥ 0.5) against the incorrectly segmented ones, with the Mann-Whitney U test
  of the separation;
- the **most epistemically uncertain samples** (`UncertainSamples.csv` plus the four-panel
  `UncertainSamples/<Sample>_UncertaintyPanel.png`: image, ground truth, ensemble prediction, and the epistemic
  heatmap in mutual-information units) — the samples where more training or better labels would pay first.

The phase needs at least two seed runs and degrades gracefully otherwise: a single-seed experiment is reported
with a clear error listing the found seeds.

## When to run it

After the grid and Phase 2B, to separate "the data is ambiguous here" (aleatoric — collect better labels or
expect humans to disagree too) from "the model is unsure" (epistemic — more seeds, more data, or more training
helps). Pair it with the {doc}`pixel calibration <phase-04>` for the confidence picture.

## How to run it

```bash
python Phase13_UncertaintyDecompositionAnalysis.py
```

## Inputs

| Input                | Source                                                                             |
|----------------------|------------------------------------------------------------------------------------|
| Reference experiment | Resolved from `RawResults.csv` (the `StatMetric`-best record of the `TargetSplit`) |
| Checkpoints          | `BestModelCheckpoint.pth` of every seed run (or `SpecificCheckpointPath`)          |
| Dataset              | The `DataDir` split folders                                                        |

## Outputs

| Output                                                                                                                  | Location                         |
|-------------------------------------------------------------------------------------------------------------------------|----------------------------------|
| `UncertaintyDecomposition.csv` (SampleName, MeanTotalUncertainty, MeanAleatoric, MeanEpistemic, MeanDice, EnsembleDice) | `<Exp>/UncertaintyDecomposition` |
| `UncertaintyLandscape.png`                                                                                              | `<Exp>/UncertaintyDecomposition` |
| `EpistemicSeparation.png`                                                                                               | `<Exp>/UncertaintyDecomposition` |
| `UncertainSamples.csv`                                                                                                  | `<Exp>/UncertaintyDecomposition` |
| `UncertainSamples/<Sample>_UncertaintyPanel.png`                                                                        | `<Exp>/UncertaintyDecomposition` |
| `UncertaintySummary.json`                                                                                               | `<Exp>/UncertaintyDecomposition` |
| `Interpretation.txt`                                                                                                    | `<Exp>/UncertaintyDecomposition` |

## Configuration

| Key                                            | Default  | Description                                                              |
|------------------------------------------------|----------|--------------------------------------------------------------------------|
| `UncertaintyDecomposition.TopUncertainSamples` | `20`     | The number of most epistemically uncertain samples exported with panels. |
| `UncertaintyDecomposition.Dpi`                 | `720`    | The figure resolution of the exported figures.                           |
| `TargetSplit`                                  | `"test"` | The split decomposed.                                                    |
| `SpecificCheckpointPath`                       | `null`   | An explicit checkpoint override applied to every seed run.               |

Every key defaults to a sensible value, so the whole section can be omitted. See the
{doc}`Configuration Reference <configuration>`.

# Phase 7 — Minority Class Precision-Recall Curves

> Script: [
>
> `Phase7_MinorityClassPrecisionRecallCurves.py`]
> (https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/Phase7_MinorityClassPrecisionRecallCurves.py)
> · Configuration: the optional `MinorityPR` section and the shared analysis keys · Prerequisites: a finished
> Phase 1 run and the `RawResults.csv` table of Phase 2B.

## What it does

Phase 7 computes the **per-class pixel-level precision-recall curves** of the reference experiment and
highlights the **minority (small-structure) classes** — the classes whose footprint is a small fraction of the
image and that a plain Dice average hides. For every seed run of the `StatMetric`-best experiment:

- Every foreground class sweeps the configured number of probability thresholds over the unit interval; each
  thresholded mask is scored at the pixel level (precision and recall against the class ground truth).
- The **AUPRC** of every class integrates the trapezoid area under the swept curve, with the class prevalence
  drawn as the dotted baseline (the precision of a random ranker) on the figure.
- A class counts as a **minority class** when its sample-averaged prevalence stays strictly below
  `MinorityPR.MinorityPrevalence`; the minority curves are drawn thicker and the figure adds a zoomed panel for
  them, where the head of the curve (the operating range that matters for small structures) is readable.
- Every class also reports its **best-F1 operating point** — the swept threshold maximizing the per-class F1 —
  the direct per-class counterpart of the {doc}`Phase 10 threshold optimization <phase-10>`.

## When to run it

After the grid and Phase 2B, on any dataset with small or rare structures: vessel-like geometries, thin
boundaries, sparse lesions. The mean Dice of a well-calibrated majority class can carry a failing minority
class, and this phase isolates that failure.

## How to run it

```bash
python Phase7_MinorityClassPrecisionRecallCurves.py
```

## Inputs

| Input                | Source                                                                             |
|----------------------|------------------------------------------------------------------------------------|
| Reference experiment | Resolved from `RawResults.csv` (the `StatMetric`-best record of the `TargetSplit`) |
| Checkpoints          | `BestModelCheckpoint.pth` of every seed run (or `SpecificCheckpointPath`)          |
| Dataset              | The `DataDir` split folders                                                        |

## Outputs

| Output                                                                              | Location                               |
|-------------------------------------------------------------------------------------|----------------------------------------|
| `PRCurves.png` (all classes + the zoomed minority panel)                            | `<Exp>/<Seed>/MinorityClassPRAnalysis` |
| `PRMetrics.csv` (ClassName, Prevalence, AUPRC, IsMinority, BestF1Threshold, BestF1) | `<Exp>/<Seed>/MinorityClassPRAnalysis` |
| `PRSummary.json`                                                                    | `<Exp>/<Seed>/MinorityClassPRAnalysis` |
| `Interpretation.txt`                                                                | `<Exp>/<Seed>/MinorityClassPRAnalysis` |

## Configuration

| Key                             | Default  | Description                                                                       |
|---------------------------------|----------|-----------------------------------------------------------------------------------|
| `MinorityPR.MinorityPrevalence` | `0.05`   | The sample-averaged prevalence fraction below which a class counts as a minority. |
| `MinorityPR.Thresholds`         | `50`     | The number of probability thresholds of the swept curves.                         |
| `MinorityPR.Dpi`                | `720`    | The figure resolution of the exported figures.                                    |
| `TargetSplit`                   | `"test"` | The split analyzed.                                                               |
| `SpecificCheckpointPath`        | `null`   | An explicit checkpoint override; `null` uses each run's best checkpoint.          |

Every key defaults to a sensible value, so the whole section can be omitted. See the
{doc}`Configuration Reference <configuration>`.

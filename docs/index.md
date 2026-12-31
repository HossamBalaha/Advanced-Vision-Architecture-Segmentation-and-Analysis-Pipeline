# Advanced Vision Architecture Segmentation and Analysis Pipeline

```{admonition} TL;DR
A production-grade PyTorch research pipeline for image segmentation with the U-Net family of
architectures: one configuration file drives a 21-phase analysis suite — a training grid over 16
encoder-decoder architectures, result aggregation, interpretation sheets, pixel-level calibration,
robustness perturbations, bottleneck embeddings, minority-class precision-recall, cross-experiment
statistics, threshold optimization, error stability, ablation decomposition, uncertainty
decomposition, dataset cartography, selective prediction, accuracy-efficiency Pareto analysis, and
boundary agreement. Clone, install, point `config.pytorch.yaml` at your image/mask dataset, and be
training in five minutes — start with {doc}`Getting Started <getting-started>`, then open the
{doc}`Phase Inventory <phases>` for the map and the **one dedicated page per phase** for the full
walkthrough, the {doc}`Configuration Reference <configuration>` for every key of
`config.pytorch.yaml`, and the {doc}`Results & Outputs <outputs>` page for the artifact map.
```

> One configuration file, twenty-one standalone phase scripts, and a complete multi-phase
> evaluation framework for rigorous image-segmentation research.

The pipeline covers a configurable training grid over the U-Net family — the classical U-Net and
its dynamic, residual, attention, mobile, squeeze-and-excitation, multi-resolution, dense,
recurrent-residual, ASPP, transformer-hybrid, CBAM, efficient, boundary-aware, and volumetric
variants (16 architectures through the HMB Helpers model factory) — paired with pixel-level losses (Dice, DiceBCE,
Jaccard, Tversky, Focal, Generalized Dice, and the CrossEntropy baseline), advanced
optimizers, paired image/mask augmentation, and a rigorous analysis suite: pixel calibration,
robustness perturbations, encoder bottleneck embeddings, minority-class precision-recall,
cross-experiment statistics, inference efficiency profiling, threshold optimization, error
stability, ablation decomposition, uncertainty decomposition, dataset cartography, selective
prediction, accuracy-efficiency Pareto analysis, and boundary agreement — plus the alternative
model-zoo and Top-K fusion studies.

The pipeline ships **untrained by default**: no weights, no benchmark claims, and no results
tables. You bring the dataset and run your own experiments — every phase writes its artifacts to
disk so the analysis chain stays auditable.

This documentation is the guided entry to the repository: the exhaustive reference stays
in the repository itself — [
`README.md`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/README.md)
for the complete feature inventory and quick-start,
[
`ARCHITECTURE.md`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/ARCHITECTURE.md)
for the phase inventory and artifact flow, and
[
`Commands.md`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/Commands.md)
for the step-by-step execution guide.

The numbered sequence chains automatically from the training grid to the analysis suite:

```mermaid
flowchart LR
    CFG["config.pytorch.yaml"] --> P1["Phase 1 — the training grid (model x optimizer x loss x seed)"]
    P1 --> P2A["Phase 2A — per-experiment collection (ValResults.csv / TestResults.csv)"]
    P1 --> P2B["Phase 2B — multi-seed aggregation (RawResults.csv)"]
    P2B --> INT["Phases 3A / 3B — interpretation sheets and galleries of the best run"]
    P2B --> MID["Phases 4-7 — pixel calibration, robustness, embeddings, minority PR"]
    P2B --> STATS["Phase 8 — cross-experiment statistics"]
    P2B --> EFF["Phase 9 — efficiency profiling"]
    EFF --> PARETO["Phase 16 — accuracy-efficiency Pareto front"]
    P2B --> POST["Phases 10-15 — threshold tuning, error stability, ablation, uncertainty, cartography, risk-coverage"]
    P2B --> BND["Phase 17 — boundary agreement"]
    CFG --> ALT1["Alt Phase 1 — the model-zoo study"]
    ALT1 --> ALT2["Alt Phase 2 — the Top-K fusion study"]
```

## The documentation map

| Section                                            | What you will find                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
|----------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **{doc}`Getting Started <getting-started>`**       | Install the stack, organize an image/mask dataset, run Phase 1, aggregate the results — and the HMB Helpers dependency note every first install must read.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| **{doc}`The Phase Inventory <phases>`**            | The one-table map of all 21 scripts — each row links to the **dedicated page of that phase** elaborating what it does, when to run it, its inputs, outputs, and configuration section.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| **{doc}`Configuration Reference <configuration>`** | Every key of `config.pytorch.yaml` on a single page — the training grid, the hyperparameters, and every optional analysis section, each key with its default and its effect.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| **{doc}`Results & Outputs <outputs>`**             | The experiment folder tree, the analysis output folders per phase, the key output files, and where the aggregated CSVs land.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| **{doc}`Learning Resources <resources>`**          | The curated reading list behind every technique the pipeline uses — the U-Net family, the segmentation losses, the boundary metrics, calibration, cartography, and selective prediction.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| **The repository references**                      | The [README](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/README.md) (features, configuration guide), [ARCHITECTURE.md](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/ARCHITECTURE.md) (design principles, artifact flow), and [Commands.md](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/Commands.md) (the full command walk-through).                                                                                                                                                                                                                                                                                                                                                                                           |
| **Developer Guide**                                | How to contribute: [CONTRIBUTING.md](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/CONTRIBUTING.md) (the one-phase-one-script contract), [SECURITY.md](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/SECURITY.md) (the reporting policy).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| **Project pages**                                  | The [updates and announcements tracker](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/UPDATES.md), the [known-issues page](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/KNOWN-ISSUES.md), the [feature matrix](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/FEATURE-MATRIX.md), the [disclaimer](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/DISCLAIMER.md), the [IP notice](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/IP_NOTICE.md), and the [attribution record](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/ATTRIBUTION.md). |

## Quick facts

| Area                                                                                        | Count   |
|---------------------------------------------------------------------------------------------|---------|
| Standalone phase scripts (Phases 1–17 with sub-phases, plus two alternative studies)        | **21**  |
| U-Net family architectures (classical, attention, recurrent, dense, hybrid, and volumetric) | **16**  |
| Pixel-level loss functions (region-based plus the CrossEntropy baseline)                    | **7**   |
| Fusion mechanisms in the Top-K study                                                        | **6**   |
| Configuration-driven phases (all through one `config.pytorch.yaml`)                         | **All** |

## License & attribution

The pipeline is released under an **Academic and Non-Commercial** license by
[Hossam Magdy Balaha](https://hossambalaha.github.io/). See the repository's
[
`LICENSE`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/LICENSE),
[
`DISCLAIMER.md`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/DISCLAIMER.md),
and [
`CITATION.cff`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/CITATION.cff)
for terms, limitations, and citation. The
[
`IP_NOTICE.md`](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/IP_NOTICE.md)
states what the license gives and what it reserves.

Cite the pipeline via the machine-readable `CITATION.cff` (GitHub's "Cite this
repository" dialog renders it), or with the BibTeX entry:

```bibtex
@software{Balaha_Advanced_Vision_Architecture_Segmentation_Pipeline,
  author = {Balaha, Hossam Magdy},
  title = {Advanced Vision Architecture Segmentation and Analysis Pipeline},
  year = {2026},
  url = {https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline}
}
```

```{toctree}
:caption: Start Here
:maxdepth: 2

getting-started.md
phases.md
configuration.md
outputs.md
resources.md
```

```{toctree}
:caption: The Main Line
:maxdepth: 2

phase-01.md
phase-02a.md
phase-02b.md
phase-03a.md
phase-03b.md
phase-04.md
phase-05.md
phase-06.md
phase-07.md
phase-08.md
phase-09.md
phase-10.md
phase-11.md
phase-12.md
phase-13.md
phase-14.md
phase-15.md
phase-16.md
phase-17.md
```

```{toctree}
:caption: The Alternative Track
:maxdepth: 2

alt-phase-01.md
alt-phase-02.md
```

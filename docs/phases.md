# The phase inventory

Every phase is a self-contained `Phase<N>_<Name>.py` script — one phase,
one script, no shared package. All of them read `config.pytorch.yaml`
through the single optional `--config` flag, and the numbered sequence
chains automatically: Phase 1 trains, Phase 2A/2B aggregate, Phases 3–17
analyze. The two `AltPhase` scripts stand outside the numbering as the
alternative model-zoo and fusion track.

**Every phase of the table below has its own dedicated documentation page** —
follow the link on the script name for the full walkthrough: what it does, when
to run it, its inputs, its outputs, and its configuration keys.

Run any phase from the repository root:

```bash
python Phase<N>_<Name>.py              # uses config.pytorch.yaml
python Phase<N>_<Name>.py --config <path>
```

## The main line

| Phase | Script                                                                              | What it does                                                                                                                                                      | Configuration section           |
|-------|-------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------|
| 1     | {doc}`Phase 1 <phase-01>` — `Phase1_PyTorchUNetSegmentationPipeline.py`             | The training grid (model × optimizer × loss × seed) with checkpoints, Dice/IoU curves, AMP/EMA, paired augmentation, and the per-split interpretation bundle.     | Top-level grid + `DataSplit`    |
| 2A    | {doc}`Phase 2A <phase-02a>` — `Phase2A_CollectIndividualExperimentsResults.py`      | Collect the per-experiment metrics into split CSVs (`ValResults.csv`, `TestResults.csv`).                                                                         | —                               |
| 2B    | {doc}`Phase 2B <phase-02b>` — `Phase2B_CollectMultiTrialsExperimentsResults.py`     | Aggregate the multi-seed runs into `RawResults.csv` with factor columns and `AggregatedResultsSummary.csv` with mean ± standard deviation summaries.              | —                               |
| 3A    | {doc}`Phase 3A <phase-03a>` — `Phase3A_SegmentationInterpretationVisualizations.py` | Per-sample interpretation sheets of the best run: the five-panel image/GT/prediction/overlay/error-map view, the raw label maps, and the per-sample metric table. | `Interpretation`                |
| 3B    | {doc}`Phase 3B <phase-03b>` — `Phase3B_AdvancedInterpretationOnDataset.py`          | The dataset-wide interpretation pass: the failure-ranked gallery, the best-vs-worst contrast sheet, and the Dice distribution of the split.                       | `Interpretation`                |
| 4     | {doc}`Phase 4 <phase-04>` — `Phase4_PixelCalibrationAnalysis.py`                    | Pixel-level calibration of the best run: reliability diagrams, ECE/adaptive ECE/Brier per class and overall, and the per-bin Dice.                                | `Calibration`                   |
| 5     | {doc}`Phase 5 <phase-05>` — `Phase5_RobustnessPerturbationAnalysis.py`              | Perturbation robustness sweep of the best run: the HMB perturbation families over the severity grid, with degradation curves and the severity heatmap.            | `Robustness`                    |
| 6     | {doc}`Phase 6 <phase-06>` — `Phase6_RepresentationLearningEmbeddings.py`            | Bottleneck embeddings of the encoder with t-SNE (and optional UMAP) projections and the cluster quality table.                                                    | Shared analysis keys            |
| 7     | {doc}`Phase 7 <phase-07>` — `Phase7_MinorityClassPrecisionRecallCurves.py`          | Per-class pixel-level precision-recall curves of the best run with the minority (small-structure) classes highlighted.                                            | `MinorityPR`                    |
| 8     | {doc}`Phase 8 <phase-08>` — `Phase8_CrossExperimentStatisticalAnalysis.py`          | Cross-experiment statistics: bootstrap confidence intervals, the distribution figure, and paired tests with Benjamini-Hochberg correction.                        | `CrossStat*` keys               |
| 9     | {doc}`Phase 9 <phase-09>` — `Phase9_InferenceEfficiencyProfiling.py`                | Efficiency profiling of every configured architecture (parameters, GFLOPs, latency, throughput, memory) with two validation guards.                               | `EfficiencyPareto` latency keys |
| 10    | {doc}`Phase 10 <phase-10>` — `Phase10_ThresholdOptimizationAnalysis.py`             | Per-class probability-scale tuning with coordinate-ascent search, bootstrap improvement intervals, and per-class delta profiles.                                  | `ThresholdAnalysis`             |
| 11    | {doc}`Phase 11 <phase-11>` — `Phase11_SegmentationErrorStabilityAnalysis.py`        | Failure structure: stability classes, the top failed samples, the mean pixel confusion matrix, and the top confused class pairs.                                  | `ErrorStability`                |
| 12    | {doc}`Phase 12 <phase-12>` — `Phase12_AblationEffectDecomposition.py`               | Matched-pair factor decomposition of the experiment grid with bootstrapped confidence intervals and forest plots.                                                 | `AblationEffect`                |
| 13    | {doc}`Phase 13 <phase-13>` — `Phase13_UncertaintyDecompositionAnalysis.py`          | Seed-ensemble aleatoric/epistemic uncertainty decomposition at the pixel level with the epistemic separation test.                                                | `UncertaintyDecomposition`      |
| 14    | {doc}`Phase 14 <phase-14>` — `Phase14_DatasetCartographyLabelNoise.py`              | Cartography plane, learnability regions, and the label-noise candidate audit.                                                                                     | `DatasetCartography`            |
| 15    | {doc}`Phase 15 <phase-15>` — `Phase15_SelectivePredictionRiskCoverage.py`           | Risk-coverage curves, AURC/E-AURC, and the minimal coverage at every target Dice level.                                                                           | `SelectivePrediction`           |
| 16    | {doc}`Phase 16 <phase-16>` — `Phase16_AccuracyEfficiencyParetoFront.py`             | Cross-model accuracy-vs-efficiency Pareto fronts with the efficiency-ratio rankings.                                                                              | `EfficiencyPareto`              |
| 17    | {doc}`Phase 17 <phase-17>` — `Phase17_BoundaryAgreementAnalysis.py`                 | Boundary agreement of every seed run: the boundary F1 tolerance sweep, the Hausdorff family, surface Dice, and connected-region matching.                         | `BoundaryAgreement`             |

## The alternative track

| Study | Script                                                                                   | What it does                                                                                                                                                                                                | Configuration section                       |
|-------|------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------|
| Alt 1 | {doc}`Alternative Study 1 <alt-phase-01>` — `AltPhase1_ModelZooIndividualExperiments.py` | The model-zoo study: every U-Net variant as its own complete experiment under the identical shared protocol, ranked with bootstrap confidence intervals; produces the zoo folder the fusion study consumes. | `ModelZoo`, `Project`, `ResourceMonitoring` |
| Alt 2 | {doc}`Alternative Study 2 <alt-phase-02>` — `AltPhase2_TopKFusionStudy.py`               | The top-K fusion study over the zoo's best members: soft/hard voting, geometric mean, rank-Borda, stacking, and SE-attention gating over the probability maps.                                              | `Fusion`                                    |

## The dependency graph

Which phase consumes which export — the reference-experiment resolution always flows through
`RawResults.csv`, the per-sample analyses read the exported predictions, and the model-rebuilding
phases load the best experiment's checkpoints:

```mermaid
flowchart TD
    P1["Phase 1 — the training grid"] --> ART["Experiment artifacts: BestModelCheckpoint.pth, per-split EvaluationMetrics.json, per-split DetailedPredictions.csv, CM.csv"]
    ART --> P2A["Phase 2A — ValResults.csv / TestResults.csv"]
    ART --> P2B["Phase 2B — RawResults.csv"]
    P2B --> BEST["Best experiment + checkpoints + dataset"]
    BEST --> INT["Phases 3A / 3B — interpretation"]
    BEST --> MID["Phases 4-7 — calibration, robustness, embeddings, minority PR"]
    BEST --> THR["Phase 10 — threshold tuning and Phase 17 — boundary agreement"]
    P2B --> STATS["Phase 8 — cross statistics and Phase 12 — ablation decomposition"]
    P2B --> EFF["Phase 9 — efficiency profiling"]
    EFF --> PARETO["Phase 16 — Pareto fronts"]
    P2B --> PRED["Phases 11, 13, 14, 15 — per-sample prediction analyses"]
```

## The outputs

Most analysis phases resolve the **reference experiment** from `RawResults.csv` (the
`StatMetric`-best record of the `TargetSplit`) and write inside that experiment's folder (for
example `<Exp>/Seed-<N>/CalibrationAnalysis` or `<Exp>/ErrorStabilityAnalysis`); the
cross-experiment views write results-root folders (`CrossExperimentStatistics`,
`EfficiencyProfiling`, `AblationEffectAnalysis`, `EfficiencyParetoAnalysis`). The complete artifact
map — which phase reads what and writes where — is the
[Artifact Flow](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/ARCHITECTURE.md)
table in `ARCHITECTURE.md`, and the key output files are documented on the
{doc}`Results & Outputs <outputs>` page of this documentation.

```{note} One configuration source
A new behavior always lands behind a new YAML key with a sensible
default, inside the owning phase's section — so every section above can
be omitted entirely and the phase still runs with its defaults. That
contract is documented in CONTRIBUTING.md and enforced in review.
```

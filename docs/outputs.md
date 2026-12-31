# Results & Output Artifacts

The pipeline ships **untrained by default**: no pretrained weights, no reference benchmark table, and no claimed
accuracy numbers. Every experiment and every number in your results tree comes from the runs you execute on
your own dataset — which is exactly what makes the artifact map below auditable end to end.

## Output structure

Upon completion, results are organized hierarchically; when the analysis scripts are executed, additional
directories are populated:

```text
Results/
 ├── Seg-UNet-AdamW-16-Dice/                 # One folder per grid combination:
 │   │                                        # Seg-<Model>-<Optimizer>-<BatchSize>-<LossFunction>
 │   ├── Seed-42/                            # One folder per trial seed
 │   │   ├── BestModelCheckpoint.pth         # The best model state_dict (by JudgeBy)
 │   │   ├── LastCheckpoint.pth.tar          # The resumable payload {state_dict, optimizer, epoch, history, bestScore}
 │   │   ├── TrainingHistory.json            # The per-epoch loss/Dice/IoU/learning-rate lists
 │   │   ├── TrainingHistory.png / .pdf      # The loss curves
 │   │   ├── TrainingHistoryDice.png / .pdf  # The Dice and IoU curves
 │   │   ├── MaskClassHistograms.png         # The class distribution across the splits
 │   │   ├── DatasetSamples.png             # The image / mask / colorized class map sample sheet (column groups of at most 5 rows)
 │   │   ├── ConfigUsed.yaml                 # The exact configuration echo of the run
 │   │   ├── Train/  Val/  Test/             # The per-split evaluation bundles
 │   │   │   ├── <Split>EvaluationMetrics.json
 │   │   │   ├── <Split>DetailedPredictions.csv
 │   │   │   ├── <Split>PerClassMetrics.csv
 │   │   │   ├── <Split>CM.csv / .png / .pdf # The pixel confusion matrix
 │   │   │   └── Predictions/                # <Sample>_Prediction/_GroundTruth/_Overlay/_ErrorMap.png
 │   │   │                                    # (bounded by MaxPredictionExports)
 │   │   ├── InterpretationVisualizations/   # Phase 3A: Sheets/ + Masks/ + InterpretationSummary.csv
 │   │   ├── InterpretationOnDataset/        # Phase 3B: gallery, best-vs-worst, Dice distribution
 │   │   ├── CalibrationAnalysis/            # Phase 4: reliability diagrams, ECE/Brier tables
 │   │   ├── RobustnessAnalysis/             # Phase 5: degradation curves + severity heatmap
 │   │   ├── RepresentationEmbeddings/       # Phase 6: t-SNE/UMAP figures + cluster quality
 │   │   ├── MinorityClassPRAnalysis/        # Phase 7: pixel PR curves + AUPRC table
 │   │   ├── ThresholdAnalysis/              # Phase 10: learned scales + tuning comparison
 │   │   └── BoundaryAgreement/              # Phase 17: boundary F1 sweep + region agreement
 │   ├── ErrorStabilityAnalysis/             # Phase 11 (cross-seed, experiment-level)
 │   ├── UncertaintyDecomposition/           # Phase 13 (cross-seed, experiment-level)
 │   ├── DatasetCartography/                 # Phase 14 (cross-seed, experiment-level)
 │   ├── SelectivePredictionAnalysis/        # Phase 15 (cross-seed, experiment-level)
 ├── CrossExperimentStatistics/              # Phase 8 (results-root level)
 ├── EfficiencyProfiling/                    # Phase 9 (results-root level)
 ├── AblationEffectAnalysis/                 # Phase 12 (results-root level)
 ├── EfficiencyParetoAnalysis/               # Phase 16 (results-root level)
 ├── UNet-ModelZoo_<Timestamp>/              # AltPhase 1 (the model-zoo study)
 ├── UNet-ModelZoo-Fusion_<Timestamp>/       # AltPhase 2 (the fusion study)
 ├── ValResults.csv                          # Phase 2A
 ├── TestResults.csv                         # Phase 2A
 ├── RawResults.csv                          # Phase 2B (the reference-resolution table)
 └── AggregatedResultsSummary.csv            # Phase 2B (mean ± std per experiment)
```

The exact per-phase output lists — which files every phase writes into which folder — are documented on the **dedicated
page of each phase** (see {doc}`The Phase Inventory <phases>`). The model-zoo and fusion layouts are
detailed on the {doc}`Alternative Study 1 <alt-phase-01>` and {doc}`Alternative Study 2 <alt-phase-02>` pages.

## Where the aggregated CSVs land

| Table                          | Written by | Location     | One row per                                                                 |
|--------------------------------|------------|--------------|-----------------------------------------------------------------------------|
| `ValResults.csv`               | Phase 2A   | Results root | Experiment and seed run (validation metrics)                                |
| `TestResults.csv`              | Phase 2A   | Results root | Experiment and seed run (test metrics)                                      |
| `RawResults.csv`               | Phase 2B   | Results root | Experiment and seed run (the first split found: Test, then Val, then Train) |
| `AggregatedResultsSummary.csv` | Phase 2B   | Results root | Experiment ("mean ± std" strings per metric)                                |

`RawResults.csv` carries the factor columns (`ExperimentName`, `RunName`, `SplitName`, `ModelName`,
`OptimizerName`, `BatchSize`, `LossFunction`) plus `MeanDice`, `MeanIoU`, `Weighted F1`, `Macro F1`,
`Micro Accuracy`, and `Macro MCC` — it is the table every analysis phase resolves its reference experiment
from.

## Key output files

| File                                                | Meaning                                                                                                                                          |
|-----------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------|
| `BestModelCheckpoint.pth`                           | The trained model state dictionary, ready for reload through the HMB `LoadModel` helper.                                                         |
| `LastCheckpoint.pth.tar`                            | The resumable training payload (weights, optimizer state, epoch, history, best score).                                                           |
| `<Split>DetailedPredictions.csv`                    | The per-sample metric table (Dice, IoU, precision, recall, F1, boundary metrics, mean foreground probability) — the fuel of the post-hoc phases. |
| `<Split>EvaluationMetrics.json`                     | A structured JSON with all scalar pixel metrics, the per-class block, and the pixel confusion matrix.                                            |
| `<Split>CM.csv` / `.png`                            | The pixel-level confusion matrix across all classes (table and figure).                                                                          |
| `TrainingHistory.json`                              | The per-epoch loss, Dice, IoU, and learning-rate lists of the run.                                                                               |
| `AggregatedResultsSummary.csv`                      | The mean ± standard deviation metrics across the seed runs of every experiment.                                                                  |
| `InterpretationSummary.csv`                         | The Phase 3A per-sample interpretation table of the whole split (with the sheet export budget noted).                                            |
| `CalibrationResults.csv` / `RobustnessResults.csv`  | The Phase 4 ECE/adaptive-ECE/Brier table and the Phase 5 perturbation grid with the Dice deltas.                                                 |
| `EfficiencyProfiling.csv`                           | The Phase 9 per-architecture profile (parameters, GFLOPs, latency, throughput, memory) that Phase 16 merges with the accuracy.                   |
| `LearnedScales.json` / `ThresholdSummary.json`      | The Phase 10 tuned per-class probability scales and the baseline-versus-tuned comparison with the bootstrap interval.                            |
| `SampleStability.csv` / `TopFailedSamples.csv`      | The Phase 11 per-sample cross-seed stability table and the worst persistent failures with their per-seed Dice columns.                           |
| `AblationComparisons.csv`                           | The Phase 12 matched-pair factor effects with their bootstrap intervals.                                                                         |
| `UncertaintyDecomposition.csv`                      | The Phase 13 per-sample aleatoric/epistemic/total uncertainty with the seed and ensemble Dice.                                                   |
| `Cartography.csv` / `LabelNoiseCandidates.csv`      | The Phase 14 learnability-region assignment of every sample and the label-noise audit for manual review.                                         |
| `CoverageTargets.csv`                               | The Phase 15 minimal coverage at every configured target Dice level, per seed run.                                                               |
| `ParetoTable.csv` / `EfficiencyRatios.csv`          | The Phase 16 merged accuracy-efficiency table and the metric-per-cost rankings.                                                                  |
| `BoundaryAgreement.csv`                             | The Phase 17 per-sample boundary F1 sweep, Hausdorff family, surface Dice, and region matching.                                                  |
| `ModelZooRanking.csv` / `TopKSelection.json`        | The AltPhase 1 ranking of the architectures with bootstrap confidence intervals and the resolved top-K members for the fusion.                   |
| `FusionComparison.csv` / `PairwiseVsBestMember.csv` | The AltPhase 2 mechanism comparison and the McNemar-style tests of every mechanism against the best individual member.                           |
| `ResourceProfile.json` / `ResourceLog.csv`          | The execution timing, power, energy, and CO2 estimate of every zoo model and every fusion mechanism.                                             |

## Example console output

A Phase 1 run streams its progress to the console (an abbreviated transcript; every number below is an example
placeholder, not a claim):

```text
Starting Advanced Vision Architecture Segmentation and Analysis Pipeline
Using device: cuda
Data Directory: ...
Output Directory: .../Results/Seg-UNet-AdamW-16-Dice/Seed-42
Task mode: binary | Classes: ['Background', 'Class1'] | Model channels: 1
Split sizes | Train: 1600 | Val: 200 | Test: 200
Mask class histograms saved to .../MaskClassHistograms.png
============================================================
Starting Experiment: Seg-UNet-AdamW-16-Dice | Seed: 42
Output Directory: .../Results/Seg-UNet-AdamW-16-Dice/Seed-42
============================================================
Epoch 1/500 | Train Loss: 0.8114 | Val Loss: 0.7052 | Train Dice: 0.4211 | Val Dice: 0.4802
Epoch 2/500 | Train Loss: 0.6220 | Val Loss: 0.5135 | Train Dice: 0.6120 | Val Dice: 0.6551
...
Early stopping triggered at epoch 57.
Training complete. Best model saved to .../BestModelCheckpoint.pth
Starting evaluation: prefix=Test | outputDir=.../Seed-42
Pipeline Complete | Results saved to .../Results/Seg-UNet-AdamW-16-Dice/Seed-42
============================================================
All experiments completed.
```

The per-split evaluation exports (`TestCM.png`, `TestDetailedPredictions.csv`,
`TestEvaluationMetrics.json`, and the `Predictions/` sheets) land next to the checkpoints in the same
`Seed-<N>` folder; the aggregation phases then print one line per table they write, ending with
`Raw results saved to <ResultsRoot>/RawResults.csv`.

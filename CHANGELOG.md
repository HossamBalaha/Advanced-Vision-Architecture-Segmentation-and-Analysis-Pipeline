# Changelog

All notable changes to this project are documented in this file. The format follows a simplified
[Keep a Changelog](https://keepachangelog.com/) convention: newest entries first, one section per release.

## [2026-12-31] - Documentation and Publication-Readiness Release

### Added

- **Mermaid diagrams across the documentation**: the phase pipeline flow on the index page, the first-run
  decision flow in the getting-started guide, the configuration-resolution flow in the configuration guide,
  and the phase dependency DAG in the phase catalog (Sphinx wired with `sphinxcontrib-mermaid` and
  `myst_fence_as_directive`, both verified by a warnings-as-errors docs build).

### Changed

- HMB Helpers 0.8.0 is published on PyPI: `requirements.txt` resolves `hmb-helpers[cv,pytorch]>=0.8.0`
  from the index again, the interim git-install instructions were removed from the README, the command
  guide, the getting-started page, `scripts/VerifyConfig.py`, and the Dependabot notes, and the
  known-issues page retired its pre-release install item (the remaining items moved up in the numbering).
- The repository file inventory and the known-issues page now cross-reference each other consistently;
  the page's release label matches this release.

### Fixed

- A stale internal reference in the updates tracker was rewritten to point at the repository's own records (announcement
  log and changelog) instead of a non-shipped file.

## [2026-12-28] - Segmentation Export and Layout Fixes Release

A fix pass over the prediction exports and the interpretation phases, driven by a live EBHI segmentation run (a binary
flat-layout dataset with a VNet reference experiment): black prediction PNGs, two crashing phases,
a silently wrong architecture, and three figures with unreadable spacing. Every fix below was verified on a
synthetic reproduction of the run's exact conditions before release.

### Fixed

- **Phase3A and Phase3B crashed on flat-layout datasets with
  `None of the candidate dataset roots carries the "test" split folder`**: the two interpretation phases
  resolved the analysis split only *inside* the recorded `DataDir`, while the training pipeline materializes
  the train/val/test folders of a flat `Images`/`Masks` layout in the sibling `SegSplit/` folder of `DataDir`
  (the layout of the reported run). Every analysis phase that builds `PyTorchSegmentationDataPipeline`
  already resolved that root - only Phase3A/Phase3B carried their own resolver. The resolver now honors both
  layouts exactly like the training pipeline: a root that carries the split folders resolves directly, a flat
  root resolves through `DataDir/../SegSplit`, and both paths confirm the split folder carries discoverable
  pairs before returning it. The failure message now names the `SegSplit` contract when no layout resolves.

- **The `ResidualAttentionUNet` and `BoundaryAwareUNet` architectures silently trained as `DynamicUNet`**:
  the `MODEL_REGISTRY` mapped them to the underscore spellings `residual_attention` and `boundary_aware`,
  which the HMB `PyTorchUNetModelsZoo` factory does not recognize - every build of the two architectures
  printed `Warning: Unrecognized modelType ... Defaulting to 'dynamic' UNet` and returned the fallback, so
  experiments named after these architectures trained, evaluated, and profiled the wrong network (the
  efficiency table of the reported run profiled the fallback too). The registry now carries the spellings
  the factory accepts (`residualattention`, `boundaryaware`). See the migration note in
  [KNOWN-ISSUES.md](KNOWN-ISSUES.md): checkpoints of the two architectures trained before this fix hold
  DynamicUNet weights and need a retrain.

- **The exported `*_Prediction.png` and `*_GroundTruth.png` masks rendered black**: the two files were raw
  class-index maps (0 = background, 1..K = foreground), so a correct binary prediction stored pixel value 1
  of 255 - invisible in any image viewer and indistinguishable from an empty prediction. Both Phase1's
  `Predictions/` folder and Phase3A's `Masks/` folder now export the two masks as color-coded RGB renders (one fixed
  palette color per class on a black background - the exact colors the overlays use), while the
  raw class-index maps stay available beside them as `*_PredictionIndex.png` and `*_GroundTruthIndex.png`
  for programmatic use.

- **Phantom class in the Phase4/Phase5/Phase7 analysis pipelines**: the three phases passed
  `pipelineClassCount = 2` for every binary task (and the raw model channel count for multi-class tasks),
  so their data pipelines reported `Task mode: multiclass | Classes: ['Background', 'Class1', 'Class2'] |
  Model channels: 3` on the reported binary run - a phantom `Class2` that never exists in the data. The
  recorded `NumClasses` counts model output channels (the multi-class head includes the background), while
  the pipeline parameter counts positive classes only; the derivation now passes 1 for the binary task and
  strips the background channel for multi-class tasks, so the console lines match the recorded task mode and
  the streamed tensors are unchanged (the phantom class never appeared in the masks).

- **Overlapping text of `EpistemicSeparation.png`** (Phase13): the two long x tick labels
  (`Correct (EnsembleDice >= 0.5)`) collided at the figure center under the publication font preset, and the
  `n=` count annotations could touch the two-line title. The tick labels wrap onto two lines, the figure
  widened to 9.2 inches, the y limit now reserves explicit headroom above the tallest bar-plus-whisker
  extent, and the title carries extra padding - verified by measured artist bounding boxes on both the
  populated and the degenerate (one empty group) cases of the reported run.

- **Overlapping text of `AblationForest_<Factor>.png`** (Phase12): the fixed 0.26-inch row height let the
  wrapped three-line y tick labels bleed into each other, and the unwrapped ~190-character footnote ran
  across the x-axis label and off the canvas. The row height now derives from the tallest wrapped tick label (at least
  0.30 inches, plus 0.155 inches per label line), the figure widened to 12.4 inches, the title
  carries extra padding, and the wrapped footnote hangs below the canvas edge where it can never intersect
  the axis decorations - verified by measured artist bounding boxes on the exact six ModelName comparisons
  of the reported run.

### Added

- **`ColorLegend.txt` in every prediction export folder**: a plain-text legend written to Phase1's
  `Predictions/`, Phase3A's `InterpretationVisualizations/`, and Phase3B's `InterpretationOnDataset/`
  folders, documenting the four error-map colors with their exact RGB values (near-white true-negative,
  green true-positive, red false-positive, blue false-negative), the per-class palette of the color-coded
  masks and overlays, the overlay blend opacity, and the color-coded versus raw-index file naming - so any
  exported figure or PNG can be interpreted without reading the code.

### Changed

- **`DatasetSamples.png` extends horizontally instead of growing tall** (Phase1): sheets with more than five
  samples wrap into balanced column groups of at most five rows placed side by side - ten samples render as
  5 + 5, twelve as 4 + 4 + 4 - with the three-panel structure (input image, input mask, colorized class
  map), the row labels, the per-group column titles, and the class legend preserved. Sheets of five samples
  or fewer keep the previous single-column layout.

## [2026-12-28] - Dataset Sanity Sheet Release

A data-verification pass over the Phase 1 pipeline, driven by a heavily imbalanced binary run (0.94 percent foreground)
where the first suspicion fell on the masks themselves. The pipeline now
exports a visual record of exactly what the training loop consumes, before any epoch is spent.

### Fixed

- **Soft grayscale masks collapsed onto noise-level foreground** (the 0.94 percent run): datasets
  whose masks are saved as soft grayscale images - anti-aliased boundaries, rendered confidence
  shadings, or JPEG-compressed label edges carrying a band of values (for example background near
  0 with a foreground band around 136-160) - were read as exact label maps, so only the handful of
  pixels that happened to store the exact label value survived the binary lookup remap (the
  `DatasetSamples.png` sheet showed the mask panel more than half white while the colorized class
  map showed scattered dots). Every mask read now goes through one shared normalized reader
  (`ReadSegmentationMaskFile`): wide-integer masks (16/32-bit PNG) are read natively as exact label
  maps, the exact 0/255 storage convention remaps to 0/1, byte masks with few small values (at most
  16 values, each at most 32) pass through as label maps, and any other byte mask is binarized with
  an Otsu threshold computed from its own two modes. The reader is used identically by the training
  loader, the class auto-detection, the binary foreground-fraction scan (the `PosWeight` driver),
  and the sample sheet, so all four consumers now agree on the label values; class auto-detection
  on soft masks resolves to the binary task instead of enumerating hundreds of phantom classes.
  Verified on a reproduction built from the project's own H&E patches with banded soft masks (foreground fraction 0.0094
  before the fix, 0.5722 after), with the exact-convention datasets (clean 0/255, clean 0/1, multiclass 1/2/4, 16-bit
  large labels) reading bit-for-bit unchanged.

### Added

- **`DatasetSamples.png` sanity sheet** (new `NumDatasetSamples` key, default `10`): drawn right after
  `MaskClassHistograms.png`, one row per sampled training pair with three aligned panels - the input
  image exactly as the model receives it, the input mask as the training dataset loads it (nearest-neighbor resized, the
  0/255 storage convention normalized), and the colorized RGB class map
  after the raw-to-contiguous label lookup remap, i.e. the exact label tensor the loss and the metrics
  consume. Each row is annotated with the sample name and the `raw -> contiguous` label provenance, and
  a class color legend sits under the sheet. The count is configurable (`NumDatasetSamples: 10` in the
  configuration, or the `numDatasetSamples` argument of `RunCompletePipeline`); `0` or `null` skips the
  export. The samples are evenly spaced over the training split (deterministic, no RNG), and the sheet
  falls back to the validation or testing split when no training loader exists.

### Fixed

- **Crash and silent miscounting of `MaskClassHistograms.png` on multiclass datasets with
  non-contiguous raw labels** (for example masks stored as 1, 2, and 4): the histogram allocated its
  counter array in the raw-label space (`max(labels) + 1` entries) but positioned the bars in the
  contiguous class space, so any such dataset crashed with a shape-mismatch broadcast error - and had
  the array happened to be wide enough, the counts would still have been wrong because the bar lookup
  compared the loader's already-remapped contiguous labels against the raw label values. The counter
  now allocates one entry per contiguous class (background first) and counts the labels the tensors
  actually carry. Binary datasets (raw label 1 = contiguous 1) were never affected.

## [2026-12-27] - Training Engine Correctness Release

A correctness pass over the Phase 1 training engine (the frozen helpers every later phase imports),
driven by a live failing run: a binary `Seg-UNet-AdamW-16-CrossEntropy` training whose Dice stayed at
0.0001 while the loss kept falling. Every fix below was reproduced on a synthetic dataset before the
fix and verified after it.

### Fixed

- **Unified the checkpoint judge and the early-stopping criterion** (`JudgeBy`). The checkpoint
  previously tracked `JudgeBy` (for example `val_loss`) while the early stopper always tracked
  `val_dice` with a zero min-delta, so noise-level Dice changes (0.0001 to 0.0002) reset the patience
  counter and the run burned the full epoch budget on a background-collapsed plateau while saving the
  most collapsed epoch as "best". Both decisions now use the same `JudgeBy` score with a small
  `minDelta` guard.
- **Balanced the binary `CrossEntropy` objective with an automatic positive-class weight** (new
  `PosWeight` key, default `Auto`). With a heavily imbalanced foreground (about 7 percent of the
  pixels in the reported run), plain BCE sits at its minimum when the model predicts almost-all
  background; the validation loss plateauing near the foreground entropy was exactly that state, and
  Dice 0.0001 was the handful of stray pixels above the 0.5 threshold. `Auto` derives `(1-p)/p` from
  the training foreground fraction (clamped to `[1, 100]`), a number applies as-is, and `null`
  restores the unweighted objective.
- **Crash at the end of binary training** (`ValueError: not enough values to unpack` from
  `CalculatePerformanceMetrics`): the evaluation built a 1x1 pixel confusion matrix in binary mode (the head has one
  channel) but the HMB helper requires the full 2x2 label space. The confusion
  matrix, the per-class accumulators, and the exported `CM.csv`/`CM.png` now track the two-entry
  binary label space (background and foreground), matching the documented class-name headers.
- **Crash at the first batch of every binary region-loss experiment** (`Dice`, `DiceBCE`, `Jaccard`,
  `Tversky`, `Focal`): the training loop passed integer label maps of shape `(N, H, W)` against
  single-channel logits of shape `(N, 1, H, W)`, and the HMB region losses reject that shape and
  dtype pairing. A thin adapter now binarizes the labels to float targets of the logits shape before
  the region loss runs.
- **Pre-split datasets were ignored**: a `DataDir` that already carried `train`/`val`/`test` folders
  was still read from the sibling `SegSplit/` folder, so a pre-split layout silently trained on
  whatever stale automatic split existed. The split root is now `DataDir` itself when it is
  pre-split.
- **Stale automatic splits were silently reused**: changing `DataSplit.Ratio`, `DataSplit.Seed`, or
  the source dataset kept training on the old `SegSplit/` folders. The split now writes a
  `SplitProvenance.json` (ratio, seed, source, pair count) and fails loudly on a mismatch instead of
  silently diverging from the configuration.
- **Mask label values are remapped onto contiguous class identifiers**: masks whose positive labels
  are not exactly `1..K` (for example `1, 2, 4`, or partial label sets) previously indexed past the
  model's channel count in the loss and the confusion matrix. A raw-to-contiguous lookup table now
  normalizes every mask (training, validation, testing, and the exported label maps share it).
- **Per-sample Dice/IoU/Precision/Recall of multi-class tasks** were macro-averaged over the classes
  present in the pair (a sample missing one class averaged its absence away); they are now computed
  on the foreground union, the same convention the batch metric, the reported `MeanDice`, and the
  boundary family use.
- **Training-time batch Dice** matched the per-sample convention only when every class was present;
  it now scores the foreground union of the known classes and no longer returns a perfect 1.0 for a
  batch whose ground truth happens to carry no foreground (an all-background prediction against an
  all-empty batch).
- **DataLoader worker augmentation streams**: the augmentation generator was seeded once in the
  dataset constructor, so every `num_workers > 0` worker forked the identical stream and applied the
  same augmentation sequence to different samples. Each worker now derives an independent stream
  from the base seed and its worker id.
- **Epoch arithmetic of the final resumable checkpoint** double-counted the resume offset after a
  resumed run finished.

## [2026-12-23] - Initial Public Release

The initial public release of the Advanced Vision Architecture Segmentation and Analysis Pipeline: 21
self-contained phase scripts — a U-Net-family training grid over 16 architectures plus the full analysis
suite — driven by one YAML configuration file, with the documentation, CI, and governance surface in place.

### Added

- **Phase 1 — the U-Net-family training grid** (`Phase1_PyTorchUNetSegmentationPipeline.py`): trains every
  configured combination of architecture, optimizer, loss, batch size, and seed as its own experiment
  folder.
    - The frozen engine helpers (`BuildSegmentationModel`, the data pipeline, the prediction and overlay
      renderers, and the metric helpers) are defined here and reused by every later phase; the script stays
      self-contained with no shared package.
    - Training features: mixed-precision AMP, weight EMA, gradient accumulation, optional gradient clipping,
      early stopping on `val_loss`/`val_dice`/`both` (`JudgeBy`), periodic checkpointing (`SaveEvery`), and
      checkpoint resumption (`ResumeFromCheckpoint`).
    - Paired augmentation (horizontal/vertical flips, 90/180/270-degree rotations, random shifts, and
      photometric jitter of the image only) with nearest-neighbor mask handling, so labels are never
      blended.
    - Automatic train/validation/test splitting of flat `Images/Masks` layouts (`DataSplit`), reused on
      every later run once materialized.
    - The per-experiment artifact bundle: best checkpoint, training history and curves, per-class metrics
      CSV, pixel confusion matrix, per-sample detailed prediction table, metrics JSON, and the exported
      prediction/ground-truth/overlay/error-map images.
- **Phase 2 — result aggregation**:
    - `Phase2A_CollectIndividualExperimentsResults.py` collects the validation and test metrics of every
      experiment folder into `ValResults.csv` and `TestResults.csv`.
    - `Phase2B_CollectMultiTrialsExperimentsResults.py` aggregates the seed runs of the grid into
      `RawResults.csv` and `AggregatedResultsSummary.csv`, the input contract of every later phase.
- **Phase 3 — interpretation visualizations**:
    - `Phase3A_SegmentationInterpretationVisualizations.py` exports the per-sample panels (original image,
      ground-truth mask, predicted mask, blended overlay, and the color-coded error map) with the per-sample
      metric block of every seed run.
    - `Phase3B_AdvancedInterpretationOnDataset.py` exports the high-resolution side-by-side galleries over
      the interpretation set.
- **Phase 4 — pixel calibration analysis** (`Phase4_PixelCalibrationAnalysis.py`): per-class reliability
  diagrams, ECE, adaptive ECE, Brier score, and the confidence histogram against the per-bin Dice of the
  reference experiment.
- **Phase 5 — robustness and perturbation analysis** (`Phase5_RobustnessPerturbationAnalysis.py`): the
  segmentation metrics under the HMB perturbation families (gaussian, brightness, jpeg, speckle,
  salt-and-pepper, contrast, shot noise, motion blur, downscale, pixelate) across the configured severity
  levels.
- **Phase 6 — representation learning embeddings** (`Phase6_RepresentationLearningEmbeddings.py`): latent
  space of the trained segmentation encoder with t-SNE panels, the optional guarded UMAP panel, and the
  silhouette cluster-quality analysis.
- **Phase 7 — minority-class precision-recall curves** (`Phase7_MinorityClassPrecisionRecallCurves.py`):
  per-class pixel-level precision-recall curves with the small-structure minority classes highlighted.
- **Phase 8 — cross-experiment statistical analysis** (`Phase8_CrossExperimentStatisticalAnalysis.py`):
  descriptive statistics with bootstrap confidence intervals, per-experiment distribution figures, paired
  t-test and Wilcoxon signed-rank tests with effect sizes and Benjamini-Hochberg correction, the normality
  battery, and the machine-readable plus plain-text summaries.
- **Phase 9 — inference efficiency profiling** (`Phase9_InferenceEfficiencyProfiling.py`): latency, GFLOPs,
  parameter count, and memory profile of every configured architecture through the HMB efficiency protocol.
- **Phase 10 — threshold optimization analysis** (`Phase10_ThresholdOptimizationAnalysis.py`): post-hoc
  per-class probability-scale tuning by coordinate ascent on the tuning split, applied to the target split
  and compared against the argmax baseline with paired bootstrap intervals.
- **Phase 11 — segmentation error stability analysis** (`Phase11_SegmentationErrorStabilityAnalysis.py`):
  cross-seed per-class Dice/IoU, the mean pixel confusion matrix, the top confused class pairs, the
  confidence of correct versus failed samples, and the persistent-failure versus fluctuating-sample
  classification.
- **Phase 12 — ablation effect decomposition** (`Phase12_AblationEffectDecomposition.py`): matched-pair
  factor analysis of the experiment grid with bootstrap confidence intervals of the mean marginal effects
  and one forest plot per factor.
- **Phase 13 — uncertainty decomposition analysis** (`Phase13_UncertaintyDecompositionAnalysis.py`):
  pixel-level aleatoric-versus-epistemic decomposition of the seed-ensemble predictions with the per-class
  profiles and the epistemic separation against the ensemble errors.
- **Phase 14 — dataset cartography and label-noise audit** (`Phase14_DatasetCartographyLabelNoise.py`): the
  sample cartography plane (mean Dice versus Dice spread), the learnability regions, and the exported
  label-noise candidates for manual review.
- **Phase 15 — selective prediction and risk-coverage analysis**
  (`Phase15_SelectivePredictionRiskCoverage.py`): risk-coverage curves, AURC and E-AURC per seed run, the
  minimal coverage of every target Dice, and the per-class retention.
- **Phase 16 — accuracy-efficiency Pareto front analysis** (`Phase16_AccuracyEfficiencyParetoFront.py`):
  merges the Phase 9 profiles with the cross-seed metric distribution and resolves the Pareto front and the
  efficiency-ratio rankings (metric per ms, per GFLOP, per million parameters, per memory MB).
- **Phase 17 — boundary agreement analysis** (`Phase17_BoundaryAgreementAnalysis.py`): boundary F1 over the
  tolerance sweep, the Hausdorff distance family, the average surface distance, and the connected-region
  (instance-level) agreement.
- **Alt Phase 1 — the model-zoo individual-experiments study** (`AltPhase1_ModelZooIndividualExperiments.py`):
  every U-Net variant as its own complete experiment under the identical shared protocol (same split,
  optimizer, loss, seed, and hyperparameters), each with the full artifact bundle and its own resource
  profile.
- **Alt Phase 2 — the top-K fusion study** (`AltPhase2_TopKFusionStudy.py`): probability-map fusion of the
  top-K members through six mechanisms (SoftVoting with a grid-searched weight simplex, HardVoting,
  GeometricMean, RankBorda, a 1x1-convolution Stacking meta-learner, and a learned SEAttention gate), with
  fit artifacts and the McNemar-style significance tests against the best individual member.
- **The 16 U-Net-family architectures**: `UNet`, `DynamicUNet`, `ResidualUNet`, `AttentionUNet`,
  `MobileUNet`, `SEUNet`, `ResidualAttentionUNet`, `MultiResUNet`, `DenseUNet`, `R2UNet`, `ASPPUNet`,
  `TransUNet`, `CBAMUNet`, `EfficientUNet`, `BoundaryAwareUNet`, and `VNet` — all built through the HMB
  Helpers `PyTorchUNetModelsZoo` factory with the configurable `BaseChannels`, `Depth`, `UpMode`, `Norm`, and
  `Dropout` keys; the concept papers are credited in `ATTRIBUTION.md`.
- **The 7 loss functions**: `CrossEntropy` (pixel-wise cross-entropy or BCEWithLogits baseline), `Dice`,
  `DiceBCE`, `Jaccard`, `Tversky`, `Focal`, and `GeneralizedDice` — the region-based options powered by the
  HMB segmentation losses through the per-class one-hot adapter (multi-class) or the sigmoid channel (binary).
- **The optimizer and scheduler surface**: the optimizers `Adam`, `AdamW`, `SGD`, `RMSprop`, `Adadelta`,
  `RAdam`, `Lion`, `Prodigy`, `ScheduleFreeAdamW`, and `Sophia`, and the schedulers `None`, `StepLR`,
  `CosineAnnealing`, `ReduceLROnPlateau`, `OneCycle`, `Exponential`, `CosineAnnealingWarmRestarts`,
  `MultiStepLR`, `LambdaLR`, `Multiplicative`, `Constant`, `Linear`, `Polynomial`, and `Cyclic`, resolved
  through the HMB optimizer and scheduler factories.
- **The configuration surface** (`config.pytorch.yaml`): the data/output paths, the model and optimization
  grids, the training hyperparameters, the advanced training features, the augmentation probabilities, the
  pipeline control keys, the automatic split, the shared analysis keys (`TargetSplit`, `StatMetric`, the
  bootstrap controls), and the optional per-phase sections (`Interpretation`, `Calibration`, `Robustness`,
  `MinorityPR`, `ThresholdAnalysis`, `ErrorStability`, `AblationEffect`, `UncertaintyDecomposition`,
  `DatasetCartography`, `SelectivePrediction`, `EfficiencyPareto`, `BoundaryAgreement`, `Project`,
  `ModelZoo`, `Fusion`, `ResourceMonitoring`, `StatisticalValidation`, `Visualization`) — every optional key
  defaults to a sensible value, so every section can be omitted entirely.
- **The documentation set** (`docs/`): the ReadTheDocs handbook — the landing page, the getting-started
  guide (environment, dataset layouts, first run), the complete per-key configuration reference, the phase
  inventory with one dedicated page per phase, and the outputs reference — rendered from the repository's
  own `docs/` directory, plus the static GitHub Pages project site.
- **Continuous integration and tooling**:
    - `.github/workflows/ci.yml` byte-compiles every phase script across the Python matrix, validates
      `config.pytorch.yaml` with `scripts/VerifyConfig.py`, and validates the governance surface with
      `.github/scripts/CheckRepo.py`; the phase scripts themselves stay unexecuted in CI by design (GPU-bound training
      runs).
    - `.github/workflows/release.yml` publishes tag-gated releases (`v*`) that verify the tag against the
      `CITATION.cff` version and package the pipeline archive with a SHA-256 checksum;
      `tools/PackageRelease.py` mirrors the packaging locally.
    - `.github/workflows/gh-pages.yml` publishes the project site.
    - `tools/RunLintBudget.py` with `.lint-warning-budget`: the lint ratchet (errors always fail, zero new
      warnings allowed above the frozen budget).
- **The governance, legal, and community surface**: the `LICENSE` (Academic and Non-Commercial), the
  machine-readable `CITATION.cff` (the release workflow's version gate), `DISCLAIMER.md`, `IP_NOTICE.md`,
  `ATTRIBUTION.md` (the verified dependency and concept-paper credits), `SECURITY.md` (the no-secrets
  contract and the reporting channel), `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1), `CONTRIBUTING.md`
  (the code-style contract and the smoke-testing protocol), `KNOWN-ISSUES.md` (the standing limitations with
  workarounds), `UPDATES.md` (the issue tracker and announcements page), `FEATURE-MATRIX.md` (the capability
  matrix), `.env.example` (the no-secrets environment template), and the issue templates and bot
  configuration under `.github/`.

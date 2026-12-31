# Known Issues

This page tracks the currently known limitations of the **Advanced Vision Architecture Segmentation and
Analysis Pipeline** (release 2026-12-31) and their workarounds. It is maintained by the author; confirmed bug
reports and their fixes are recorded in [UPDATES.md](UPDATES.md) and [CHANGELOG.md](CHANGELOG.md). Nothing on
this page is a security issue; see [SECURITY.md](SECURITY.md) for the reporting channel for those.

---

## KI-1. Stringified TP/FP/FN/TN counters from the HMB metric helper

- **Symptom.** None visible to the user; listed here because it is a documented upstream quirk.
- **Cause.** The HMB `CalculatePerformanceMetrics` helper returns the four aggregate counters (TP, FP, FN, TN) through
  `str()` in every task mode, which would push stringified arrays into the exported
  metrics JSON.
- **Workaround.** None needed. Phase 1 recomputes the four counters locally from the accumulated per-class
  pixel counts (see the comment block above the recomputation in
  `Phase1_PyTorchUNetSegmentationPipeline.py`), so every exported artifact carries exact numeric lists under
  both the binary and the multi-class task.
- **Status.** Handled in the pipeline; tracked for removal once the helper returns native lists.

## KI-2. CPU training is slow

- **Symptom.** A full training grid on a CPU-only machine takes hours to days per experiment, and the
  analysis phases that rebuild models (Phases 3A/3B, 4, 5, 6, 7, 10, 13, 16, 17) inherit the same slowness.
- **Cause.** The U-Net family at the default 256x256 input size is convolution-heavy; the pipeline enables
  the CuDNN benchmark and AMP assuming a CUDA device, and neither accelerates a CPU run meaningfully.
- **Workaround.** Run the grid on a CUDA GPU for real experiments. On CPU only, use the smoke-style
  reductions: a smaller `ImageSize`, a smaller `BaseChannels`, one model, one loss, and one or two epochs.
- **Status.** Expected behavior of the workload, not a defect; documented so CPU users can plan run times.

## KI-3. The automatic split copies the dataset once

- **Symptom.** The first run against a flat `Images/Masks` layout creates `train/`, `val/`, and `test/`
  subfolders under the sibling `SegSplit/` folder of `DataDir`, roughly doubling the disk space the dataset
  occupies.
- **Cause.** The auto-split materializes file copies of every image/mask pair into the three split folders
  (`shutil.copy2`), so every later run can consume a stable, already-partitioned layout. The copy runs once
  and is skipped whenever the split folders already exist; a `SplitProvenance.json` beside the folders
  records the ratio, seed, source directory, and pair count, and a run whose configuration disagrees with
  that record fails loudly until the stale folder is deleted (the split is never silently reused against a
  changed `DataSplit.Ratio`, `DataSplit.Seed`, or source dataset).
- **Workaround.** Ensure roughly one dataset-size of free space beside `DataDir` before the first run, or
  pre-split the dataset yourself into the `train/val/test` layout the pipeline consumes directly from
  `DataDir`.
- **Status.** By design (reproducibility of the split); the disk-space cost is documented here.

## KI-4. Tiny splits degrade the statistical phases gracefully

- **Symptom.** With fewer than three samples (or fewer than the configured minimum of paired seed runs) in a
  split, some analyses report fewer comparisons: bootstrap confidence intervals disappear, comparisons keep
  their mean delta without an interval, nothing is flagged significant, and the normality battery is skipped.
- **Cause.** The statistical phases apply documented floors rather than reporting unsupported inferences: a
  single shared seed cannot bound a mean (Phase 12 keeps `AblationEffect.MinSeedsForCI` as the floor), a
  one-value experiment has no spread to test (Phase 8 requires at least three seed values for the normality
  battery), and single-seed comparisons are never flagged significant.
- **Workaround.** None needed; the degradation is intentional and every affected artifact states the
  limitation. For full statistical power, run the multi-seed grid (`Seeds` with several entries) on a split
  with a reasonable number of samples.
- **Status.** Documented behavior, not a defect.

## KI-5. Checkpoints of ResidualAttentionUNet and BoundaryAwareUNet runs trained before 2026-12-28 hold DynamicUNet weights

- **Symptom.** After the 2026-12-28 fix of the architecture registry, the analysis phases fail to load
  `BestModelCheckpoint.pth` of a `Seg-ResidualAttentionUNet-*` or `Seg-BoundaryAwareUNet-*` experiment
  trained before the fix (the state dictionary does not match the rebuilt architecture), and any previously
  exported metrics of those experiments describe the fallback network rather than the named one.
- **Cause.** The `MODEL_REGISTRY` mapped the two architecture names to the underscore spellings
  `residual_attention` / `boundary_aware`, which the HMB `PyTorchUNetModelsZoo` factory does not recognize;
  every build printed `Warning: Unrecognized modelType ... Defaulting to 'dynamic' UNet` and returned the
  fallback, so those experiments silently trained, evaluated, and profiled a DynamicUNet. The registry now
  carries the factory-accepted spellings, so the true architectures are built - and the old checkpoints no
  longer match them.
- **Workaround.** Retrain the affected experiments (delete the `Seg-ResidualAttentionUNet-*` and
  `Seg-BoundaryAwareUNet-*` folders, or move them aside, then rerun Phase1 and the aggregation phases for
  those grid entries). Experiments of the other fourteen architectures are unaffected. When in doubt, the
  training log of an affected run contains the `Unrecognized modelType` warning line.
- **Status.** Fixed for every new run; the migration action above is required once per affected experiment.

## KI-6. The optional UMAP panel is skipped when umap-learn is absent

- **Symptom.** Phase 6 prints
  `umap is not installed; the optional UMAP panel is skipped (install umap-learn to enable it).` and exports
  the t-SNE panels without the UMAP ones.
- **Cause.** `umap-learn` is an optional dependency; Phase 6 guards its import behind
  `try/except ImportError` so the rest of the phase runs without it.
- **Workaround.** Install the package to enable the panel: `pip install umap-learn`. The t-SNE panels need no
  extra package and always run.
- **Status.** Intentional optional-dependency design; no action required for the rest of the pipeline.

---

## Reporting

Believe you found a new issue not listed above? Open a GitHub Issue with the phase script name, the exact
command line, the relevant part of `config.pytorch.yaml` (with dataset paths removed), the full traceback,
and your environment (Python, PyTorch, and CUDA versions). See [UPDATES.md](UPDATES.md) for the process and
[CONTRIBUTING.md](CONTRIBUTING.md) for the full contribution guide.

---

*Last reviewed: Dec 31, 2026 — release 2026-12-31.*
*Maintainer: Hossam Magdy Balaha (h3ossam@gmail.com)*

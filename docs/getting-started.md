# Getting started

## What you are installing

A single Python environment (3.10 or newer) with the PyTorch scientific stack. The heavy lifting —
the 16 U-Net family architectures, the segmentation losses, the metrics, the statistical helpers,
and the plot style — arrives through `requirements.txt` and the author's **HMB Helpers** package.
Nothing else is needed: the pipeline runs locally, calls no paid APIs, and uploads nothing.

```{tip} Five minutes or less
The minimal path is: create a virtual environment, install the requirements, point
`config.pytorch.yaml` at your dataset, run Phase 1. Everything else on this page is depth for when
you need it.
```

The whole first-run path at a glance:

```mermaid
flowchart TD
    INSTALL["Install the environment (Python 3.10+, requirements.txt)"] --> DATASET["Organize the image/mask dataset under DataDir (pre-split or flat Images/Masks pairs)"]
    DATASET --> CONFIG["Configure DataDir, OutputDir, and ModelName in config.pytorch.yaml"]
    CONFIG --> VERIFY{"scripts/VerifyConfig.py passes?"}
    VERIFY -->|"No"| FIX["Fix the flagged keys and re-run the checker"]
    FIX --> VERIFY
    VERIFY -->|"Yes"| RUN["Run Phase 1 (the training grid), then Phase 2A and Phase 2B (aggregation)"]
    RUN --> OUT["Read the outputs: per-experiment artifacts, then the analysis phases 3-17"]
```

## 1. Set up the environment

```bash
# Create and activate a virtual environment.
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Install the core requirements (CPU-safe; add the CUDA build below).
pip install -r requirements.txt

# GPU users: install the CUDA build of PyTorch instead.
# See https://pytorch.org/get-started/locally/ for the exact command.
```

### The HMB Helpers dependency

Every phase imports its models, losses, metrics, statistical tests, and plotting conventions from
the author's [HMB Helpers](https://github.com/HossamBalaha/HMB-Helpers-Package) package. The
pipeline targets the **0.8.0 module layout** of that package — the split modules such
as `HMB.PyTorchUNetModelsZoo`, `HMB.PyTorchSegmentationLosses`, `HMB.ImageSegmentationMetrics`, and
`HMB.StatisticalAnalysisHelper`. Version **0.8.0** is published on PyPI, so the pinned constraint
installs it directly from the index:

```bash
pip install "hmb-helpers[cv,pytorch]>=0.8.0"
```

The `cv` and `pytorch` extras pull the computer-vision and PyTorch dependencies of the helpers.

## 2. Organize a dataset

The pipeline consumes **image/mask pairs**: images and single-channel integer-label masks that
share the same basename, where `0` is background and every positive value is one class. Three
layouts are accepted, all under the `DataDir` key of `config.pytorch.yaml`:

| Layout                                | Shape                                                                               | Behavior                                                                                                                                                                                                                                                                                                                                                                                                     |
|---------------------------------------|-------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Pre-split** (recommended)           | `DataDir/train/Images/*.png` + `DataDir/train/Masks/*.png` (same for `val`, `test`) | Used as-is; the `train`/`val`/`test` folders are read directly from `DataDir` (no `SegSplit` sibling folder is created or consulted).                                                                                                                                                                                                                                                                        |
| **Flat pairs**                        | `DataDir/Images/*.png` + `DataDir/Masks/*.png`                                      | Auto-split into `train`/`val`/`test` by `DataSplit.Ratio` and `DataSplit.Seed`; the split folders are materialized once under the sibling `SegSplit/` folder with a `SplitProvenance.json` recording the ratio, seed, source, and pair count. Changing the ratio, seed, or source fails loudly until the stale `SegSplit/` folder is deleted (a provenance mismatch never silently trains on the old split). |
| **Split folders without the pairing** | `DataDir/<SampleName>.png` + `DataDir/Masks/<SampleName>.png` (any nesting)         | Pairs are discovered by basename; the split folders are used directly when present.                                                                                                                                                                                                                                                                                                                          |

Mask conventions the loader handles for you:

- **Binary masks stored as 0/255** are remapped to 0/1 automatically (per mask, before the class
  scan — a mask whose unique values are exactly `{0, 255}` is treated as 0/1).
- **Multi-class masks** carry one integer label per class (for example `0`, `1`, `2`); the
  positive labels are detected from the training masks and every class name resolves to
  `Background`, `Class1`, `Class2`, ... by default.
- With `NumClasses: null` (the default) the task mode is derived from the masks: one foreground
  label trains a **sigmoid** head (`NumClasses: 1`), several labels train a **softmax** head with
  the full class count (background included).
- Grayscale images are replicated to three channels automatically when `InputChannels: 3` is set.

## 3. Configure the pipeline

Open `config.pytorch.yaml` (the single configuration source every phase reads through the one
optional `--config` flag) and set the three things a first run actually needs:

1. `DataDir` — your dataset root (replace the `/path/to/...` placeholder).
2. `OutputDir` — where results, models, and logs are written (keep the trailing `Seg-` to store on
   the `Seg-<Model>-<Optimizer>-<BatchSize>-<LossFunction>` convention).
3. `ModelName` — the list of U-Net family architectures for the experiment grid (start with one
   model and a small `NumEpochs`).

Then validate the configuration before the first run:

```bash
# Validate the configuration structure, essential keys, and placeholders.
python scripts/VerifyConfig.py
```

The checker parses the YAML, confirms the essential keys and their types, and flags untouched
`/path/to/...` placeholders.

## 4. Run the first experiment

```bash
# Execute the main pipeline: the experiment grid over models, optimizers,
# losses, and seeds, with checkpointing and early stopping.
python Phase1_PyTorchUNetSegmentationPipeline.py
```

Console output streams per-run metrics (`Dice` is the default statistic via the `StatMetric` key);
artifacts land under `OutputDir` per experiment folder: per-epoch histories, per-run metric
bundles, pixel confusion matrices, per-class metric tables, and the exported prediction sheets.
See the {doc}`Phase 1 <phase-01>` page for the complete artifact contract.

## 5. Aggregate the results

```bash
# Collect metrics from all experiment folders into consolidated CSVs.
python Phase2A_CollectIndividualExperimentsResults.py

# Aggregate multi-trial results to compute mean ± standard deviation across seeds.
python Phase2B_CollectMultiTrialsExperimentsResults.py
```

Phase 2B writes `RawResults.csv` — the factor-encoded long table every analysis phase resolves its
reference experiment from — so **run it before Phases 3–17**.

## 6. Go deeper

From here the phases chain automatically — each one resolves its inputs from `RawResults.csv` and
the experiment artifacts:

- **Interpret your models:** Phase 3A exports the five-panel sample sheets (image, ground truth,
  prediction, overlay, error map) and Phase 3B exports the ranked dataset gallery, the
  best-vs-worst contrast, and the Dice distribution.
- **Evaluate them:** pixel calibration (Phase 4), robustness (Phase 5), bottleneck embeddings (Phase 6), minority-class
  PR curves (Phase 7), cross-experiment statistics (Phase 8), efficiency
  profiling (Phase 9), and the post-hoc analysis phases (10–17).
- **Study the model zoo:** AltPhase 1 runs every U-Net variant as its own complete experiment;
  AltPhase 2 fuses the top-K members with six probability-map mechanisms.

The complete map — what every phase reads, writes, and needs — lives in
{doc}`The Phase Inventory <phases>`, where every phase also links to its own **dedicated
documentation page** with the full walkthrough (what it does, when to run it, its inputs, outputs,
and configuration keys). Every key of `config.pytorch.yaml` — the training grid and every optional
analysis section — is described on the {doc}`Configuration Reference <configuration>` page. The
complete command walk-through lives in the repository's
[Commands.md](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/Commands.md).

## Troubleshooting

| Symptom                                                                     | Cause                                                                                       | Fix                                                                                                                                             |
|-----------------------------------------------------------------------------|---------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------|
| `ImageSize must be divisible by 16 for the U-Net family encoders (got ...)` | The U-Net family encoders downsample four times.                                            | Set `ImageSize` to a multiple of 16 (128, 256, and 512 are safe).                                                                               |
| `ModuleNotFoundError: No module named 'HMB.PyTorchUNetModelsZoo'`           | An HMB Helpers release older than 0.8.0 is installed (it predates the 0.8.0 module layout). | Run `pip install "hmb-helpers[cv,pytorch]>=0.8.0"` (see step 1), then restart the session.                                                      |
| CUDA errors on a CPU-only machine                                           | `Device` is set to `cuda`.                                                                  | Set `Device: "cpu"` (or `"auto"`).                                                                                                              |
| Empty `train`/`val`/`test` folders after the first run                      | The auto-split found no pairs under `DataDir/Images` + `DataDir/Masks`.                     | Check that images and masks share basenames and that `Images`/`Masks` (or the `train`/`val`/`test` split folders) sit directly under `DataDir`. |
| All seeds produce identical results                                         | A single seed was configured.                                                               | Pass several seeds (`Seeds: [42, 43, 44]`) for the multi-trial statistics the aggregation and analysis phases build on.                         |
| `RawResults.csv not found` from an analysis phase                           | Phase 2B never ran.                                                                         | Run `Phase2B_CollectMultiTrialsExperimentsResults.py` first — every analysis phase resolves its reference experiment from that table.           |

More known issues and their workarounds are tracked in the repository's
[KNOWN-ISSUES.md](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/KNOWN-ISSUES.md)
(the standing limitations and environment quirks) and
[UPDATES.md](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/UPDATES.md)
(the issue tracker).

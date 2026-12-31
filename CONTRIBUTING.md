# Contributing to the Advanced Vision Architecture Segmentation and Analysis Pipeline

Thank you for your interest in contributing. This document explains how to propose changes to this repository.
By participating in this project, you agree to abide by the [Code of Conduct](CODE_OF_CONDUCT.md).

## How Can I Contribute?

- **Issue first.** Open a GitHub Issue before writing code, so the design can be agreed on before the work is
  done.
- **Reporting a bug:** open a GitHub Issue with the phase script name, the exact command line, the relevant
  part of `config.pytorch.yaml` (with dataset paths removed), the full traceback, and the environment (Python,
  PyTorch, and CUDA versions).
- **Suggesting an enhancement:** open a GitHub Issue describing the motivation, the affected phase, and the
  expected behavior. Enhancements that add a new configurable behavior should propose a yaml key and its
  default value.
- **Proposing a change:** fork, create a feature branch, and open a pull request against it. Keep one logical
  change per pull request and reference the related issue when one exists.

## Getting Started

1. Follow the environment setup in the [README](README.md#environment-setup) (Python 3.9 or newer, PyTorch,
   and the libraries listed in `requirements.txt`, including the HMB Helpers Package).
2. Validate your configuration before the first run with `python scripts/VerifyConfig.py`.
3. Use a small dataset or a reduced configuration when iterating (a small `ImageSize`, one or two `NumEpochs`,
   a small `BatchSize`, the `MaxImagesPerClass`/`MaxSamples`/`MaxPredictionExports` caps), so a full run
   stays fast.
4. Reproduce the behavior you want to change before writing code, so you can verify your fix against it.

## Project Conventions

This repository follows a strict one-phase-one-script architecture. Read [ARCHITECTURE.md](ARCHITECTURE.md)
before changing anything structural. The non-negotiable rules:

1. **One phase, one standalone script.** Every phase is a self-contained `Phase<N>_<Name>.py` (or
   `AltPhase<N>_<Name>.py` for the alternative studies). There is no shared `src/` or `utils/` package, and
   cross-phase imports are not introduced. Later phases may import the frozen engine helpers of
   `Phase1_PyTorchUNetSegmentationPipeline.py` (the architecture factory, the prediction helpers, the data
   pipeline), which is the one sanctioned reuse point; nothing else is shared.
2. **A single configuration source.** Every phase reads `config.pytorch.yaml` through the one optional
   `--config` argument. New behavior belongs behind a new yaml key with a sensible default, inside the owning
   phase's section, so the section can be omitted entirely. Pure-`argparse` interfaces are not used.
3. **Config additions update the contract surface.** A pull request that adds or changes a configuration key
   must also update `docs/configuration.md` and `scripts/VerifyConfig.py` (the recognized keys, their types,
   and their defaults), so the validator and the documentation can never drift from the configuration file.
4. **Artifact chaining.** Later phases resolve their inputs from `RawResults.csv` and the experiment
   artifacts; never guess or hardcode input paths.
5. **Real class names** must be resolved from the dataset masks in every figure and table, keeping the generic
   `Class-<i>` naming only as the fallback.

### Code Style

- Two-space indentation; no tabs.
- `camelCase` for variables and `CamelCase` for functions, classes, file names, and dictionary keys.
- Double quotes `""` instead of single quotes `''`, except inside docstrings.
- Parentheses `()` with every `if` statement.
- A descriptive comment above each logical executable statement or block, and every comment ends with a
  period.
- The lint-budget ratchet enforces the baseline: `python tools/RunLintBudget.py` fails the build on any lint **error**
  and on any warning above the frozen budget in `.lint-warning-budget`. Fix new warnings in your own
  change; do not raise the budget without the maintainer's approval.

### Documentation

A change is not complete until its documentation is updated:

- Update the relevant section of `README.md` (the configuration guide, the phase behavior, or the outputs).
- Update the phase inventory and artifact-flow tables in `ARCHITECTURE.md` if a phase, a yaml section, or an
  artifact changes.
- Update `Commands.md` if the execution sequence changes.
- Update the `docs/` pages (the phase inventory, `docs/configuration.md`, the getting-started guide) when a
  phase or its configuration section changes, so the documentation never drifts from the repository.
- Add an entry to `CHANGELOG.md` (Keep a Changelog style, newest entries first, one section per release);
  record follow-up or known-issue entries in `UPDATES.md` and `KNOWN-ISSUES.md` when the maintainer merges
  them.

## Testing Expectations

Every pull request is expected to pass the same checks CI runs, plus a local smoke run:

1. **Byte-compilation:** `python -m py_compile <ChangedFiles>.py` for every file you touched.
2. **Configuration validation:** `python scripts/VerifyConfig.py` — mandatory when your change touches the
   configuration contract or the governance files; recommended before every local run.
3. **The smoke protocol:** run the affected phase end to end on a reduced configuration (a small `ImageSize`
   the architecture divisibility accepts, one or two epochs, a small batch, the sample caps, one model, one
   loss, one optimizer, one seed) and confirm the outputs are as the documentation describes. When the change
   affects the training engine, smoke-run Phase 1 and at least one downstream phase that consumes its
   artifacts (for example Phase 2B and Phase 8) so the artifact chain is verified, not just the training loop.
4. **The governance checks:** `python .github/scripts/CheckRepo.py` — the same repository-surface validation
   CI runs.

## Submitting Changes

1. Make sure you have not committed experiment outputs, checkpoints (`*.pth`, `*.pt`), datasets, or local
   paths. The `.gitignore` covers the common cases; check `git status` before committing.
2. Write a clear commit message describing what changed and why.
3. Open the pull request with a short summary, the verification you performed (the commands above), and any
   output screenshots or tables that demonstrate the change.

Unless you specify otherwise, contributions will be accepted under the terms of the repository
[LICENSE](LICENSE) (Academic and Non-Commercial). The [IP_NOTICE.md](IP_NOTICE.md) describes what that means
for the author's reserved ideas.

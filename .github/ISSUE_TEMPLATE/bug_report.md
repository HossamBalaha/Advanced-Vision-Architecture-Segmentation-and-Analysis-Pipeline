---
name: "🐛 Segmentation pipeline bug"
about: "Report a bug, crash, or unexpected analysis output in this repository's phase scripts or configuration contract."
labels: [ "bug", "pipeline" ]
---

This template is the intake path for the **pipeline code** (the phase
scripts and the `config.pytorch.yaml` contract). For inaccuracies in the
documentation, please open a documentation report instead of using this
template.

**Affected phase script**

Which script shows the problem (for example
`Phase1_PyTorchUNetSegmentationPipeline.py`,
`Phase3A_SegmentationInterpretationVisualizations.py`,
`AltPhase2_TopKFusionStudy.py`, …).

**Architecture and task mode**

The `ModelName` entry involved (for example `UNet`, `AttentionUNet`,
`ResidualAttentionUNet`), the task mode (**binary** or **multiclass**),
and the `NumClasses` setting (including whether it was auto-detected).

**Dataset layout**

Which of the documented layouts the dataset uses — **A** (already split: `<DataDir>/train|val|test/Images` + `/Masks`),
**B** (flat `Images/` + `Masks/` pair layout, auto-split), or **C** (split folders without the `Images/Masks` pairing) —
plus the mask
encoding (`0/255` binary or integer label maps) and the image format.

**Config section**

The relevant `config.pytorch.yaml` keys with dataset paths removed.

**Observed vs. expected behavior**

What happened, and what the phase's documented behavior says should
happen.

**Steps to reproduce**

The exact command line (for example
`python Phase1_PyTorchUNetSegmentationPipeline.py --config config.pytorch.yaml`).

**Environment**

Output of `python --version`, your PyTorch/CUDA versions, and the GPU
model (or `CPU`).

**Preflight**

- [ ] I checked the
  [Known Issues](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/blob/master/KNOWN-ISSUES.md)
  page and this is not listed there.
- [ ] I searched the existing
  [issues](https://github.com/HossamBalaha/Advanced-Vision-Architecture-Segmentation-and-Analysis-Pipeline/issues?q=)
  and this is not reported there.
- [ ] I validated my configuration with `python scripts/VerifyConfig.py`
  and reviewed its output before opening this report.

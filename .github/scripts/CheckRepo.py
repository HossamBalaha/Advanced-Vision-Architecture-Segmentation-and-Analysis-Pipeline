#!/usr/bin/env python3
"""CI repository structure check.

Validates the segmentation pipeline repository governance surface so a
broken link, a leftover template marker, or a stray bytecode file fails
the build loudly instead of shipping to the public repository.

Checks:
  1. Required files exist (the root governance files, the 21 phase
    scripts, the configuration surface, the Sphinx documentation wiring,
    and the workflow definitions).
  2. Every YAML file that must parse does parse (CITATION.cff, every
    workflow under .github/workflows/, .github/dependabot.yml,
    .github/FUNDING.yml, and the issue template configuration).
  3. No tracked bytecode (__pycache__/, *.pyc) — .gitignore exists
    precisely so these never enter version control.
  4. No leftover template text ("your-username", "your-repo-slug", and
    the unfinished-work markers) in the markdown governance files.

Usage (from the repository root):

    python .github/scripts/CheckRepo.py
"""

import re  # Import the regular expression module for the template-marker scan.
from pathlib import Path  # Import the path module for filesystem checks.

# Resolve the repository root as the parent of the .github folder.
RepoRoot = Path(__file__).resolve().parents[2]

# Define the root governance files that must exist in every release.
GovernanceFiles = [
  "LICENSE",
  "README.md",
  "CITATION.cff",
  "CHANGELOG.md",
  "CONTRIBUTING.md",
  "CODE_OF_CONDUCT.md",
  "SECURITY.md",
  "DISCLAIMER.md",
  "IP_NOTICE.md",
  "ATTRIBUTION.md",
]

# Define the phase scripts of the pipeline.
# The list carries the numbered analysis sequence plus the two alternative studies.
PhaseScripts = [
  "Phase1_PyTorchUNetSegmentationPipeline.py",
  "Phase2A_CollectIndividualExperimentsResults.py",
  "Phase2B_CollectMultiTrialsExperimentsResults.py",
  "Phase3A_SegmentationInterpretationVisualizations.py",
  "Phase3B_AdvancedInterpretationOnDataset.py",
  "Phase4_PixelCalibrationAnalysis.py",
  "Phase5_RobustnessPerturbationAnalysis.py",
  "Phase6_RepresentationLearningEmbeddings.py",
  "Phase7_MinorityClassPrecisionRecallCurves.py",
  "Phase8_CrossExperimentStatisticalAnalysis.py",
  "Phase9_InferenceEfficiencyProfiling.py",
  "Phase10_ThresholdOptimizationAnalysis.py",
  "Phase11_SegmentationErrorStabilityAnalysis.py",
  "Phase12_AblationEffectDecomposition.py",
  "Phase13_UncertaintyDecompositionAnalysis.py",
  "Phase14_DatasetCartographyLabelNoise.py",
  "Phase15_SelectivePredictionRiskCoverage.py",
  "Phase16_AccuracyEfficiencyParetoFront.py",
  "Phase17_BoundaryAgreementAnalysis.py",
  "AltPhase1_ModelZooIndividualExperiments.py",
  "AltPhase2_TopKFusionStudy.py",
]

# Define the tooling and documentation files that must exist in every release.
ToolingFiles = [
  "config.pytorch.yaml",
  "requirements.txt",
  "robots.txt",
  ".gitignore",
  ".env.example",
  ".lint-warning-budget",
  ".readthedocs.yaml",
  "docs/conf.py",
  "docs/requirements.txt",
  "docs/index.html",
  "docs/qr-code.png",
  "scripts/VerifyConfig.py",
  "tools/RunLintBudget.py",
  "tools/PackageRelease.py",
  ".github/FUNDING.yml",
  ".github/dependabot.yml",
  ".github/scripts/CheckRepo.py",
  ".github/workflows/ci.yml",
  ".github/workflows/gh-pages.yml",
  ".github/workflows/release.yml",
  ".github/ISSUE_TEMPLATE/config.yml",
  ".github/ISSUE_TEMPLATE/bug_report.md",
  ".github/ISSUE_TEMPLATE/feature_request.md",
]

# Compose the full required-file list from the three groups.
RequiredFiles = GovernanceFiles + PhaseScripts + ToolingFiles

# Define the text pattern that must never appear in the governance files.
# The unfinished-work acronyms are spelled with character classes so this checker source does not carry the literal tokens it scans for.
MarkerPattern = re.compile(r"your-username|your-repo-slug|T[O]D[O]\b|T[B]D\b")

# Define the markdown files scanned for leftover template text.
MarkdownFiles = [
  "README.md",
  "CHANGELOG.md",
  "CONTRIBUTING.md",
  "DISCLAIMER.md",
  "IP_NOTICE.md",
  "SECURITY.md",
  "ATTRIBUTION.md",
]


def CollectYamlTargets():
  """Collect every YAML file that must parse cleanly."""
  # Start the list with the citation metadata file.
  yamlTargets = [RepoRoot / "CITATION.cff"]
  # Extend the list with every workflow definition.
  yamlTargets += sorted((RepoRoot / ".github" / "workflows").glob("*.yml"))
  # Extend the list with the bot configuration files.
  yamlTargets += [
    RepoRoot / ".github" / "dependabot.yml",
    RepoRoot / ".github" / "FUNDING.yml",
  ]
  # Extend the list with every issue template configuration.
  yamlTargets += sorted((RepoRoot / ".github" / "ISSUE_TEMPLATE").glob("*.yml"))
  # Extend the list with the ReadTheDocs build wiring.
  yamlTargets += [RepoRoot / ".readthedocs.yaml"]
  # Return the collected target list.
  return yamlTargets


def main():
  """Run every governance check and report the failures."""
  # Initialize the problem collector.
  problems = []

  # Check that every required file exists.
  for rel in RequiredFiles:
    # Report the missing file when the path does not resolve.
    if (not (RepoRoot / rel).is_file()):
      problems.append("missing required file: " + rel)

  # Parse every YAML target when the YAML reader is installed.
  try:
    import yaml  # Import the YAML parser installed by the CI job.
  except ImportError:
    # Announce the skip when the parser is unavailable.
    print("PyYAML not installed — skipping YAML parse checks.")
  else:
    # Iterate the collected YAML targets.
    for target in CollectYamlTargets():
      # Attempt the parse and record any failure.
      try:
        yaml.safe_load(target.read_text(encoding="utf-8"))
      except Exception as exc:
        problems.append("YAML parse failure in " + target.name + ": " + str(exc))

  # Check that no bytecode is tracked in the working tree.
  for pyc in RepoRoot.rglob("*.pyc"):
    # Report the stray bytecode file.
    problems.append("tracked bytecode file: " + str(pyc.relative_to(RepoRoot)))
    # Stop after the first report because one entry is enough.
    break

  # Check that no __pycache__ directory is present.
  for cache in RepoRoot.rglob("__pycache__"):
    # Report the cache directory when one exists.
    if (cache.is_dir()):
      problems.append("__pycache__ directory present: " + str(cache.relative_to(RepoRoot)))
      # Stop after the first report because one entry is enough.
      break

  # Scan the governance markdown for leftover template text.
  for rel in MarkdownFiles:
    # Resolve the target path for the current file.
    path = RepoRoot / rel
    # Skip the file when it is absent from this checkout.
    if (not path.is_file()):
      continue
    # Read the full text of the governance file.
    text = path.read_text(encoding="utf-8")
    # Report every template-text occurrence with its line number.
    for match in MarkerPattern.finditer(text):
      # Compute the one-based line number of the occurrence.
      line = text.count("\n", 0, match.start()) + 1
      # Append the located template-text report.
      problems.append("leftover template text in " + rel + ":" + str(line) + " (" + repr(match.group(0)) + ")")

  # Report the collected problems and fail the check.
  if (problems):
    # Print the failure banner.
    print("Repository structure check FAILED:")
    # Print every collected problem.
    for problem in problems:
      print("  - " + problem)
    # Return the failing exit code.
    return 1

  # Compose the passing summary with the required-file count.
  summary = "Repository structure check passed (" + str(len(RequiredFiles)) + " required files present, "
  # Append the remaining guarantees to the summary.
  summary += "YAML valid, no bytecode, no leftover template text)."
  # Print the composed passing summary.
  print(summary)
  # Return the passing exit code.
  return 0


# Execute the checker when the module runs as a script.
if (__name__ == "__main__"):
  # Exit with the checker status code.
  raise SystemExit(main())

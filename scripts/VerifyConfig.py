#!/usr/bin/env python3
"""Pipeline configuration validator.

Reads `config.pytorch.yaml`, checks that the essential top-level keys are
present with the right types, validates the model, loss, and optimizer
names against the pipeline registries, enforces the ImageSize
divisibility contract of the U-Net family encoders, fails on the
repository template paths that must be replaced before a real run, and
lists the optional analysis sections it recognized. Run it before the
first training run — it is the fastest way to catch a broken
configuration without waiting for Phase 1 to reach the dataloader.

Usage (from the repository root):

    python scripts/VerifyConfig.py
    python scripts/VerifyConfig.py --config path/to/config.pytorch.yaml

Exit codes:
  0 — the configuration is structurally valid (warnings may still print).
  1 — the configuration is missing keys, mistyped, carrying an
    unregistered architecture / loss / optimizer name, still holding a
    template path, or unparsable.

HMB Helpers note: the phase scripts import the 0.8.0 module layout
(HMB.LoggingHelper, HMB.SerializationHelper, HMB.PlotsHelper,
HMB.StringsHelper). Version 0.8.0 is published on PyPI, so the pinned
constraint installs it directly from the index:

    pip install "hmb-helpers[cv,pytorch]>=0.8.0"

requirements.txt carries the same hmb-helpers[cv,pytorch]>=0.8.0 pin.
"""

import argparse  # Import the command-line argument parser module.
import os  # Import the operating-system module for path handling.
import yaml  # Import the YAML reader for the configuration file.

# Define the essential top-level keys every run requires.
EssentialKeys = [
  "DataDir",
  "OutputDir",
  "ModelName",
  "Optimizer",
  "LossFunction",
  "LearningRate",
  "ImageSize",
  "BatchSize",
  "NumEpochs",
  "Device",
  "Seeds",
  "StatMetric",
]

# Define the optional analysis sections the phases may read.
OptionalSections = [
  "DataSplit",
  "Interpretation",
  "Calibration",
  "Robustness",
  "MinorityPR",
  "ThresholdAnalysis",
  "ErrorStability",
  "AblationEffect",
  "UncertaintyDecomposition",
  "DatasetCartography",
  "SelectivePrediction",
  "EfficiencyPareto",
  "BoundaryAgreement",
  "Project",
  "ModelZoo",
  "Fusion",
  "ResourceMonitoring",
  "StatisticalValidation",
  "Visualization",
]

# Define the template path prefix shipped in the repository file.
TemplatePathPrefix = "/path/to/"

# Define the architecture registry of the U-Net family factory.
# The names mirror MODEL_REGISTRY in Phase1_PyTorchUNetSegmentationPipeline.py.
SupportedModels = [
  "UNet",
  "DynamicUNet",
  "ResidualUNet",
  "AttentionUNet",
  "MobileUNet",
  "SEUNet",
  "ResidualAttentionUNet",
  "MultiResUNet",
  "DenseUNet",
  "R2UNet",
  "ASPPUNet",
  "TransUNet",
  "CBAMUNet",
  "EfficientUNet",
  "BoundaryAwareUNet",
  "VNet",
]

# Define the loss registry accepted by the training grid.
SupportedLosses = [
  "CrossEntropy",
  "Dice",
  "DiceBCE",
  "Jaccard",
  "Tversky",
  "Focal",
  "GeneralizedDice",
]

# Define the optimizer registry accepted by the training grid.
SupportedOptimizers = [
  "Adam",
  "AdamW",
  "SGD",
  "RMSprop",
  "Adadelta",
  "RAdam",
  "Lion",
  "Prodigy",
  "ScheduleFreeAdamW",
  "Sophia",
]

# Define the divisibility factor the U-Net family encoders impose on ImageSize.
ImageSizeDivisibility = 16

# Define the typing contract for the keys that carry simple types.
# The grid factors (Optimizer, LossFunction) accept a list or a single name.
TypeContract = {
  "DataDir"          : str,
  "OutputDir"        : str,
  "LossFunction"     : (list, str),
  "Optimizer"        : (dict, list, str),
  "StatMetric"       : str,
  "Device"           : str,
  "LearningRate"     : (int, float),
  "ImageSize"        : int,
  "BatchSize"        : int,
  "NumEpochs"        : int,
  "Patience"         : int,
  "NumDatasetSamples": int,
  "ModelName"        : list,
  "Seeds"            : list,
}


def LoadConfiguration(configPath):
  """Parse the YAML configuration from the requested path."""
  # Read the configuration text with the UTF-8 encoding.
  with open(configPath, "r", encoding="utf-8") as handle:
    # Parse the YAML document into the configuration dictionary.
    return yaml.safe_load(handle)


def NormalizeGridNames(value):
  """Normalize one experiment-grid factor into the list of name entries."""
  # Map a mapping grid onto its keys.
  if (isinstance(value, dict)):
    return list(value.keys())
  # Wrap a single name into the list form.
  if (isinstance(value, str)):
    return [value]
  # Return the value unchanged for the list and malformed cases.
  return value


def ValidateGridNames(config, key, supported, label):
  """Validate one experiment-grid factor against its registry; return the problem list."""
  # Initialize the problem collector.
  problems = []
  # Skip the keys absent from the configuration.
  if (key not in config):
    # Return the empty problem list for the absent key.
    return problems
  # Normalize the grid value into the list of name entries.
  entries = NormalizeGridNames(config[key])
  # Report a grid that carries no name list after the normalization.
  if (not isinstance(entries, list)):
    problems.append(key + " must be a list of names, a single name, or a mapping of names to settings")
    # Return the collected problems for the malformed grid.
    return problems
  # Report an empty grid list.
  if (len(entries) == 0):
    problems.append(key + " must list at least one option when given as a list")
    # Return the collected problems for the empty grid.
    return problems
  # Validate every name entry against the registry.
  for entry in entries:
    # Report a grid entry that is not a plain string.
    if (not isinstance(entry, str)):
      problems.append(key + " entry " + repr(entry) + " must be a string")
    # Report a grid entry missing from the registry.
    elif (entry not in supported):
      problems.append(
        key + " entry " + repr(entry) + " is not a registered " + label
        + " (available: " + ", ".join(supported) + ")"
      )
  # Return the collected problems.
  return problems


def ValidateEssentials(config):
  """Check the essential keys, their types, and the registries; return the problem list."""
  # Initialize the problem collector.
  problems = []

  # Check every essential key for presence.
  for key in EssentialKeys:
    # Report the missing essential key.
    if (key not in config):
      problems.append("missing essential key: " + key)

  # Check the typing contract for every present key.
  for key, expectedType in TypeContract.items():
    # Skip the keys absent from the configuration.
    if (key not in config):
      continue
    # Read the current value for the key.
    value = config[key]
    # Normalize the expected types into a tuple for isinstance.
    typeTuple = (expectedType,) if (isinstance(expectedType, tuple)) else (expectedType,)
    # Report the type mismatch with the observed Python type.
    if (not isinstance(value, typeTuple)):
      problems.append("key " + key + " expects " + repr(expectedType) + " but found " + type(value).__name__)

  # Check the model grid names against the architecture registry.
  problems += ValidateGridNames(config, "ModelName", SupportedModels, "architecture")
  # Check the loss grid names against the loss registry.
  problems += ValidateGridNames(config, "LossFunction", SupportedLosses, "loss function")
  # Check the optimizer grid names against the optimizer registry.
  problems += ValidateGridNames(config, "Optimizer", SupportedOptimizers, "optimizer")

  # Check that the seed list carries at least one seed.
  if ("Seeds" in config):
    # Read the seed list value.
    seeds = config["Seeds"]
    # Report a seed list that is scalar.
    if (not isinstance(seeds, list)):
      problems.append("Seeds must be a list of integers")
    # Report a seed list that is empty.
    elif (len(seeds) == 0):
      problems.append("Seeds must list at least one seed")

  # Check the divisibility contract the U-Net family encoders impose.
  if ("ImageSize" in config):
    # Read the configured input size.
    imageSize = config["ImageSize"]
    # Report a size the encoders cannot downsample cleanly.
    if (isinstance(imageSize, int) and (not isinstance(imageSize, bool)) and (imageSize % ImageSizeDivisibility != 0)):
      problems.append(
        "ImageSize must be divisible by " + str(ImageSizeDivisibility)
        + " for the U-Net family encoders (got " + str(imageSize) + ")"
      )

  # Return the collected problems.
  return problems


def CollectTemplatePathProblems(config):
  """Collect the failures for the shipped template paths."""
  # Initialize the problem collector.
  problems = []
  # Check the dataset root path.
  if ("DataDir" in config):
    # Read the configured dataset path.
    dataDir = str(config["DataDir"])
    # Report the surviving template path.
    if (dataDir.startswith(TemplatePathPrefix)):
      problems.append("DataDir is still the shipped template path — set it to your dataset root before a real run")
  # Check the experiments output path.
  if ("OutputDir" in config):
    # Read the configured output path.
    outputDir = str(config["OutputDir"])
    # Report the surviving template path.
    if (outputDir.startswith(TemplatePathPrefix)):
      problems.append(
        "OutputDir is still the shipped template path — set it to your experiments folder before a real run")
  # Return the collected problems.
  return problems


def CollectWarnings(config):
  """Collect the human-facing warnings for values that look unset."""
  # Initialize the warning collector.
  warnings = []
  # Warn about a training grid configured for smoke-test depth.
  if ("NumEpochs" in config):
    # Read the configured epoch budget.
    numEpochs = config["NumEpochs"]
    # Warn when the single-epoch smoke-test depth is configured.
    if (numEpochs == 1):
      warnings.append("NumEpochs is 1 (smoke-test depth) — raise it for a real training run")
  # Warn about an unset computation device.
  if ("Device" in config):
    # Read the configured computation device.
    device = str(config["Device"])
    # Warn when the device is configured for GPU without availability knowledge.
    if (device == "cuda"):
      warnings.append("Device is cuda — the run will fail on machines without a CUDA-capable GPU")
  # Return the collected warnings.
  return warnings


def main():
  """Run the configuration validation and report the outcome."""
  # Compose the epilog that documents the HMB Helpers installation from PyPI.
  epilog = (
    "HMB Helpers note: the phase scripts import the 0.8.0 module layout\n"
    "(HMB.LoggingHelper, HMB.SerializationHelper, HMB.PlotsHelper, HMB.StringsHelper).\n"
    "Version 0.8.0 is published on PyPI, so the pinned constraint installs it\n"
    "directly from the index:\n"
    "  pip install \"hmb-helpers[cv,pytorch]>=0.8.0\"\n"
    "requirements.txt carries the same hmb-helpers[cv,pytorch]>=0.8.0 pin."
  )
  # Create the command-line argument parser with the HMB Helpers note in the epilog.
  parser = argparse.ArgumentParser(
    description="Validate config.pytorch.yaml before a pipeline run.",
    epilog=epilog,
    formatter_class=argparse.RawDescriptionHelpFormatter,
  )
  # Add the optional configuration path argument.
  parser.add_argument(
    "--config",
    type=str,
    default="config.pytorch.yaml",
    help="Path to the pipeline configuration file (default: config.pytorch.yaml).",
  )
  # Parse the provided command-line arguments.
  args = parser.parse_args()

  # Resolve the configuration path relative to the repository root.
  scriptDir = os.path.dirname(os.path.abspath(__file__))
  repoRoot = os.path.dirname(scriptDir)
  configPath = args.config if (os.path.isabs(args.config)) else os.path.join(repoRoot, args.config)

  # Fail fast when the configuration file is absent.
  if (not os.path.isfile(configPath)):
    # Print the missing-file error.
    print("ERROR: configuration file not found: " + configPath)
    # Return the failing exit code.
    return 1

  # Parse the YAML configuration with a guarded read.
  try:
    # Load the parsed configuration dictionary.
    config = LoadConfiguration(configPath)
  except yaml.YAMLError as exc:
    # Print the parse failure with its location.
    print("ERROR: configuration does not parse as YAML: " + str(exc))
    # Return the failing exit code.
    return 1

  # Fail fast when the parsed document is not a mapping.
  if (not isinstance(config, dict)):
    # Print the top-level type error.
    print("ERROR: configuration root must be a YAML mapping (found " + type(config).__name__ + ")")
    # Return the failing exit code.
    return 1

  # Validate the essential keys, their types, and the registries.
  problems = ValidateEssentials(config)
  # Extend the problems with the shipped template-path failures.
  problems += CollectTemplatePathProblems(config)
  # Collect the human-facing warnings for unset-looking values.
  warnings = CollectWarnings(config)
  # Collect the recognized optional sections present in the file.
  presentSections = [section for section in OptionalSections if (section in config)]

  # Report the validation outcome.
  if (problems):
    # Print the failure banner.
    print("Configuration check FAILED (" + str(len(problems)) + " problem(s)):")
    # Print every collected problem.
    for problem in problems:
      print("  - " + problem)
    # Return the failing exit code.
    return 1

  # Print the passing summary with the essential-key count.
  print("Configuration check passed: " + configPath)
  print("  Essential keys present: " + str(len(EssentialKeys)))
  print("  Recognized optional sections: " + (", ".join(presentSections) if (presentSections) else "none"))

  # Print every collected warning for the user to review.
  if (warnings):
    # Print the warning banner.
    print("WARNINGS (the configuration is valid, but review these before a real run):")
    # Print every collected warning.
    for warning in warnings:
      print("  - " + warning)

  # Return the passing exit code.
  return 0


# Execute the validator when the module runs as a script.
if (__name__ == "__main__"):
  # Exit with the validator status code.
  raise SystemExit(main())

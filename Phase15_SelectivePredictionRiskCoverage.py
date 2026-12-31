# ==============================================================================
# PHASE 15 - SELECTIVE PREDICTION AND RISK-COVERAGE ANALYSIS.
# ==============================================================================
# Selective-prediction analysis of the reference experiment, resolved exactly like the other analysis phases through RawResults.csv and the StatMetric key.
# The phase is driven only by the exported per-sample prediction tables of the seed runs, so no model is rebuilt: for every seed run the TargetSplit samples are ranked by the model confidence (the exported mean foreground probability of the predicted regions) and the coverage of the most-confident prefix sweeps from zero to one, with the selective risk defined as one minus the mean per-sample Dice of the covered prefix.
# The phase reports the risk-coverage curve of every seed run together with the oracle curve of the ideal Dice ordering, the area under the curve (AURC) and the oracle AURC (E-AURC) integrated with an own composite trapezoid implementation that needs no scikit-learn dependency, the AURC ratio of the actual against the oracle ordering, the minimal coverage reaching every configured target Dice level, the retention profile at the strictest target (the Dice distribution of the samples that stay covered), and a per-seed bootstrap confidence interval of the AURC over the target sample indices.
# All knobs come from the optional SelectivePrediction section of config.pytorch.yaml and the shared CrossStat* keys, and every key defaults to a sensible value so the sections can be omitted entirely.

import argparse  # Import the argparse module for command-line interface.
import json  # Import the json module for writing the JSON artifacts.
import numpy as np  # Import the numpy module under the alias used by the HMB helpers.
import pandas as pd  # Import the pandas module for the tabular artifact inputs and outputs.
from HMB.LoggingHelper import fprint  # Import the console printing helper.
from HMB.PlotsHelper import UpdateMatplotlibSettings  # Import the matplotlib publication style helper.
from HMB.SerializationHelper import NumpyEncoder, \
  ReadProjectConfig  # Import the configuration and JSON serialization helpers.
from HMB.StatisticalAnalysisHelper import \
  BootstrapConfidenceInterval  # Import the bootstrap confidence interval helper.
from matplotlib import pyplot as plt  # Import the pyplot module from matplotlib.
from pathlib import Path  # Import the Path module for filesystem paths.
from tqdm import tqdm  # Import the tqdm module for progress bars.
from typing import Dict, List, Tuple  # Import the typing constructs used in signatures.

# Define the numerical epsilon guarding the oracle AURC division.
AURC_RATIO_EPSILON = 1e-12


# Resolve the reference experiment directory from the collected raw results.
def ResolveReferenceExperiment(baseOutputDir: str, targetSplit: str, statMetricKey: str) -> Tuple[Path, Dict]:
  # Define the mapping between the configured statistic keys and the raw-results columns.
  columnMapping = {"Dice": "MeanDice", "IoU": "MeanIoU", "F1": "Weighted F1", "PixelAccuracy": "Micro Accuracy"}
  # Resolve the ranking column with the MeanDice fallback of the artifact contract.
  rankingColumn = columnMapping.get(str(statMetricKey), "MeanDice")
  # Resolve the raw results CSV path of the experiments base directory.
  rawResultsPath = Path(baseOutputDir) / "RawResults.csv"
  # Raise an explicit error when the raw results table is missing.
  if (not rawResultsPath.is_file()):
    # Fail loudly because the reference experiment cannot be resolved without the table.
    raise FileNotFoundError(f"RawResults.csv not found at {rawResultsPath}. Cannot resolve the reference experiment.")
  # Read the raw results table into a DataFrame.
  records = pd.read_csv(rawResultsPath)
  # Filter the records of the requested target split.
  splitRecords = records[records["SplitName"] == targetSplit]
  # Collect the available split names for the error message.
  availableSplits = sorted(records["SplitName"].astype(str).unique().tolist())
  # Raise an explicit error when the target split carries no record.
  if (splitRecords.empty):
    # Fail loudly listing the available split names.
    raise ValueError(
      f"No RawResults.csv records found for the split {targetSplit}. Available splits: {availableSplits}.")
  # Fall back to the MeanDice column when the mapped ranking column is absent.
  if (rankingColumn not in splitRecords.columns):
    # Report the fallback to the contract default column.
    fprint(f"The ranking column {rankingColumn} is absent from RawResults.csv; falling back to the MeanDice column.")
    # Switch the ranking column to the contract default.
    rankingColumn = "MeanDice"
  # Raise an explicit error when even the fallback column is missing.
  if (rankingColumn not in splitRecords.columns):
    # Fail loudly because no ranking metric is available.
    raise ValueError(f"The ranking column {rankingColumn} is absent from RawResults.csv.")
  # Convert the ranking column to numeric values for a safe maximization.
  rankingValues = pd.to_numeric(splitRecords[rankingColumn], errors="coerce")
  # Raise an explicit error when every ranking value is not a number.
  if (bool(rankingValues.isna().all())):
    # Fail loudly because the best record cannot be resolved.
    raise ValueError(f"Every {rankingColumn} value of the split {targetSplit} is non-numeric in RawResults.csv.")
  # Resolve the index of the best record of the target split.
  bestIndex = rankingValues.idxmax()
  # Resolve the best record row of the target split.
  bestRecord = splitRecords.loc[bestIndex]
  # Resolve the experiment directory of the best record.
  experimentDir = Path(baseOutputDir) / str(bestRecord["ExperimentName"])
  # Return the experiment directory and the best record row.
  return experimentDir, bestRecord


# Compute the area under a curve with the composite trapezoid rule.
def ComputeTrapezoidArea(xValues: np.ndarray, yValues: np.ndarray) -> float:
  # The implementation is the standard composite trapezoid rule: the area is the sum of (x[i+1] - x[i]) * (y[i] + y[i+1]) / 2 over every pair of consecutive curve points, which is exact for the piecewise-linear risk-coverage segments and needs no external dependency.
  # Initialize the area accumulator.
  areaValue = 0.0
  # Iterate over every pair of consecutive curve points.
  for pointIdx in range(len(xValues) - 1):
    # Accumulate the trapezoid area of the current segment.
    areaValue += float(xValues[pointIdx + 1] - xValues[pointIdx]) * (
      float(yValues[pointIdx]) + float(yValues[pointIdx + 1])) / 2.0
  # Return the accumulated area.
  return float(areaValue)


# Compute the risk-coverage curve and its trapezoid area under one sample ordering.
def ComputeRiskCoverageCurve(diceValues: np.ndarray, order: np.ndarray) -> Dict:
  # Resolve the number of ranked samples.
  numSamples = int(diceValues.shape[0])
  # Guard the degenerate empty ordering with an empty curve sentinel.
  if (numSamples == 0):
    # Return the empty curve bundle.
    return {"Coverage"     : np.zeros(0, dtype=np.float64), "Risk": np.zeros(0, dtype=np.float64),
            "MeanDiceCurve": np.zeros(0, dtype=np.float64), "CoverageGrid": np.zeros(0, dtype=np.float64), "Auc": 0.0}
  # Collect the Dice values along the given ordering.
  orderedDice = diceValues[order]
  # Resolve the cumulative Dice sums along the ordering.
  cumulativeDice = np.cumsum(orderedDice)
  # Resolve the prefix sizes of every coverage point.
  prefixSizes = np.arange(1, numSamples + 1, dtype=np.float64)
  # Resolve the mean Dice of every covered prefix.
  meanDiceCurve = cumulativeDice / prefixSizes
  # Resolve the coverage fractions of every prefix.
  coverageGrid = prefixSizes / float(numSamples)
  # Resolve the selective risk (one minus the mean Dice) of every covered prefix.
  riskCurve = 1.0 - meanDiceCurve
  # Anchor the curve at the zero-coverage point where the model abstains on every sample and no covered prediction can be wrong.
  coveragePoints = np.concatenate([[0.0], coverageGrid])
  # Prepend the zero-risk anchor to the risk values.
  riskPoints = np.concatenate([[0.0], riskCurve])
  # Integrate the risk-coverage curve with the composite trapezoid rule.
  aucValue = ComputeTrapezoidArea(coveragePoints, riskPoints)
  # Return the curve bundle of the ordering.
  return {"Coverage": coveragePoints, "Risk": riskPoints, "MeanDiceCurve": meanDiceCurve, "CoverageGrid": coverageGrid,
          "Auc"     : float(aucValue)}


# Compute the selective-prediction statistics of one seed run.
def ComputeSelectiveStatistics(diceValues: np.ndarray, confidences: np.ndarray) -> Dict:
  # Rank the samples by the descending confidence with a stable tie order.
  confidenceOrder = np.argsort(-confidences, kind="stable")
  # Resolve the oracle ordering that ranks every sample by the descending Dice.
  oracleOrder = np.argsort(-diceValues, kind="stable")
  # Compute the model risk-coverage curve along the confidence ranking.
  modelCurve = ComputeRiskCoverageCurve(diceValues, confidenceOrder)
  # Compute the oracle risk-coverage curve along the ideal Dice ordering.
  oracleCurve = ComputeRiskCoverageCurve(diceValues, oracleOrder)
  # Resolve the area under the model risk-coverage curve.
  aurc = float(modelCurve["Auc"])
  # Resolve the area under the oracle risk-coverage curve (the E-AURC of the ideal ordering).
  eaurc = float(oracleCurve["Auc"])
  # Resolve the AURC ratio of the actual against the oracle ordering with a guarded division.
  aurcRatio = float(aurc / eaurc) if (eaurc > AURC_RATIO_EPSILON) else float("nan")
  # Return the selective statistics bundle of the seed run.
  return {"ConfidenceOrder": confidenceOrder, "OracleOrder": oracleOrder, "ModelCurve": modelCurve,
          "OracleCurve"    : oracleCurve, "AURC": aurc, "EAURC": eaurc, "AurcRatio": aurcRatio}


# Resolve the minimal covered prefix reaching a target mean Dice.
def ResolveMinimalCoverageAtTarget(meanDiceCurve: np.ndarray, coverageGrid: np.ndarray, targetDice: float) -> Tuple[
  float, float, int]:
  # Locate the prefix indexes whose mean Dice reaches the target.
  reachingMask = (meanDiceCurve >= float(targetDice))
  # Return the unattainable sentinel when no prefix reaches the target.
  if (not reachingMask.any()):
    # Return the not-a-number coverage pair with an empty prefix.
    return float("nan"), float("nan"), 0
  # Resolve the first prefix index reaching the target (the minimal coverage).
  firstIndex = int(np.nonzero(reachingMask)[0][0])
  # Return the minimal coverage, its achieved mean Dice, and the prefix size.
  return float(coverageGrid[firstIndex]), float(meanDiceCurve[firstIndex]), (firstIndex + 1)


# Bootstrap the confidence interval of the AURC over the target sample indices.
def BootstrapAurcInterval(diceValues: np.ndarray, confidences: np.ndarray, numBootstrapSamples: int, alphaLevel: float,
                          randomSeed: int) -> Tuple[float, float]:
  # Resolve the sample index array resampled by the bootstrap.
  indexValues = np.arange(diceValues.shape[0])

  # Define the AURC statistic of one resampled index subset.
  def AurcStatistic(sampledIndices: np.ndarray) -> float:
    # Cast the resampled indices back to the integer type of the index array (the generator returns floats by default).
    sampledIndexes = np.asarray(sampledIndices, dtype=np.int64)
    # Resolve the resampled Dice values.
    sampledDice = diceValues[sampledIndexes]
    # Resolve the resampled confidence values.
    sampledConfidences = confidences[sampledIndexes]
    # Rank the resample by the descending confidence with a stable tie order.
    sampledOrder = np.argsort(-sampledConfidences, kind="stable")
    # Return the trapezoid AURC of the resampled ranking.
    return float(ComputeRiskCoverageCurve(sampledDice, sampledOrder)["Auc"])

  # Bootstrap the AURC distribution through the HMB helper (the resample count is clamped to the helper minimum of 100).
  bootstrapRecord = BootstrapConfidenceInterval(indexValues, statistic=AurcStatistic,
                                                nBoot=max(100, int(numBootstrapSamples)), alpha=float(alphaLevel),
                                                seed=int(randomSeed))
  # Return the bootstrap confidence bounds of the AURC.
  return float(bootstrapRecord["low"]), float(bootstrapRecord["high"])


# Plot the per-seed risk-coverage curves together with the oracle curves.
def PlotRiskCoverageCurves(seedBundles: List[Dict], outputPath: Path, dpi: int) -> None:
  # Guard the empty bundle list.
  if (len(seedBundles) == 0):
    # Report the skipped figure.
    fprint("No seed run was analyzed; skipping the risk-coverage curves figure.")
    # Return without plotting.
    return
  # Create the risk-coverage figure.
  figure, axis = plt.subplots(figsize=(8.0, 5.4))
  # Draw the oracle curves of every seed run as thin dashed gray lines (a single legend entry covers them all).
  for bundleIdx, bundle in enumerate(seedBundles):
    # Draw the oracle risk-coverage curve of the current seed run.
    axis.plot(bundle["Statistics"]["OracleCurve"]["Coverage"], bundle["Statistics"]["OracleCurve"]["Risk"], lw=1.0,
              linestyle="--", color="gray", alpha=0.55,
              label="Oracle (perfect Dice ordering)" if (bundleIdx == 0) else None)
  # Draw the model risk-coverage curve of every seed run.
  for bundle in seedBundles:
    # Draw the model risk-coverage curve of the current seed run.
    axis.plot(bundle["Statistics"]["ModelCurve"]["Coverage"], bundle["Statistics"]["ModelCurve"]["Risk"], lw=1.6,
              alpha=0.85, label=f"{bundle['Seed']} (AURC {bundle['Statistics']['AURC']:.4f})")
  # Set the x-axis label of the figure.
  axis.set_xlabel("Coverage (fraction of the most-confident predictions)")
  # Set the y-axis label of the figure.
  axis.set_ylabel("Risk (1 - mean Dice of the covered prefix)")
  # Set the title of the figure.
  axis.set_title("Risk-coverage curves across the seed runs")
  # Clamp the x-axis to the coverage range.
  axis.set_xlim([0.0, 1.0])
  # Add the legend of the figure.
  axis.legend(loc="upper left", fontsize=8)
  # Add a light grid for readability.
  axis.grid(True, linestyle="--", alpha=0.6)
  # Tighten the layout of the figure.
  figure.tight_layout()
  # Save the figure at the configured resolution.
  figure.savefig(str(outputPath), dpi=dpi, bbox_inches="tight")
  # Close the figure to free memory.
  plt.close(figure)
  # Report the saved figure.
  fprint(f"The risk-coverage curves figure was saved to {outputPath}")


# Plot the Dice distribution of the retained and excluded samples at the strictest target.
def PlotRetentionProfile(retainedDiceValues: List[float], excludedDiceValues: List[float], strictestTarget: float,
                         usedFullCoverage: bool, outputPath: Path, dpi: int) -> None:
  # Guard the empty retention profile.
  if ((len(retainedDiceValues) == 0) and (len(excludedDiceValues) == 0)):
    # Report the skipped figure.
    fprint("No retained or excluded sample was resolved; skipping the retention profile figure.")
    # Return without plotting.
    return
  # Create the retention profile figure.
  figure, axis = plt.subplots(figsize=(8.0, 5.2))
  # Resolve the shared Dice histogram bins over the unit interval.
  histogramBins = np.linspace(0.0, 1.0, 11)
  # Draw the Dice histogram of the retained samples when the list is populated.
  if (len(retainedDiceValues) > 0):
    # Draw the retained-sample Dice histogram.
    axis.hist(retainedDiceValues, bins=histogramBins, alpha=0.65, color="#55A868",
              label=f"Retained samples ({len(retainedDiceValues)})")
  # Draw the Dice histogram of the excluded samples when the list is populated.
  if (len(excludedDiceValues) > 0):
    # Draw the excluded-sample Dice histogram.
    axis.hist(excludedDiceValues, bins=histogramBins, alpha=0.65, color="#C44E52",
              label=f"Abstained samples ({len(excludedDiceValues)})")
  # Set the x-axis label of the figure.
  axis.set_xlabel("Per-sample Dice")
  # Set the y-axis label of the figure.
  axis.set_ylabel("Sample count")
  # Resolve the fallback suffix of the title when the strictest target was unattainable.
  titleSuffix = " (target unattainable; the full coverage is shown)" if (usedFullCoverage) else ""
  # Set the title of the figure.
  axis.set_title(f"Dice distribution of the retained samples at the {strictestTarget:.2f} target{titleSuffix}")
  # Add the legend of the figure.
  axis.legend(loc="best", fontsize=9)
  # Add a light grid for readability.
  axis.grid(True, axis="y", linestyle="--", alpha=0.6)
  # Tighten the layout of the figure.
  figure.tight_layout()
  # Save the figure at the configured resolution.
  figure.savefig(str(outputPath), dpi=dpi, bbox_inches="tight")
  # Close the figure to free memory.
  plt.close(figure)
  # Report the saved figure.
  fprint(f"The retention profile figure was saved to {outputPath}")


# Execute the selective prediction and risk-coverage analysis of the reference experiment.
if (__name__ == "__main__"):
  # Apply the publication-quality matplotlib defaults.
  UpdateMatplotlibSettings()
  # Report the start of the phase.
  fprint("Starting the selective prediction and risk-coverage analysis phase.")
  # Initialize the argument parser for the command-line interface.
  parser = argparse.ArgumentParser(description="Selective Prediction Risk-Coverage Analysis")
  # Add the configuration file argument of the phase.
  parser.add_argument("--config", type=str, default="config.pytorch.yaml",
                      help="Path to the YAML or JSON configuration file")
  # Parse the command-line arguments into the namespace object.
  args = parser.parse_args()
  # Load the configuration from the requested file.
  config = ReadProjectConfig(args.config)
  # Resolve the experiments base directory from the configured output directory.
  baseOutputDir = str(Path(config.get("OutputDir", "Results")).parent)
  # Report the results directory being used.
  fprint(f"Getting the results from: {baseOutputDir}")
  # Resolve the capitalized target split name.
  targetSplit = str(config.get("TargetSplit", "test")).strip().lower().capitalize()
  # Report the target split being analyzed.
  fprint(f"Using the split {targetSplit} for the selective prediction analysis.")
  # Resolve the configured statistic key of the reference ranking.
  statMetricKey = str(config.get("StatMetric", "Dice"))
  # Report the configured statistic key.
  fprint(f"Using the statistic {statMetricKey} for the reference experiment ranking.")
  # Extract the selective prediction configuration section.
  selectiveConfig = config.get("SelectivePrediction", {}) or {}
  # Read the target mean-Dice levels whose minimal coverage is resolved.
  targetDiceLevels = [float(value) for value in selectiveConfig.get("TargetDice", [0.99, 0.95, 0.90])]
  # Read the figure resolution of the exported figures.
  figureDpi = int(selectiveConfig.get("Dpi", 720))
  # Read the significance level of the bootstrap confidence intervals.
  alphaLevel = float(config.get("CrossStatAlpha", 0.05))
  # Read the shared bootstrap gate of the confidence intervals.
  useBootstrap = bool(config.get("CrossStatBootstrap", True))
  # Read the shared number of bootstrap resamples.
  crossBootstrapSamples = int(config.get("CrossStatBootstrapSamples", 1000))
  # Read the shared random seed controlling the bootstrap resampling.
  crossBootstrapSeed = int(config.get("CrossStatBootstrapSeed", 42))
  # Resolve the reference experiment directory and its best raw record.
  experimentDir, bestRecord = ResolveReferenceExperiment(baseOutputDir, targetSplit, statMetricKey)
  # Report the resolved reference experiment.
  fprint(f"Analyzing the reference experiment: {experimentDir}")
  # Collect the seed-run directories of the reference experiment.
  seedDirs = sorted([entry for entry in experimentDir.iterdir() if (entry.is_dir() and entry.name.startswith("Seed-"))])
  # Raise an informative error when the experiment carries no seed run.
  if (len(seedDirs) == 0):
    # Fail loudly listing the searched experiment directory.
    raise RuntimeError(f"No Seed-* run folder found inside {experimentDir}. Run the main pipeline first.")
  # Initialize the per-seed bundle list.
  seedBundles = []
  # Iterate over every seed run with a progress bar.
  for seedDir in tqdm(seedDirs, desc="Selective prediction seed runs", leave=False):
    # Resolve the detailed prediction table path of the seed run.
    detailedPath = seedDir / targetSplit / f"{targetSplit}DetailedPredictions.csv"
    # Skip the seed run when its detailed table is unavailable.
    if (not detailedPath.is_file()):
      # Report the skip reason.
      fprint(f"Skipping {seedDir.name}: the detailed predictions are missing at {detailedPath}.")
      # Continue to the next seed directory.
      continue
    # Report the current seed run being processed.
    fprint(f"Processing the seed run: {seedDir.name}")
    # Read the detailed prediction table into a DataFrame.
    predictionsFrame = pd.read_csv(detailedPath)
    # Raise an explicit error when the Dice column is missing.
    if ("Dice" not in predictionsFrame.columns):
      # Fail loudly because the selective risk is unavailable.
      raise ValueError(f"The Dice column is missing from {detailedPath}.")
    # Raise an explicit error when the confidence column is missing.
    if ("MeanForegroundProbability" not in predictionsFrame.columns):
      # Fail loudly because the confidence ranking is unavailable.
      raise ValueError(f"The MeanForegroundProbability column is missing from {detailedPath}.")
    # Stack the per-sample Dice values of the seed run.
    diceValues = predictionsFrame["Dice"].to_numpy(dtype=np.float64)
    # Stack the per-sample confidence values of the seed run.
    confidences = predictionsFrame["MeanForegroundProbability"].to_numpy(dtype=np.float64)
    # Skip the seed run when its table carries no sample.
    if (diceValues.shape[0] == 0):
      # Report the skipped empty seed run.
      fprint(f"Skipping {seedDir.name}: the detailed prediction table carries no sample.")
      # Continue to the next seed directory.
      continue
    # Compute the selective-prediction statistics of the seed run.
    statistics = ComputeSelectiveStatistics(diceValues, confidences)
    # Assemble the bundle of the seed run.
    seedBundles.append({"Seed"      : seedDir.name, "SampleNames": predictionsFrame["SampleName"].astype(str).tolist(),
                        "DiceValues": diceValues, "Confidences": confidences, "Statistics": statistics})
    # Report the selective summary of the current seed run.
    fprint(
      f"{seedDir.name}: AURC={statistics['AURC']:.6f}, E-AURC={statistics['EAURC']:.6f}, AURC ratio={statistics['AurcRatio']:.4f} over {diceValues.shape[0]} samples.")
  # Raise an informative error when no seed run carries the detailed table.
  if (len(seedBundles) == 0):
    # Fail loudly because the analysis needs at least one seed table.
    raise RuntimeError(
      f"No seed run of {experimentDir} carries the {targetSplit} detailed prediction table. Run the main pipeline first.")
  # Resolve the output directory of the experiment-level analysis.
  outputDir = experimentDir / "SelectivePredictionAnalysis"
  # Create the output directory of the analysis.
  outputDir.mkdir(parents=True, exist_ok=True)
  # Initialize the per-seed AURC report row list.
  selectiveRows = []
  # Initialize the coverage target row list.
  coverageTargetRows = []
  # Initialize the per-seed result records of the summary.
  perSeedRecords = []
  # Iterate over every analyzed seed bundle.
  for bundle in seedBundles:
    # Resolve the statistics dictionary of the seed bundle.
    statistics = bundle["Statistics"]
    # Initialize the AURC bootstrap bounds as not applicable.
    aurcCiLow = float("nan")
    # Initialize the upper AURC bootstrap bound as not applicable.
    aurcCiHigh = float("nan")
    # Bootstrap the AURC confidence interval when the shared bootstrap gate is enabled.
    if (useBootstrap):
      # Resolve the bootstrap confidence bounds of the AURC over the sample indices.
      aurcCiLow, aurcCiHigh = BootstrapAurcInterval(bundle["DiceValues"], bundle["Confidences"], crossBootstrapSamples,
                                                    alphaLevel, crossBootstrapSeed)
    # Append the AURC report row of the seed run.
    selectiveRows.append(
      {"Seed"     : bundle["Seed"], "AURC": float(statistics["AURC"]), "EAURC": float(statistics["EAURC"]),
       "AurcRatio": float(statistics["AurcRatio"])})
    # Initialize the per-target coverage lookup of the seed run.
    coverageByTarget = {}
    # Iterate over every configured target Dice level.
    for targetDice in targetDiceLevels:
      # Resolve the minimal coverage reaching the current target Dice level.
      minimalCoverage, achievedDice, prefixSize = ResolveMinimalCoverageAtTarget(
        statistics["ModelCurve"]["MeanDiceCurve"], statistics["ModelCurve"]["CoverageGrid"], targetDice)
      # Append the coverage target row of the seed run and the target level.
      coverageTargetRows.append(
        {"Seed"        : bundle["Seed"], "TargetDice": float(targetDice), "MinimalCoverage": float(minimalCoverage),
         "AchievedDice": float(achievedDice)})
      # Store the coverage record under the target level.
      coverageByTarget[str(targetDice)] = {"MinimalCoverage": float(minimalCoverage),
                                           "AchievedDice"   : float(achievedDice), "PrefixSize": int(prefixSize)}
      # Report the coverage target of the current seed run.
      coverageText = f"{minimalCoverage:.4f}" if (np.isfinite(minimalCoverage)) else "unattainable"
      # Print the resolved coverage of the target level.
      fprint(f"{bundle['Seed']}: the minimal coverage at the {targetDice:.2f} target Dice is {coverageText}.")
    # Append the per-seed summary record of the seed run.
    perSeedRecords.append(
      {"Seed"      : bundle["Seed"], "NumSamples": int(bundle["DiceValues"].shape[0]),
       "AURC"      : float(statistics["AURC"]), "EAURC": float(statistics["EAURC"]),
       "AurcRatio" : float(statistics["AurcRatio"]), "AurcCiLow": float(aurcCiLow),
       "AurcCiHigh": float(aurcCiHigh), "CoverageTargets": coverageByTarget})
  # Convert the per-seed AURC rows into a DataFrame.
  selectiveFrame = pd.DataFrame(selectiveRows)
  # Export the per-seed AURC table.
  selectiveFrame.to_csv(outputDir / "SelectivePrediction.csv", index=False)
  # Convert the coverage target rows into a DataFrame.
  coverageTargetFrame = pd.DataFrame(coverageTargetRows)
  # Export the minimal-coverage table of every configured target level.
  coverageTargetFrame.to_csv(outputDir / "CoverageTargets.csv", index=False)
  # Plot the per-seed risk-coverage curves with the oracle curves.
  PlotRiskCoverageCurves(seedBundles, outputDir / "RiskCoverageCurves.png", figureDpi)
  # Resolve the strictest configured target Dice level.
  strictestTarget = float(min(targetDiceLevels))
  # Initialize the retained Dice value collector of the strictest target.
  retainedDiceValues = []
  # Initialize the excluded Dice value collector of the strictest target.
  excludedDiceValues = []
  # Flag whether every seed run fell back to the full coverage at the strictest target.
  usedFullCoverage = True
  # Iterate over every analyzed seed bundle for the retention profile.
  for bundle in seedBundles:
    # Resolve the statistics dictionary of the seed bundle.
    statistics = bundle["Statistics"]
    # Resolve the minimal coverage reaching the strictest target Dice level.
    minimalCoverage, achievedDice, prefixSize = ResolveMinimalCoverageAtTarget(
      statistics["ModelCurve"]["MeanDiceCurve"], statistics["ModelCurve"]["CoverageGrid"], strictestTarget)
    # Fall back to the full coverage when the strictest target is unattainable.
    if (not np.isfinite(minimalCoverage)):
      # Report the unattainable strictest target of the seed run.
      fprint(
        f"Warning: the strictest target Dice {strictestTarget} is unattainable for {bundle['Seed']}; the retention profile falls back to the full coverage.")
      # Resolve the full-coverage prefix size of the fallback.
      prefixSize = int(bundle["DiceValues"].shape[0])
    # Mark the analysis as truly selective when at least one seed run attained the target.
    if (np.isfinite(minimalCoverage)):
      # Clear the full-coverage fallback flag.
      usedFullCoverage = False
    # Resolve the retained sample indexes of the covered prefix.
    retainedIndexes = statistics["ConfidenceOrder"][:prefixSize]
    # Resolve the abstained sample indexes behind the covered prefix.
    excludedIndexes = statistics["ConfidenceOrder"][prefixSize:]
    # Extend the retained Dice collector with the covered samples.
    retainedDiceValues.extend(float(value) for value in bundle["DiceValues"][retainedIndexes].tolist())
    # Extend the excluded Dice collector with the abstained samples.
    excludedDiceValues.extend(float(value) for value in bundle["DiceValues"][excludedIndexes].tolist())
  # Plot the Dice distribution of the retained and excluded samples at the strictest target.
  PlotRetentionProfile(retainedDiceValues, excludedDiceValues, strictestTarget, usedFullCoverage,
                       outputDir / "RetentionProfile.png", figureDpi)
  # Resolve the cross-seed mean AURC.
  meanAurc = float(np.mean([bundle["Statistics"]["AURC"] for bundle in seedBundles]))
  # Resolve the cross-seed mean E-AURC.
  meanEaurc = float(np.mean([bundle["Statistics"]["EAURC"] for bundle in seedBundles]))
  # Resolve the cross-seed mean AURC ratio over its finite entries.
  finiteRatios = [bundle["Statistics"]["AurcRatio"] for bundle in seedBundles if
                  (np.isfinite(bundle["Statistics"]["AurcRatio"]))]
  # Resolve the guarded cross-seed mean AURC ratio.
  meanAurcRatio = float(np.mean(finiteRatios)) if (len(finiteRatios) > 0) else float("nan")
  # Resolve the guarded mean Dice of the retained samples.
  meanRetainedDice = float(np.mean(retainedDiceValues)) if (len(retainedDiceValues) > 0) else float("nan")
  # Resolve the guarded mean Dice of the abstained samples.
  meanAbstainedDice = float(np.mean(excludedDiceValues)) if (len(excludedDiceValues) > 0) else float("nan")
  # Assemble the summary dictionary with CamelCase keys.
  summaryDictionary = {
    "Experiment"       : experimentDir.name,
    "TargetSplit"      : targetSplit,
    "RiskDefinition"   : "Risk = 1 - mean per-sample Dice of the most-confident covered prefix.",
    "AucDefinition"    : "AURC and E-AURC are integrated with the composite trapezoid rule over the coverage sweep anchored at the zero-coverage zero-risk point.",
    "ConfidenceMeasure": "MeanForegroundProbability",
    "TargetDiceLevels" : [float(value) for value in targetDiceLevels],
    "StrictestTarget"  : float(strictestTarget),
    "Seeds"            : [bundle["Seed"] for bundle in seedBundles],
    "Alpha"            : float(alphaLevel),
    "MeanAURC"         : float(meanAurc),
    "MeanEAURC"        : float(meanEaurc),
    "MeanAurcRatio"    : float(meanAurcRatio),
    "PerSeedResults"   : perSeedRecords,
    "RetentionProfile" : {"StrictestTarget"         : float(strictestTarget),
                          "UsedFullCoverageFallback": bool(usedFullCoverage),
                          "NumRetainedSamples"      : int(len(retainedDiceValues)),
                          "NumAbstainedSamples"     : int(len(excludedDiceValues)),
                          "MeanRetainedDice"        : float(meanRetainedDice),
                          "MeanAbstainedDice"       : float(meanAbstainedDice)},
  }
  # Write the summary JSON file with the numpy-safe encoder.
  with open(outputDir / "SelectiveSummary.json", "w") as jsonFile:
    # Dump the summary dictionary with indentation.
    json.dump(summaryDictionary, jsonFile, indent=4, cls=NumpyEncoder)
  # Initialize the interpretation paragraph list.
  interpretationLines = []
  # Append the overview paragraph.
  interpretationLines.append(
    f"Phase 15 analyzed the selective-prediction trade-off of the reference experiment {experimentDir.name} on the {targetSplit} split across {len(seedBundles)} seed run(s), purely from the exported detailed prediction tables. Every sample was ranked by the exported mean foreground probability (descending confidence), the coverage of the most-confident prefix swept from zero to one, and the selective risk was defined as one minus the mean per-sample Dice of the covered prefix.")
  # Append the AURC paragraph.
  interpretationLines.append(
    f"The areas under the risk-coverage curves were integrated with the composite trapezoid rule anchored at the zero-coverage zero-risk point. The cross-seed means are AURC {meanAurc:.6f}, E-AURC {meanEaurc:.6f} (the oracle AURC of the ideal Dice ordering), and the mean AURC ratio {meanAurcRatio:.4f} (values near 1.0 mean the confidence ranking is nearly as safe as the oracle; larger values mean the confidence ordering leaves safety on the table).")
  # Initialize the per-seed statistics sentence list.
  perSeedSentences = []
  # Iterate over every per-seed summary record.
  for record in perSeedRecords:
    # Initialize the per-seed sentence with the headline statistics.
    seedSentence = f"{record['Seed']}: AURC {record['AURC']:.4f}, E-AURC {record['EAURC']:.4f}, ratio {record['AurcRatio']:.4f}"
    # Append the bootstrap interval suffix when it is available.
    if (np.isfinite(record["AurcCiLow"])):
      # Extend the sentence with the formatted bootstrap interval of the seed run.
      seedSentence += f", AURC CI [{record['AurcCiLow']:.4f}, {record['AurcCiHigh']:.4f}]"
    # Append the assembled per-seed sentence.
    perSeedSentences.append(seedSentence)
  # Append the per-seed paragraph.
  interpretationLines.append("Per-seed selective statistics: " + "; ".join(perSeedSentences) + ".")
  # Initialize the coverage summary sentence list.
  coverageTextParts = []
  # Iterate over every configured target Dice level for the summary sentence.
  for targetDice in targetDiceLevels:
    # Collect the per-seed coverage strings of the current target level.
    coverageStrings = []
    # Iterate over every per-seed summary record.
    for record in perSeedRecords:
      # Resolve the coverage record of the current target level.
      coverageRecord = record["CoverageTargets"][str(targetDice)]
      # Format the minimal coverage of the attained target or the unattainable marker.
      coverageText = f"{coverageRecord['MinimalCoverage']:.2f}" if (
        np.isfinite(coverageRecord["MinimalCoverage"])) else "unattainable"
      # Append the per-seed coverage text of the current target level.
      coverageStrings.append(f"{record['Seed']}: {coverageText}")
    # Join the per-seed coverage strings of the current target level.
    coverageTextParts.append(f"target {targetDice:.2f} -> " + ", ".join(coverageStrings))
  # Append the coverage targets paragraph.
  interpretationLines.append(
    "Minimal coverage reaching every configured target Dice level (the smallest most-confident prefix whose mean Dice reaches the target): " + "; ".join(
      coverageTextParts) + ".")
  # Append the retention paragraph.
  interpretationLines.append(
    f"At the strictest target {strictestTarget:.2f}, the retention profile keeps {len(retainedDiceValues)} sample decisions (mean Dice {meanRetainedDice:.4f}) and abstains on {len(excludedDiceValues)} (mean Dice {meanAbstainedDice:.4f})" + (
      ". The strictest target was unattainable for every seed run, so the retention profile falls back to the full coverage." if (
        usedFullCoverage) else ".") + " A safe deployment should treat the abstained samples for manual review whenever the strictest target is a deployment requirement.")
  # Append the caveat paragraph.
  interpretationLines.append(
    f"Caveats: the ranking confidence is the exported mean foreground probability of the predicted regions, which is a coarse per-sample summary of the pixel confidence; the tiny {targetSplit} splits of the smoke grid make every coverage estimate coarse (the coverage grid of n samples has only n points), and the E-AURC comparison assumes the Dice risk definition configured here.")
  # Write the interpretation text file.
  with open(outputDir / "Interpretation.txt", "w") as textFile:
    # Write the joined interpretation paragraphs.
    textFile.write("\n\n".join(interpretationLines))
  # Report the completion of the phase.
  fprint(f"Selective prediction and risk-coverage analysis complete. The artifacts were saved to {outputDir}.")

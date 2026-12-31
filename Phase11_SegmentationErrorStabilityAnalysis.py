# ==============================================================================
# PHASE 11 - SEGMENTATION ERROR STABILITY ANALYSIS.
# ==============================================================================
# Cross-seed failure stability of the reference experiment, resolved exactly like the other analysis phases through RawResults.csv and the StatMetric key.
# The phase is driven only by the exported per-sample prediction tables of the seed runs, so no model is rebuilt: the detailed prediction tables of every Seed-* folder are aligned by the sample name, and every aligned sample is classified by its cross-seed failure behavior.
# StableCorrect means the cross-seed mean Dice reaches the fixed 0.9 boundary, PersistentFailure means the per-sample Dice stays at or below the configured FailureThreshold in at least 80 percent of the seed runs, and Fluctuating covers every remaining sample whose quality depends on the seed.
# The phase exports the per-sample stability table, the stability distribution figure (the stacked class bar plus the mean-versus-spread scatter), the per-seed error-rate profile, the top failed samples with their per-seed Dice columns, and the mean pixel confusion matrix derived from the per-seed <Split>CM.csv exports whose top off-diagonal pairs are reported as the top confused class pairs at the pixel level.
# All knobs come from the optional ErrorStability section of config.pytorch.yaml, every key defaults to a sensible value so the section can be omitted entirely, and the single-seed case is handled with a clear warning and single-seed statistics.

import argparse  # Import the argparse module for command-line interface.
import json  # Import the json module for reading and writing the JSON artifacts.
import numpy as np  # Import the numpy module under the alias used by the HMB helpers.
import pandas as pd  # Import the pandas module for the tabular artifact inputs and outputs.
from HMB.LoggingHelper import fprint  # Import the console printing helper.
from HMB.PlotsHelper import UpdateMatplotlibSettings  # Import the matplotlib publication style helper.
from HMB.SerializationHelper import NumpyEncoder, \
  ReadProjectConfig  # Import the configuration and JSON serialization helpers.
from matplotlib import pyplot as plt  # Import the pyplot module from matplotlib.
from pathlib import Path  # Import the Path module for filesystem paths.
from tqdm import tqdm  # Import the tqdm module for progress bars.
from typing import Dict, List, Optional, Tuple  # Import the typing constructs used in signatures.

# Define the fixed mean-Dice boundary of the stable-correct class (a sample is stable-correct when its cross-seed mean Dice reaches 0.9).
STABLE_CORRECT_DICE_THRESHOLD = 0.9
# Define the fixed failure-agreement fraction of the persistent-failure class (a sample fails persistently when its Dice stays at or below the configured FailureThreshold in at least 80 percent of the seed runs).
PERSISTENT_FAILURE_FRACTION = 0.8
# Define the maximum number of rows exported by the top failed samples table.
TOP_FAILED_SAMPLES_LIMIT = 10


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


# Load the per-sample Dice series of one detailed prediction table indexed by the sample name.
def LoadDetailedDiceSeries(csvPath: Path) -> pd.Series:
  # Report the table being loaded.
  fprint(f"Loading the detailed predictions from: {csvPath}")
  # Read the detailed prediction table into a DataFrame.
  predictionsFrame = pd.read_csv(csvPath)
  # Raise an explicit error when the sample-name column is missing.
  if ("SampleName" not in predictionsFrame.columns):
    # Fail loudly because the alignment key is unavailable.
    raise ValueError(f"The SampleName column is missing from {csvPath}.")
  # Raise an explicit error when the Dice column is missing.
  if ("Dice" not in predictionsFrame.columns):
    # Fail loudly because the stability metric is unavailable.
    raise ValueError(f"The Dice column is missing from {csvPath}.")
  # Build the per-sample Dice series indexed by the sample name.
  diceSeries = predictionsFrame.set_index("SampleName")["Dice"].astype(float)
  # Return the per-sample Dice series.
  return diceSeries


# Load one pixel confusion-matrix CSV exported by the main pipeline.
def LoadPixelConfusionMatrix(cmPath: Path) -> Optional[Tuple[List[str], List[str], np.ndarray]]:
  # Attempt the parse of the class-name-headed confusion CSV.
  try:
    # Read the confusion CSV with the first column as the row index.
    frame = pd.read_csv(cmPath, index_col=0)
    # Convert the frame into the floating-point matrix.
    matrix = frame.to_numpy(dtype=np.float64)
    # Collect the true-class row names.
    rowNames = [str(name) for name in frame.index.tolist()]
    # Collect the predicted-class column names.
    colNames = [str(name) for name in frame.columns.tolist()]
    # Return the parsed confusion block.
    return rowNames, colNames, matrix
  # Catch every parse failure of the confusion CSV.
  except Exception:
    # Report the skipped confusion file.
    fprint(f"Warning: the pixel confusion matrix at {cmPath} could not be parsed; it is skipped.")
    # Return the empty sentinel.
    return None


# Resolve the aligned sample-name list shared by every seed table.
def ResolveAlignedSampleNames(seedDiceSeries: Dict[str, pd.Series]) -> List[str]:
  # Resolve the seed names in their insertion order.
  seedNames = list(seedDiceSeries.keys())
  # Initialize the aligned name set with the first seed table.
  alignedNames = set(seedDiceSeries[seedNames[0]].index.tolist())
  # Iterate over every remaining seed table.
  for seedName in seedNames[1:]:
    # Intersect the aligned set with the sample names of the current seed table.
    alignedNames = alignedNames.intersection(set(seedDiceSeries[seedName].index.tolist()))
  # Return the sorted aligned name list.
  return sorted(alignedNames)


# Build the cross-seed per-sample stability rows from the aligned seed tables.
def BuildSampleStabilityRows(seedNames: List[str], seedDiceSeries: Dict[str, pd.Series], alignedSampleNames: List[str],
                             failureThreshold: float) -> List[Dict]:
  # Initialize the stability row list.
  stabilityRows = []
  # Iterate over every aligned sample name.
  for sampleName in alignedSampleNames:
    # Collect the Dice values of the sample across the seed runs.
    diceValues = [float(seedDiceSeries[seedName].loc[sampleName]) for seedName in seedNames]
    # Compute the cross-seed mean Dice of the sample.
    meanDice = float(np.mean(diceValues))
    # Compute the cross-seed population standard deviation of the Dice (the population convention keeps the single-seed case at zero instead of an undefined sample deviation).
    stdDice = float(np.std(diceValues))
    # Count the seed runs whose Dice stays at or below the failure threshold (the persistent-failure convention).
    failureCount = int(sum(1 for value in diceValues if (value <= failureThreshold)))
    # Resolve the failure-agreement fraction of the sample.
    failureFraction = float(failureCount) / float(len(diceValues))
    # Classify the sample as stable-correct when its mean Dice reaches the fixed boundary.
    if (meanDice >= STABLE_CORRECT_DICE_THRESHOLD):
      # Assign the stable-correct class.
      stabilityClass = "StableCorrect"
    # Classify the sample as a persistent failure when it fails in the required fraction of seed runs.
    elif (failureFraction >= PERSISTENT_FAILURE_FRACTION):
      # Assign the persistent-failure class.
      stabilityClass = "PersistentFailure"
    # Classify every remaining sample as fluctuating.
    else:
      # Assign the fluctuating class.
      stabilityClass = "Fluctuating"
    # Append the stability row of the sample.
    stabilityRows.append(
      {"SampleName"    : sampleName, "MeanDice": meanDice, "StdDice": stdDice, "FailureCount": failureCount,
       "StabilityClass": stabilityClass})
  # Return the stability rows.
  return stabilityRows


# Extract the top off-diagonal confused class pairs of the mean pixel confusion matrix.
def ExtractTopConfusedPairs(meanConfusion: np.ndarray, rowNames: List[str], colNames: List[str], topK: int) -> List[
  Dict]:
  # Initialize the confused pair record list.
  pairRecords = []
  # Iterate over every true-class row of the mean confusion matrix.
  for rowIdx in range(meanConfusion.shape[0]):
    # Resolve the row total of the true class for the pair rate.
    rowTotal = float(meanConfusion[rowIdx, :].sum())
    # Iterate over every predicted-class column of the row.
    for colIdx in range(meanConfusion.shape[1]):
      # Skip the diagonal of the correctly predicted pixels.
      if (rowIdx == colIdx):
        # Continue to the next pair.
        continue
      # Resolve the mean confused pixel mass of the pair.
      meanPixels = float(meanConfusion[rowIdx, colIdx])
      # Skip the pairs that never occur on average.
      if (meanPixels <= 0.0):
        # Continue to the next pair.
        continue
      # Append the confused pair record with its share of the true-class pixels.
      pairRecords.append({"TrueClass": rowNames[rowIdx], "PredClass": colNames[colIdx], "MeanPixels": meanPixels,
                          "MeanRate" : float(meanPixels / rowTotal) if (rowTotal > 0.0) else 0.0})
  # Sort the pair records by the mean pixel mass in descending order.
  pairRecords = sorted(pairRecords, key=lambda record: record["MeanPixels"], reverse=True)
  # Return the top-K confused pairs.
  return pairRecords[:int(topK)]


# Plot the stability distribution panel and the per-sample mean-versus-spread scatter.
def PlotStabilityDistribution(stabilityFrame: pd.DataFrame, outputPath: Path, dpi: int) -> None:
  # Guard the empty stability table.
  if (len(stabilityFrame) == 0):
    # Report the skipped figure.
    fprint("The stability table is empty; skipping the stability distribution figure.")
    # Return without plotting.
    return
  # Define the fixed drawing order of the three stability classes.
  classOrder = ["StableCorrect", "Fluctuating", "PersistentFailure"]
  # Define the fixed colors of the three stability classes.
  classColors = {"StableCorrect": "#55A868", "Fluctuating": "#DD8452", "PersistentFailure": "#C44E52"}
  # Create the two-panel stability figure.
  figure, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
  # Initialize the stacked bar bottom accumulator.
  stackBottom = 0.0
  # Iterate over every stability class in the drawing order.
  for className in classOrder:
    # Resolve the sample count of the current stability class.
    classCount = int((stabilityFrame["StabilityClass"] == className).sum())
    # Draw the stacked segment of the current stability class.
    axes[0].bar([0], [classCount], bottom=[stackBottom], width=0.45, color=classColors[className], label=className)
    # Annotate the segment with its count and share when the class carries samples.
    if (classCount > 0):
      # Place the count annotation inside the stacked segment.
      axes[0].text(0.0, stackBottom + classCount / 2.0,
                   f"{classCount} ({100.0 * classCount / len(stabilityFrame):.1f}%)", ha="center", va="center",
                   fontsize=9, color="white")
    # Advance the stacked bar bottom accumulator.
    stackBottom += float(classCount)
  # Configure the class distribution panel.
  axes[0].set_xticks([0])
  # Assign the single category tick label of the stacked bar.
  axes[0].set_xticklabels(["Aligned samples"])
  # Set the y-axis label of the distribution panel.
  axes[0].set_ylabel("Sample count")
  # Set the title of the distribution panel.
  axes[0].set_title("Cross-seed stability distribution")
  # Add the legend of the distribution panel.
  axes[0].legend(loc="best", fontsize=8)
  # Add a light grid to the distribution panel.
  axes[0].grid(True, axis="y", linestyle="--", alpha=0.6)
  # Iterate over every stability class in the drawing order for the scatter panel.
  for className in classOrder:
    # Resolve the subset of the current stability class.
    classSubset = stabilityFrame[stabilityFrame["StabilityClass"] == className]
    # Draw the mean-versus-spread scatter of the current class.
    axes[1].scatter(classSubset["MeanDice"], classSubset["StdDice"], color=classColors[className], label=className,
                    alpha=0.85, s=48)
  # Set the axis labels of the scatter panel.
  axes[1].set_xlabel("Cross-seed mean Dice")
  # Set the y-axis label of the scatter panel.
  axes[1].set_ylabel("Cross-seed std Dice")
  # Set the title of the scatter panel.
  axes[1].set_title("Per-sample mean versus spread, colored by the stability class")
  # Clamp the scatter axes to their meaningful ranges.
  axes[1].set_xlim([-0.02, 1.02])
  # Clamp the y-axis of the scatter panel.
  axes[1].set_ylim([-0.02, 1.02])
  # Add the legend of the scatter panel.
  axes[1].legend(loc="best", fontsize=8)
  # Add a light grid to the scatter panel.
  axes[1].grid(True, linestyle="--", alpha=0.6)
  # Tighten the layout of the figure.
  figure.tight_layout()
  # Save the figure at the configured resolution.
  figure.savefig(str(outputPath), dpi=dpi, bbox_inches="tight")
  # Close the figure to free memory.
  plt.close(figure)
  # Report the saved figure.
  fprint(f"The stability distribution figure was saved to {outputPath}")


# Plot the per-seed error-rate profile of the failed sample fraction.
def PlotErrorRateProfile(seedNames: List[str], errorRates: List[float], failureThreshold: float, outputPath: Path,
                         dpi: int) -> None:
  # Guard the empty seed list.
  if (len(seedNames) == 0):
    # Report the skipped figure.
    fprint("No seed run was analyzed; skipping the error-rate profile figure.")
    # Return without plotting.
    return
  # Create the per-seed error-rate figure.
  figure, axis = plt.subplots(figsize=(max(6.0, 1.2 * len(seedNames) + 2.0), 5.0))
  # Resolve the per-seed bar positions.
  positions = np.arange(len(seedNames))
  # Draw the per-seed failed-fraction bars.
  axis.bar(positions, errorRates, width=0.55, color="#C44E52", alpha=0.9)
  # Attach the value labels on top of every bar.
  for position, value in zip(positions, errorRates):
    # Place the failed-fraction label of the current seed.
    axis.text(position, value + 0.012, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
  # Configure the tick positions of the seed axis.
  axis.set_xticks(positions)
  # Assign the seed tick labels.
  axis.set_xticklabels(seedNames, rotation=30, ha="right")
  # Set the x-axis label of the profile.
  axis.set_xlabel("Seed run")
  # Set the y-axis label of the profile.
  axis.set_ylabel("Failed sample fraction")
  # Set the title of the profile with the configured failure boundary.
  axis.set_title(f"Per-seed error rate (per-sample Dice < {failureThreshold})")
  # Clamp the y-axis to the unit interval.
  axis.set_ylim([0.0, 1.05])
  # Add a light grid for readability.
  axis.grid(True, axis="y", linestyle="--", alpha=0.6)
  # Tighten the layout of the figure.
  figure.tight_layout()
  # Save the figure at the configured resolution.
  figure.savefig(str(outputPath), dpi=dpi, bbox_inches="tight")
  # Close the figure to free memory.
  plt.close(figure)
  # Report the saved figure.
  fprint(f"The error-rate profile figure was saved to {outputPath}")


# Execute the cross-seed error stability analysis of the reference experiment.
if (__name__ == "__main__"):
  # Apply the publication-quality matplotlib defaults.
  UpdateMatplotlibSettings()
  # Report the start of the phase.
  fprint("Starting the segmentation error stability analysis phase.")
  # Initialize the argument parser for the command-line interface.
  parser = argparse.ArgumentParser(description="Segmentation Error Stability Analysis")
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
  fprint(f"Using the split {targetSplit} for the cross-seed error stability analysis.")
  # Resolve the configured statistic key of the reference ranking.
  statMetricKey = str(config.get("StatMetric", "Dice"))
  # Report the configured statistic key.
  fprint(f"Using the statistic {statMetricKey} for the reference experiment ranking.")
  # Extract the error stability configuration section.
  stabilityConfig = config.get("ErrorStability", {}) or {}
  # Read the mean-Dice level below which a sample counts as failed.
  failureThreshold = float(stabilityConfig.get("FailureThreshold", 0.5))
  # Read the number of reported top confused class pairs.
  topConfusedPairs = int(stabilityConfig.get("TopConfusedPairs", 10))
  # Read the figure resolution of the exported figures.
  figureDpi = int(stabilityConfig.get("Dpi", 720))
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
  # Initialize the per-seed Dice series dictionary.
  seedDiceSeries = {}
  # Initialize the seed directory lookup by the seed name.
  seedDirByName = {}
  # Iterate over every seed run with a progress bar.
  for seedDir in tqdm(seedDirs, desc="Loading seed prediction tables", leave=False):
    # Resolve the detailed prediction table path of the seed run.
    detailedPath = seedDir / targetSplit / f"{targetSplit}DetailedPredictions.csv"
    # Skip the seed run when its detailed table is unavailable.
    if (not detailedPath.is_file()):
      # Report the skip reason.
      fprint(f"Skipping {seedDir.name}: the detailed predictions are missing at {detailedPath}.")
      # Continue to the next seed directory.
      continue
    # Load the per-sample Dice series of the seed run.
    seedDiceSeries[seedDir.name] = LoadDetailedDiceSeries(detailedPath)
    # Record the seed directory under its name.
    seedDirByName[seedDir.name] = seedDir
  # Raise an informative error when no seed run carries the detailed table.
  if (len(seedDiceSeries) == 0):
    # Fail loudly because the stability analysis needs at least one seed table.
    raise RuntimeError(
      f"No seed run of {experimentDir} carries the {targetSplit} detailed prediction table. Run the main pipeline first.")
  # Resolve the analyzed seed names in their sorted order.
  seedNames = list(seedDiceSeries.keys())
  # Warn about the reduced single-seed statistics.
  if (len(seedNames) == 1):
    # Report the single-seed caveat.
    fprint(
      f"Warning: only one seed run was found ({seedNames[0]}); the cross-seed statistics reduce to single-seed values (the std Dice is zero and the stability classes collapse to the per-sample mean behavior).")
  # Resolve the aligned sample names shared by every seed table.
  alignedSampleNames = ResolveAlignedSampleNames(seedDiceSeries)
  # Resolve the dropped sample count of the alignment.
  droppedSampleCount = int(len(seedDiceSeries[seedNames[0]].index.tolist()) - len(alignedSampleNames))
  # Warn when samples were dropped from the alignment.
  if (droppedSampleCount > 0):
    # Report the dropped sample count.
    fprint(
      f"Warning: {droppedSampleCount} sample(s) of the first seed table are absent from at least one other seed run and are excluded from the aligned analysis.")
  # Raise an explicit error when the aligned sample set is empty.
  if (len(alignedSampleNames) == 0):
    # Fail loudly because no sample is shared by every seed run.
    raise RuntimeError(
      "The seed runs share no aligned sample name; check that every seed run evaluated the same split.")
  # Report the aligned analysis size.
  fprint(f"Aligning {len(alignedSampleNames)} samples across {len(seedNames)} seed run(s).")
  # Build the per-sample cross-seed stability rows.
  stabilityRows = BuildSampleStabilityRows(seedNames, seedDiceSeries, alignedSampleNames, failureThreshold)
  # Convert the stability rows into a DataFrame.
  stabilityFrame = pd.DataFrame(stabilityRows)
  # Resolve the per-seed error rates (the fraction of aligned samples whose Dice stays below the failure threshold).
  seedErrorRates = [float(sum(
    1 for value in seedDiceSeries[seedName].loc[alignedSampleNames].tolist() if (value < failureThreshold))) / float(
    len(alignedSampleNames)) for seedName in seedNames]
  # Resolve the output directory of the experiment-level analysis.
  outputDir = experimentDir / "ErrorStabilityAnalysis"
  # Create the output directory of the analysis.
  outputDir.mkdir(parents=True, exist_ok=True)
  # Export the per-sample stability table.
  stabilityFrame.to_csv(outputDir / "SampleStability.csv", index=False)
  # Plot the stability distribution figure.
  PlotStabilityDistribution(stabilityFrame, outputDir / "StabilityDistribution.png", figureDpi)
  # Plot the per-seed error-rate profile figure.
  PlotErrorRateProfile(seedNames, seedErrorRates, failureThreshold, outputDir / "ErrorRateProfile.png", figureDpi)
  # Assemble the top failed sample rows with the per-seed Dice columns.
  topFailedRows = []
  # Collect the candidate rows that failed in at least one seed run.
  failedCandidates = [row for row in stabilityRows if (row["FailureCount"] > 0)]
  # Fall back to every aligned sample when no sample failed in any seed run.
  if (len(failedCandidates) == 0):
    # Report the fallback of the top failed table.
    fprint("No sample failed in any seed run; the top failed table reports the lowest mean-Dice samples instead.")
    # Use every stability row as the candidate list.
    failedCandidates = list(stabilityRows)
  # Sort the candidates by the mean Dice in ascending order.
  failedCandidates = sorted(failedCandidates, key=lambda row: row["MeanDice"])
  # Iterate over the top candidates up to the export limit.
  for stabilityRow in failedCandidates[:TOP_FAILED_SAMPLES_LIMIT]:
    # Copy the stability columns of the candidate row.
    tableRow = {"SampleName"    : stabilityRow["SampleName"], "MeanDice": stabilityRow["MeanDice"],
                "StdDice"       : stabilityRow["StdDice"], "FailureCount": stabilityRow["FailureCount"],
                "StabilityClass": stabilityRow["StabilityClass"]}
    # Attach the per-seed Dice column of every seed run.
    for seedName in seedNames:
      # Stamp the Dice of the current sample under the seed column.
      tableRow[f"Dice{seedName}"] = float(seedDiceSeries[seedName].loc[stabilityRow["SampleName"]])
    # Append the assembled table row.
    topFailedRows.append(tableRow)
  # Convert the top failed rows into a DataFrame.
  topFailedFrame = pd.DataFrame(topFailedRows)
  # Export the top failed samples table with the per-seed Dice columns.
  topFailedFrame.to_csv(outputDir / "TopFailedSamples.csv", index=False)
  # Report the exported top failed table size.
  fprint(f"The top failed samples table reports {len(topFailedRows)} sample(s).")
  # Initialize the confusion block collection list.
  confusionBlocks = []
  # Iterate over every analyzed seed run for the pixel confusion aggregation.
  for seedName in seedNames:
    # Resolve the pixel confusion CSV path of the seed run.
    cmPath = seedDirByName[seedName] / targetSplit / f"{targetSplit}CM.csv"
    # Skip the seed run when its confusion CSV is unavailable.
    if (not cmPath.is_file()):
      # Report the missing confusion file.
      fprint(f"Skipping the confusion matrix of {seedName}: the file is missing at {cmPath}.")
      # Continue to the next seed run.
      continue
    # Load the pixel confusion block of the seed run.
    confusionBlock = LoadPixelConfusionMatrix(cmPath)
    # Skip the seed run when its confusion block is unreadable.
    if (confusionBlock is None):
      # Continue to the next seed run.
      continue
    # Keep the confusion block when it is the reference block or matches the reference names and shape.
    if ((len(confusionBlocks) == 0) or (
      (confusionBlock[0] == confusionBlocks[0][0]) and (confusionBlock[1] == confusionBlocks[0][1]) and (
      confusionBlock[2].shape == confusionBlocks[0][2].shape))):
      # Append the confusion block to the collection.
      confusionBlocks.append(confusionBlock)
    # Warn and skip the mismatched confusion block.
    else:
      # Report the skipped mismatched block.
      fprint(f"Warning: the confusion matrix of {seedName} does not match the other seed runs; it is skipped.")
  # Resolve the mean pixel confusion matrix across the seed runs.
  meanConfusion = np.mean(np.stack([block[2] for block in confusionBlocks], axis=0), axis=0) if (
    len(confusionBlocks) > 0) else None
  # Initialize the top confused pair records.
  topPairRecords = []
  # Extract the top confused pairs when the mean confusion was resolved.
  if (meanConfusion is not None):
    # Extract the top off-diagonal pairs by their mean pixel mass (the top confused class pairs at the pixel level).
    topPairRecords = ExtractTopConfusedPairs(meanConfusion, confusionBlocks[0][0], confusionBlocks[0][1],
                                             topConfusedPairs)
    # Convert the top confused pairs into a DataFrame.
    topPairsFrame = pd.DataFrame(topPairRecords)
    # Export the top confused class pairs table.
    topPairsFrame.to_csv(outputDir / "TopConfusedPairs.csv", index=False)
    # Report the top confused pairs summary.
    fprint("Top confused class pairs (pixel level): " + (", ".join(
      f"{pair['TrueClass']} -> {pair['PredClass']} ({pair['MeanPixels']:.1f} pixels)" for pair in
      topPairRecords[:5]) if (topPairRecords) else "none."))
  # Warn when no confusion matrix could be aggregated.
  else:
    # Report the absent confusion aggregation.
    fprint("Warning: no readable pixel confusion matrix was found; the top confused pairs table is skipped.")
  # Resolve the stability class counts in the fixed reporting order.
  classOrder = ["StableCorrect", "Fluctuating", "PersistentFailure"]
  # Resolve the per-class sample counts of the stability distribution.
  stabilityCounts = {className: int((stabilityFrame["StabilityClass"] == className).sum()) for className in classOrder}
  # Resolve the per-class sample fractions of the stability distribution.
  stabilityFractions = {
    className: (float(stabilityCounts[className]) / float(len(stabilityFrame))) if (len(stabilityFrame) > 0) else 0.0
    for className in classOrder}
  # Resolve the per-seed error-rate lookup of the summary.
  errorRateBySeed = {seedName: float(rate) for seedName, rate in zip(seedNames, seedErrorRates)}
  # Resolve the cross-seed mean error rate.
  meanErrorRate = float(np.mean(seedErrorRates)) if (len(seedErrorRates) > 0) else 0.0
  # Assemble the summary dictionary with CamelCase keys.
  summaryDictionary = {
    "Experiment"                : experimentDir.name,
    "TargetSplit"               : targetSplit,
    "FailureThreshold"          : float(failureThreshold),
    "StableCorrectDiceThreshold": float(STABLE_CORRECT_DICE_THRESHOLD),
    "PersistentFailureFraction" : float(PERSISTENT_FAILURE_FRACTION),
    "Seeds"                     : list(seedNames),
    "NumSeeds"                  : int(len(seedNames)),
    "SingleSeedRun"             : bool(len(seedNames) == 1),
    "NumAlignedSamples"         : int(len(alignedSampleNames)),
    "DroppedSampleCount"        : int(droppedSampleCount),
    "StabilityCounts"           : stabilityCounts,
    "StabilityFractions"        : stabilityFractions,
    "PerSeedErrorRates"         : errorRateBySeed,
    "MeanErrorRate"             : float(meanErrorRate),
    "TopConfusedPairs"          : topPairRecords,
    "MeanPixelConfusionMatrix"  : meanConfusion.tolist() if (meanConfusion is not None) else None,
    "ConfusionRowNames"         : confusionBlocks[0][0] if (len(confusionBlocks) > 0) else [],
    "ConfusionColNames"         : confusionBlocks[0][1] if (len(confusionBlocks) > 0) else [],
    "TopFailedSampleCount"      : int(len(topFailedRows)),
  }
  # Write the summary JSON file with the numpy-safe encoder.
  with open(outputDir / "ErrorStabilitySummary.json", "w") as jsonFile:
    # Dump the summary dictionary with indentation.
    json.dump(summaryDictionary, jsonFile, indent=4, cls=NumpyEncoder)
  # Initialize the interpretation paragraph list.
  interpretationLines = []
  # Append the overview paragraph.
  interpretationLines.append(
    f"Phase 11 analyzed the cross-seed failure stability of the reference experiment {experimentDir.name} on the {targetSplit} split, aligning {len(alignedSampleNames)} samples across {len(seedNames)} seed run(s) ({', '.join(seedNames)}) purely from the exported detailed prediction tables. A sample is stable-correct when its cross-seed mean Dice reaches {STABLE_CORRECT_DICE_THRESHOLD}, a persistent failure when its Dice stays at or below the failure threshold {failureThreshold} in at least {100 * PERSISTENT_FAILURE_FRACTION:.0f} percent of the seed runs, and fluctuating otherwise.")
  # Append the stability distribution paragraph.
  interpretationLines.append(
    f"The stability distribution is {stabilityCounts['StableCorrect']} stable-correct ({100 * stabilityFractions['StableCorrect']:.1f}%), {stabilityCounts['Fluctuating']} fluctuating ({100 * stabilityFractions['Fluctuating']:.1f}%), and {stabilityCounts['PersistentFailure']} persistent-failure ({100 * stabilityFractions['PersistentFailure']:.1f}%) samples. The per-seed error rates (the fraction of aligned samples with Dice < {failureThreshold}) are " + ", ".join(
      f"{seedName}: {rate:.3f}" for seedName, rate in
      zip(seedNames, seedErrorRates)) + f", with the cross-seed mean {meanErrorRate:.3f}.")
  # Append the single-seed caveat when it applies.
  if (len(seedNames) == 1):
    # Append the single-seed caveat paragraph.
    interpretationLines.append(
      "Caveat: only one seed run was found, so every cross-seed statistic reduces to its single-seed value (the std Dice is zero and the persistent-failure class collapses to the per-sample failure flag); add more seed runs to unlock the true stability analysis.")
  # Append the persistent failure paragraph.
  interpretationLines.append(
    f"The top failed samples table lists {len(topFailedRows)} sample(s) ranked by their cross-seed mean Dice with their per-seed Dice columns; samples classified as persistent failures are the strongest label-noise or hard-sample candidates because every seed run fails them consistently.")
  # Append the confused pairs paragraph.
  if (len(topPairRecords) > 0):
    # Append the pixel-level confused pairs paragraph.
    interpretationLines.append(
      "Top confused class pairs (pixel level) from the mean pixel confusion matrix across the seed runs: " + ", ".join(
        f"{pair['TrueClass']} predicted as {pair['PredClass']} ({pair['MeanPixels']:.1f} mean pixels, {100 * pair['MeanRate']:.1f}% of the true-class pixels)"
        for pair in topPairRecords[
          :5]) + ". The pairs rank the off-diagonal pixel mass, the segmentation counterpart of the classification confusion pairs.")
  # Append the absent-confusion paragraph when it applies.
  else:
    # Append the absent-confusion paragraph.
    interpretationLines.append(
      "No readable pixel confusion matrix was available, so the top confused class pairs could not be derived for this experiment.")
  # Write the interpretation text file.
  with open(outputDir / "Interpretation.txt", "w") as textFile:
    # Write the joined interpretation paragraphs.
    textFile.write("\n\n".join(interpretationLines))
  # Report the completion of the phase.
  fprint(f"Segmentation error stability analysis complete. The artifacts were saved to {outputDir}.")

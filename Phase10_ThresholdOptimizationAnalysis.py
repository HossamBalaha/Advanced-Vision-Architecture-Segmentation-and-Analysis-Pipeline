# ==============================================================================
# PHASE 10 - THRESHOLD OPTIMIZATION ANALYSIS.
# ==============================================================================
# Post-hoc per-class probability-scale tuning of the reference experiment, resolved exactly like the other analysis phases through RawResults.csv and the StatMetric key.
# For every seed run of the experiment the phase rebuilds the architecture from the recorded ConfigUsed.yaml, reloads the best checkpoint, streams the tuning split once, and caches every per-sample probability volume together with its ground-truth label map in memory (the 64x64 smoke grid is tiny; for large images the cache costs about numSamples * numChannels * height * width * 4 bytes - roughly 3 GB for one thousand 512x512 three-class volumes - so the memory budget is documented at the streaming helper instead of silently swapping to disk).
# A deterministic coordinate-ascent search then tunes one decision scale per class over the configured grid, maximizing the per-sample StatMetric of the Phase1 engine averaged over the tuning split: the multi-class task multiplies every class probability channel by its scale and takes the per-pixel argmax, while the binary task applies the single foreground scale to the sigmoid probability before the fixed 0.5 threshold.
# The learned scales are applied to the TargetSplit (streamed the same way) and compared against the plain argmax baseline through the per-sample metric deltas, the split-level mean delta with its paired bootstrap confidence interval, and the per-class Dice and IoU profiles before and after the tuning.
# All knobs come from the optional ThresholdAnalysis section of config.pytorch.yaml, and every key defaults to a sensible value so the section can be omitted entirely.

import argparse  # Import the argparse module for command-line interface.
import json  # Import the json module for reading the split metrics and writing the summaries.
import numpy as np  # Import the numpy module under the alias used by the HMB helpers.
import pandas as pd  # Import the pandas module for the tabular artifact inputs and outputs.
import torch  # Import the torch module for the rebuilt segmentation models.
from HMB.LoggingHelper import fprint  # Import the console printing helper.
from HMB.PlotsHelper import UpdateMatplotlibSettings  # Import the matplotlib publication style helper.
from HMB.PyTorchHelper import LoadModel  # Import the checkpoint loading helper.
from HMB.SerializationHelper import NumpyEncoder, \
  ReadProjectConfig  # Import the configuration and JSON serialization helpers.
from HMB.StatisticalAnalysisHelper import BootstrapConfidenceInterval, PairedTTest, \
  WilcoxonSignedRankTest  # Import the paired statistical helpers.
from matplotlib import pyplot as plt  # Import the pyplot module from matplotlib.
from pathlib import Path  # Import the Path module for filesystem paths.
from tqdm import tqdm  # Import the tqdm module for progress bars.
from typing import Dict, List, Tuple  # Import the typing constructs used in signatures.
from Phase1_PyTorchUNetSegmentationPipeline import BuildSegmentationModel, ComputePredictionFromLogits, \
  ComputeSampleMetrics, PyTorchSegmentationDataPipeline  # Import the frozen Phase1 engine helpers.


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


# Resolve the configured statistic key onto the Phase1 per-sample metric key.
def ResolveSampleMetricKey(statMetricKey: str) -> str:
  # Define the supported per-sample metric keys of the ComputeSampleMetrics block.
  supportedKeys = ["Dice", "IoU", "Precision", "Recall", "F1", "PixelAccuracy", "OverallPixelAccuracy"]
  # Normalize the configured statistic key.
  cleanedKey = str(statMetricKey).strip()
  # Fall back to the Dice key when the configured statistic is unsupported at the sample level.
  if (cleanedKey not in supportedKeys):
    # Report the fallback to the per-sample Dice default.
    fprint(
      f"The StatMetric {cleanedKey} is not a per-sample metric key; falling back to Dice for the tuning objective.")
    # Switch the objective key to the Dice default.
    cleanedKey = "Dice"
  # Return the resolved per-sample metric key.
  return cleanedKey


# Stream one split once and cache every per-sample probability volume and ground-truth map.
def StreamSplitProbabilityCache(model: torch.nn.Module, dataLoader: torch.utils.data.DataLoader, taskMode: str,
                                device: str, splitLabel: str) -> Dict:
  # Memory note: the cache holds one float32 probability volume of (numChannels, height, width) and one int64 ground-truth map of (height, width) per sample, so a split of one thousand 512x512 three-class volumes costs about 3 GB; the 64x64 smoke grid is tiny, and larger datasets should keep the streamed splits small or extend this helper with a disk-backed cache before scaling up.
  # Initialize the per-sample probability volume list.
  probabilityMaps = []
  # Initialize the per-sample ground-truth label map list.
  groundTruthMaps = []
  # Initialize the per-sample name list.
  sampleNames = []
  # Initialize the running sample index of the split.
  sampleIndex = 0
  # Move the model to the target device.
  model = model.to(device)
  # Switch the model to evaluation mode.
  model.eval()
  # Disable the gradient computation of the streaming pass.
  with torch.no_grad():
    # Iterate over the split batches with a progress bar.
    for inputs, masks in tqdm(dataLoader, desc=f"Streaming {splitLabel}", leave=False):
      # Move the input batch to the target device.
      inputs = inputs.to(device)
      # Run the forward pass of the segmentation model.
      logits = model(inputs)
      # Convert the logits into the probability volumes through the Phase1 helper.
      probabilities, _ = ComputePredictionFromLogits(logits, taskMode)
      # Move the ground-truth masks to the numpy device.
      masksNumpy = masks.numpy()
      # Iterate over every sample of the current batch.
      for batchIdx in range(probabilities.shape[0]):
        # Append the probability volume of the current sample.
        probabilityMaps.append(probabilities[batchIdx])
        # Append the ground-truth label map of the current sample.
        groundTruthMaps.append(masksNumpy[batchIdx])
        # Append the sample file stem of the current sample.
        sampleNames.append(Path(dataLoader.dataset.imageFiles[sampleIndex]).stem)
        # Advance the running sample index of the split.
        sampleIndex += 1
  # Return the cached split bundle.
  return {"Probabilities": probabilityMaps, "GroundTruthMaps": groundTruthMaps, "SampleNames": sampleNames}


# Apply one per-class scale vector to a cached probability volume and return the label map.
def ApplyClassScalesToSample(probabilityMap: np.ndarray, classScales: np.ndarray, taskMode: str) -> np.ndarray:
  # Resolve the binary task labeling through the single foreground scale.
  if (taskMode == "binary"):
    # Scale the sigmoid foreground probability channel before the fixed 0.5 threshold.
    scaledForeground = probabilityMap[1, :, :] * float(classScales[0])
    # Threshold the scaled foreground probability into the binary label map.
    return (scaledForeground > 0.5).astype(np.int64)
  # Broadcast the per-class scales onto the class channel of the multi-class volume.
  scaledProbabilities = probabilityMap * np.asarray(classScales, dtype=np.float32)[:, None, None]
  # Take the per-pixel argmax of the scaled class probabilities.
  return np.argmax(scaledProbabilities, axis=0).astype(np.int64)


# Compute the split-level tuning objective under one per-class scale vector.
def ComputeScaledObjective(splitCache: Dict, classScales: np.ndarray, taskMode: str, classLabels: List[int],
                           metricKey: str) -> float:
  # Initialize the per-sample objective collector.
  objectiveValues = []
  # Iterate over every cached sample of the split.
  for sampleIdx in range(len(splitCache["SampleNames"])):
    # Apply the scale vector to the cached probability volume of the sample.
    predMap = ApplyClassScalesToSample(splitCache["Probabilities"][sampleIdx], classScales, taskMode)
    # Compute the per-sample metric block through the Phase1 helper (the block also carries the guarded boundary family, and only the configured key is consumed here, keeping the objective identical to the reported per-sample metrics).
    metricBlock = ComputeSampleMetrics(predMap, splitCache["GroundTruthMaps"][sampleIdx], classLabels, taskMode)
    # Collect the configured objective key of the sample.
    objectiveValues.append(float(metricBlock[metricKey]))
  # Return the guarded split-level mean of the objective.
  return float(np.mean(objectiveValues)) if (len(objectiveValues) > 0) else 0.0


# Search the per-class probability scales maximizing the tuning objective through coordinate ascent.
def OptimizeClassScales(splitCache: Dict, scaleGrid: List[float], numPasses: int, taskMode: str, classLabels: List[int],
                        metricKey: str, tunableClassNames: List[str]) -> Tuple[np.ndarray, float, List[Dict]]:
  # Initialize the working scales at the unit argmax baseline.
  classScales = np.ones(len(tunableClassNames), dtype=np.float64)
  # Score the unit baseline scales on the tuning split.
  bestObjective = ComputeScaledObjective(splitCache, classScales, taskMode, classLabels, metricKey)
  # Initialize the trajectory row list of the coordinate ascent.
  trajectoryRows = []
  # Resolve the total number of scale trials of the requested passes.
  totalTrials = int(numPasses) * len(tunableClassNames) * len(scaleGrid)
  # Create the progress bar of the coordinate-ascent trials.
  trialBar = tqdm(total=max(totalTrials, 1), desc="Coordinate ascent trials", leave=False)
  # Iterate over the requested number of coordinate-ascent passes.
  for passIdx in range(int(numPasses)):
    # Flag whether the current sweep improved the objective.
    improved = False
    # Iterate over every tunable class dimension in turn.
    for classIdx, className in enumerate(tunableClassNames):
      # Resolve the current fixed scale of the class dimension.
      originalScale = float(classScales[classIdx])
      # Initialize the best candidate objective of the dimension sweep.
      bestCandidateObjective = bestObjective
      # Initialize the best candidate scale of the dimension sweep.
      bestCandidateScale = originalScale
      # Iterate over every candidate scale of the configured grid.
      for candidateScale in scaleGrid:
        # Advance the trial progress bar.
        trialBar.update(1)
        # Skip the candidate equal to the currently fixed scale.
        if (np.isclose(candidateScale, originalScale)):
          # Continue to the next candidate.
          continue
        # Copy the working scales for the current trial.
        trialScales = classScales.copy()
        # Place the candidate scale onto the class dimension.
        trialScales[classIdx] = float(candidateScale)
        # Compute the objective under the trial scales.
        candidateObjective = ComputeScaledObjective(splitCache, trialScales, taskMode, classLabels, metricKey)
        # Keep the candidate when it improves the sweep best.
        if (candidateObjective > bestCandidateObjective):
          # Record the improved candidate objective.
          bestCandidateObjective = candidateObjective
          # Record the improved candidate scale.
          bestCandidateScale = float(candidateScale)
      # Apply the best candidate scale of the dimension sweep.
      classScales[classIdx] = bestCandidateScale
      # Record the trajectory row of the class sweep.
      trajectoryRows.append({"Pass"     : passIdx + 1, "Class": className, "ChosenScale": float(bestCandidateScale),
                             "Objective": float(bestCandidateObjective)})
      # Update the running objective when the dimension improved it.
      if (bestCandidateObjective > bestObjective):
        # Record the improved objective.
        bestObjective = bestCandidateObjective
        # Flag the sweep as improving.
        improved = True
    # Stop early when a full sweep no longer improves the objective.
    if (not improved):
      # Break out of the pass loop.
      break
  # Close the trial progress bar.
  trialBar.close()
  # Return the tuned scales, the best objective, and the trajectory rows.
  return classScales, bestObjective, trajectoryRows


# Compute the per-class pixel Dice and IoU table of one scale labeling of a split.
def ComputePerClassPixelTable(splitCache: Dict, classScales: np.ndarray, taskMode: str, classNames: List[str],
                              classLabels: List[int]) -> List[Dict]:
  # Collect the evaluated class labels (the background plus every positive class).
  statLabels = [0] + list(classLabels)
  # Initialize the true-positive accumulator per label.
  tpCounts = np.zeros(len(statLabels), dtype=np.int64)
  # Initialize the false-positive accumulator per label.
  fpCounts = np.zeros(len(statLabels), dtype=np.int64)
  # Initialize the false-negative accumulator per label.
  fnCounts = np.zeros(len(statLabels), dtype=np.int64)
  # Iterate over every cached sample of the split.
  for sampleIdx in range(len(splitCache["SampleNames"])):
    # Apply the scale vector to the cached probability volume of the sample.
    predMap = ApplyClassScalesToSample(splitCache["Probabilities"][sampleIdx], classScales, taskMode)
    # Resolve the ground-truth label map of the sample.
    gtMap = splitCache["GroundTruthMaps"][sampleIdx]
    # Iterate over every evaluated class label.
    for labelIdx, classLabel in enumerate(statLabels):
      # Accumulate the true positives of the current class.
      tpCounts[labelIdx] += int(((predMap == classLabel) & (gtMap == classLabel)).sum())
      # Accumulate the false positives of the current class.
      fpCounts[labelIdx] += int(((predMap == classLabel) & (gtMap != classLabel)).sum())
      # Accumulate the false negatives of the current class.
      fnCounts[labelIdx] += int(((predMap != classLabel) & (gtMap == classLabel)).sum())
  # Initialize the per-class metric row list.
  classRows = []
  # Iterate over every evaluated class label.
  for labelIdx, classLabel in enumerate(statLabels):
    # Resolve the class name of the current label.
    className = classNames[classLabel] if (classLabel < len(classNames)) else f"Class{classLabel}"
    # Compute the guarded pixel Dice of the current class.
    classDice = float(2 * tpCounts[labelIdx] / (2 * tpCounts[labelIdx] + fpCounts[labelIdx] + fnCounts[labelIdx])) if (
      (2 * tpCounts[labelIdx] + fpCounts[labelIdx] + fnCounts[labelIdx]) > 0) else 1.0
    # Compute the guarded pixel IoU of the current class.
    classIou = float(tpCounts[labelIdx] / (tpCounts[labelIdx] + fpCounts[labelIdx] + fnCounts[labelIdx])) if (
      (tpCounts[labelIdx] + fpCounts[labelIdx] + fnCounts[labelIdx]) > 0) else 1.0
    # Append the per-class metric row.
    classRows.append({"ClassName": className, "Dice": classDice, "IoU": classIou})
  # Return the per-class metric rows.
  return classRows


# Plot the per-class before-and-after panels together with the bootstrap delta interval.
def PlotTuningImprovement(baselineClassRows: List[Dict], tunedClassRows: List[Dict], statMetricKey: str,
                          meanDelta: float, ciLow: float, ciHigh: float, outputPath: Path, dpi: int) -> None:
  # Resolve the class names of the per-class table.
  classNames = [row["ClassName"] for row in baselineClassRows]
  # Resolve the number of compared classes.
  numClasses = len(classNames)
  # Guard the empty class table.
  if (numClasses == 0):
    # Report the skipped figure.
    fprint("No per-class metrics were resolved; skipping the tuning improvement figure.")
    # Return without plotting.
    return
  # Create the three-panel improvement figure.
  figure, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
  # Resolve the grouped bar positions of the classes.
  positions = np.arange(numClasses)
  # Draw the baseline Dice bars of the first panel.
  axes[0].bar(positions - 0.2, [row["Dice"] for row in baselineClassRows], width=0.4, color="#4C72B0",
              label="Argmax baseline")
  # Draw the tuned Dice bars of the first panel.
  axes[0].bar(positions + 0.2, [row["Dice"] for row in tunedClassRows], width=0.4, color="#DD8452",
              label="Tuned scales")
  # Attach the class tick labels of the first panel.
  axes[0].set_xticks(positions)
  # Assign the class tick labels of the first panel.
  axes[0].set_xticklabels(classNames, rotation=30, ha="right")
  # Set the labels and title of the first panel.
  axes[0].set_xlabel("Class")
  # Set the y-axis label of the first panel.
  axes[0].set_ylabel("Pixel Dice")
  # Set the panel title of the Dice comparison.
  axes[0].set_title("Per-class Dice before and after tuning")
  # Add the legend of the first panel.
  axes[0].legend(loc="best", fontsize=8)
  # Add a light grid to the first panel.
  axes[0].grid(True, axis="y", linestyle="--", alpha=0.6)
  # Draw the baseline IoU bars of the second panel.
  axes[1].bar(positions - 0.2, [row["IoU"] for row in baselineClassRows], width=0.4, color="#4C72B0",
              label="Argmax baseline")
  # Draw the tuned IoU bars of the second panel.
  axes[1].bar(positions + 0.2, [row["IoU"] for row in tunedClassRows], width=0.4, color="#DD8452", label="Tuned scales")
  # Attach the class tick labels of the second panel.
  axes[1].set_xticks(positions)
  # Assign the class tick labels of the second panel.
  axes[1].set_xticklabels(classNames, rotation=30, ha="right")
  # Set the labels and title of the second panel.
  axes[1].set_xlabel("Class")
  # Set the y-axis label of the second panel.
  axes[1].set_ylabel("Pixel IoU")
  # Set the panel title of the IoU comparison.
  axes[1].set_title("Per-class IoU before and after tuning")
  # Add the legend of the second panel.
  axes[1].legend(loc="best", fontsize=8)
  # Add a light grid to the second panel.
  axes[1].grid(True, axis="y", linestyle="--", alpha=0.6)
  # Draw the zero reference line of the delta panel.
  axes[2].axhline(0.0, color="gray", linestyle="--", lw=1.0)
  # Clamp the confidence whisker lengths to the non-negative range.
  lowerWhisker = max(meanDelta - ciLow, 0.0)
  # Clamp the upper confidence whisker to the non-negative range.
  upperWhisker = max(ciHigh - meanDelta, 0.0)
  # Draw the mean delta point with the bootstrap confidence whiskers.
  axes[2].errorbar([0], [meanDelta], yerr=[[lowerWhisker], [upperWhisker]], fmt="o", color="#C44E52", capsize=6, lw=2.0,
                   markersize=8)
  # Annotate the mean delta and its confidence interval.
  axes[2].text(0.06, meanDelta, f"Mean delta {meanDelta:+.4f}\nCI [{ciLow:+.4f}, {ciHigh:+.4f}]", fontsize=9,
               va="center")
  # Set the labels and title of the delta panel.
  axes[2].set_xlabel("Tuned scales minus argmax baseline")
  # Set the y-axis label of the delta panel.
  axes[2].set_ylabel(f"Paired {statMetricKey} delta")
  # Set the panel title of the bootstrap interval.
  axes[2].set_title(f"Split-level mean {statMetricKey} delta with the bootstrap CI")
  # Add a light grid to the delta panel.
  axes[2].grid(True, linestyle="--", alpha=0.6)
  # Clamp the delta y-axis around the interval for readability.
  axes[2].set_ylim([min(0.0, ciLow) - 0.05, max(0.0, ciHigh) + 0.05])
  # Remove the x ticks of the single-point panel.
  axes[2].set_xticks([])
  # Tighten the layout of the figure.
  figure.tight_layout()
  # Save the figure at the configured resolution.
  figure.savefig(str(outputPath), dpi=dpi, bbox_inches="tight")
  # Close the figure to free memory.
  plt.close(figure)
  # Report the saved figure.
  fprint(f"The tuning improvement figure was saved to {outputPath}")


# Execute the threshold optimization analysis of the reference experiment.
if (__name__ == "__main__"):
  # Apply the publication-quality matplotlib defaults.
  UpdateMatplotlibSettings()
  # Report the start of the phase.
  fprint("Starting the threshold optimization analysis phase.")
  # Initialize the argument parser for the command-line interface.
  parser = argparse.ArgumentParser(description="Threshold Optimization Analysis")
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
  # Report the target split being used.
  fprint(f"Using the split {targetSplit} for the tuned-versus-baseline comparison.")
  # Resolve the configured statistic key of the reference ranking and the tuning objective.
  statMetricKey = str(config.get("StatMetric", "Dice"))
  # Report the configured statistic key.
  fprint(f"Using the statistic {statMetricKey} for the reference ranking and the tuning objective.")
  # Extract the threshold analysis configuration section.
  thresholdConfig = config.get("ThresholdAnalysis", {}) or {}
  # Resolve the capitalized tuning split name.
  tuningSplit = str(thresholdConfig.get("TuningSplit", "val")).strip().lower().capitalize()
  # Report the tuning split being used.
  fprint(f"Using the split {tuningSplit} for the per-class scale tuning.")
  # Warn when the tuning and target splits coincide.
  if (tuningSplit == targetSplit):
    # Report the overfitting caveat of tuning on the evaluated split.
    fprint("Warning: the tuning split equals the target split, so the tuned scales are fit on the evaluated data.")
  # Read the candidate scale grid of the coordinate ascent.
  scaleGrid = [float(value) for value in thresholdConfig.get("ScaleGrid", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0])]
  # Report the candidate scale grid.
  fprint(f"Candidate scale grid: {scaleGrid}")
  # Read the number of coordinate-ascent passes.
  numPasses = int(thresholdConfig.get("CoordinateAscentPasses", 2))
  # Read the number of paired bootstrap resamples.
  bootstrapSamples = int(thresholdConfig.get("BootstrapSamples", 1000))
  # Read the random seed controlling the bootstrap resampling.
  bootstrapSeed = int(thresholdConfig.get("BootstrapSeed", 42))
  # Read the significance level of the confidence interval.
  alphaLevel = float(config.get("CrossStatAlpha", 0.05))
  # Read the figure resolution of the exported figures.
  figureDpi = int(thresholdConfig.get("Dpi", 720))
  # Clamp the bootstrap resample count to the minimum accepted by the HMB helper.
  effectiveBootstrapSamples = max(100, bootstrapSamples)
  # Resolve the per-sample objective key of the Phase1 metric block.
  objectiveKey = ResolveSampleMetricKey(statMetricKey)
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
  # Resolve the optional explicit checkpoint path of the configuration.
  specificCheckpoint = config.get("SpecificCheckpointPath", None)
  # Iterate over every seed run with a progress bar.
  for seedDir in tqdm(seedDirs, desc="Threshold analysis seeds", leave=False):
    # Report the current seed run being processed.
    fprint(f"Processing the seed run: {seedDir.name}")
    # Resolve the effective configuration file of the seed run.
    configUsedPath = seedDir / "ConfigUsed.yaml"
    # Raise an explicit error when the effective configuration is missing.
    if (not configUsedPath.is_file()):
      # Fail loudly because the architecture cannot be rebuilt without the recorded configuration.
      raise FileNotFoundError(
        f"ConfigUsed.yaml not found at {configUsedPath}. Cannot rebuild the model of {seedDir.name}.")
    # Load the recorded effective configuration of the seed run.
    runConfig = ReadProjectConfig(str(configUsedPath))
    # Resolve the target split metrics file of the seed run.
    metricsPath = seedDir / targetSplit / f"{targetSplit}EvaluationMetrics.json"
    # Raise an explicit error when the split metrics file is missing.
    if (not metricsPath.is_file()):
      # Fail loudly because the task metadata cannot be resolved.
      raise FileNotFoundError(f"The split evaluation metrics are missing at {metricsPath}.")
    # Load the split evaluation metrics of the seed run.
    with open(metricsPath, "r") as metricsFile:
      # Parse the split evaluation metrics JSON.
      splitMetrics = json.load(metricsFile)
    # Resolve the segmentation task mode of the recorded evaluation.
    taskMode = str(splitMetrics.get("TaskMode", "multiclass"))
    # Resolve the ordered class name list of the recorded evaluation.
    classNames = [str(name) for name in splitMetrics.get("ClassNames", [])]
    # Resolve the positive class label list of the recorded evaluation.
    classLabels = [int(label) for label in splitMetrics.get("ClassLabels", [])]
    # Resolve the model output channel count of the recorded evaluation.
    modelChannels = int(splitMetrics.get("NumClasses", (len(classLabels) + 1)))
    # Resolve the model architecture name from the recorded configuration.
    modelName = str(runConfig.get("ModelName", experimentDir.name.split("-")[1]))
    # Resolve the checkpoint path of the seed run (the specific checkpoint overrides the best checkpoint).
    checkpointPath = Path(str(specificCheckpoint)) if (specificCheckpoint) else (seedDir / "BestModelCheckpoint.pth")
    # Raise an explicit error when the checkpoint file is missing.
    if (not checkpointPath.is_file()):
      # Fail loudly because the tuned scales cannot be evaluated without the trained weights.
      raise FileNotFoundError(
        f"The model checkpoint is missing at {checkpointPath}. Cannot evaluate the seed run {seedDir.name}.")
    # Resolve the computation device preference from the recorded configuration.
    devicePref = str(runConfig.get("Device", config.get("Device", "cpu")))
    # Resolve the effective computation device.
    device = "cuda" if ((devicePref == "auto") and (torch.cuda.is_available())) else (
      "cpu" if (devicePref == "auto") else devicePref)
    # Report the rebuilt architecture and the resolved device.
    fprint(f"Rebuilding {modelName} with {modelChannels} output channels on the device {device}.")
    # Rebuild the architecture from the recorded configuration.
    model = BuildSegmentationModel(
      modelName,
      inputChannels=int(runConfig.get("InputChannels", 3)),
      numClasses=modelChannels,
      baseChannels=int(runConfig.get("BaseChannels", 64)),
      depth=int(runConfig.get("Depth", 4)),
      upMode=str(runConfig.get("UpMode", "transpose")),
      norm=str(runConfig.get("Norm", "batch")),
      dropout=float(runConfig.get("Dropout", 0.0)),
    )
    # Load the best checkpoint weights into the rebuilt architecture.
    model = LoadModel(model, filename=str(checkpointPath), device=device)
    # Raise a clear error when the checkpoint could not be loaded.
    if (model is None):
      # Fail loudly because the phase cannot proceed without the trained weights.
      raise RuntimeError(f"Loading the checkpoint failed for {seedDir.name} (checkpoint path: {checkpointPath}).")
    # Instantiate the unified segmentation data pipeline of the Phase1 engine without augmentation.
    pipeline = PyTorchSegmentationDataPipeline(
      dataDir=str(runConfig.get("DataDir", config.get("DataDir", "./Data"))),
      batchSize=int(runConfig.get("BatchSize", 4)),
      imageSize=int(runConfig.get("ImageSize", 256)),
      inputChannels=int(runConfig.get("InputChannels", 3)),
      numClasses=None,
      useAugmentation=False,
      numWorkers=int(runConfig.get("NumWorkers", 0)),
      splitRatio=tuple((runConfig.get("DataSplit", {}) or {}).get("Ratio", [0.8, 0.1, 0.1])),
      splitSeed=int((runConfig.get("DataSplit", {}) or {}).get("Seed", 1337)),
    )
    # Warn when the pipeline resolved a different task metadata than the recorded evaluation.
    if ((pipeline.taskMode != taskMode) or (list(pipeline.classLabels) != classLabels)):
      # Report the metadata mismatch and the precedence of the recorded values.
      fprint(
        f"Warning: the data pipeline resolved taskMode {pipeline.taskMode} with classLabels {pipeline.classLabels}; the recorded evaluation metadata ({taskMode}, {classLabels}) takes precedence.")
    # Map the split names onto the pipeline loader slots.
    loaderBySplit = {"Train": pipeline.train, "Val": pipeline.val, "Test": pipeline.test}
    # Resolve the tuning loader of the seed run.
    tuningLoader = loaderBySplit.get(tuningSplit, None)
    # Fall back to an available loader when the tuning split loader is missing.
    if (tuningLoader is None):
      # Alias the validation loader or the testing loader for the tuning pass.
      tuningLoader = pipeline.val if (pipeline.val is not None) else pipeline.test
      # Report the alias fallback of the tuning loader.
      fprint(f"Warning: the {tuningSplit} loader is missing; an available split loader is aliased for the tuning pass.")
    # Resolve the target loader of the seed run.
    targetLoader = loaderBySplit.get(targetSplit, None)
    # Fall back to an available loader when the target split loader is missing.
    if (targetLoader is None):
      # Alias the testing loader or the validation loader for the target pass.
      targetLoader = pipeline.test if (pipeline.test is not None) else pipeline.val
      # Report the alias fallback of the target loader.
      fprint(f"Warning: the {targetSplit} loader is missing; an available split loader is aliased for the target pass.")
    # Raise an explicit error when no loader could be resolved.
    if ((tuningLoader is None) or (targetLoader is None)):
      # Fail loudly because the phase needs both splits.
      raise RuntimeError(
        f"The data pipeline of {seedDir.name} resolved no usable loader for the {tuningSplit} or {targetSplit} split.")
    # Stream the tuning split once and cache its probability volumes.
    tuningCache = StreamSplitProbabilityCache(model, tuningLoader, taskMode, device, tuningSplit)
    # Stream the target split once and cache its probability volumes.
    targetCache = StreamSplitProbabilityCache(model, targetLoader, taskMode, device, targetSplit)
    # Raise an explicit error when the target split cache is empty.
    if (len(targetCache["SampleNames"]) == 0):
      # Fail loudly because the comparison needs at least one target sample.
      raise RuntimeError(f"The target split of {seedDir.name} resolved zero samples.")
    # Report the resolved cache sizes of the seed run.
    fprint(
      f"{seedDir.name}: cached {len(tuningCache['SampleNames'])} {tuningSplit} samples and {len(targetCache['SampleNames'])} {targetSplit} samples.")
    # Resolve the tunable class dimensions of the task mode (the binary task tunes the single foreground scale, while the multi-class task tunes every class channel including the background).
    tunableClassNames = [classNames[1]] if ((taskMode == "binary") and (len(classNames) > 1)) else list(classNames)
    # Fall back to generic dimension names when the class names are unavailable.
    if (len(tunableClassNames) == 0):
      # Derive the generic tunable names from the task mode.
      tunableClassNames = ["Foreground"] if (taskMode == "binary") else [f"Class{idx}" for idx in range(modelChannels)]
    # Resolve the unit baseline scales of the argmax labeling.
    baselineScales = np.ones(len(tunableClassNames), dtype=np.float64)
    # Compute the baseline objective on the tuning split.
    tuningBaselineObjective = ComputeScaledObjective(tuningCache, baselineScales, taskMode, classLabels, objectiveKey)
    # Run the coordinate-ascent search over the cached tuning split.
    tunedScales, tuningTunedObjective, trajectoryRows = OptimizeClassScales(tuningCache, scaleGrid, numPasses, taskMode,
                                                                            classLabels, objectiveKey,
                                                                            tunableClassNames)
    # Report the tuning outcome of the seed run.
    fprint(
      f"{seedDir.name}: the tuning objective moved from {tuningBaselineObjective:.6f} to {tuningTunedObjective:.6f} on the {tuningSplit} split.")
    # Compute the baseline objective on the target split.
    targetBaselineObjective = ComputeScaledObjective(targetCache, baselineScales, taskMode, classLabels, objectiveKey)
    # Compute the tuned objective on the target split.
    targetTunedObjective = ComputeScaledObjective(targetCache, tunedScales, taskMode, classLabels, objectiveKey)
    # Initialize the per-sample comparison row list.
    comparisonRows = []
    # Initialize the per-sample baseline objective collector.
    baselineObjectiveValues = []
    # Initialize the per-sample tuned objective collector.
    tunedObjectiveValues = []
    # Iterate over every cached target sample.
    for sampleIdx in range(len(targetCache["SampleNames"])):
      # Apply the baseline scales to the cached probability volume.
      baselinePredMap = ApplyClassScalesToSample(targetCache["Probabilities"][sampleIdx], baselineScales, taskMode)
      # Apply the tuned scales to the cached probability volume.
      tunedPredMap = ApplyClassScalesToSample(targetCache["Probabilities"][sampleIdx], tunedScales, taskMode)
      # Compute the baseline per-sample metric block through the Phase1 helper.
      baselineBlock = ComputeSampleMetrics(baselinePredMap, targetCache["GroundTruthMaps"][sampleIdx], classLabels,
                                           taskMode)
      # Compute the tuned per-sample metric block through the Phase1 helper.
      tunedBlock = ComputeSampleMetrics(tunedPredMap, targetCache["GroundTruthMaps"][sampleIdx], classLabels, taskMode)
      # Append the per-sample comparison row of the target split.
      comparisonRows.append(
        {"SampleName": targetCache["SampleNames"][sampleIdx], "BaselineDice": float(baselineBlock["Dice"]),
         "TunedDice" : float(tunedBlock["Dice"]), "BaselineIoU": float(baselineBlock["IoU"]),
         "TunedIoU"  : float(tunedBlock["IoU"])})
      # Collect the baseline objective value of the sample.
      baselineObjectiveValues.append(float(baselineBlock[objectiveKey]))
      # Collect the tuned objective value of the sample.
      tunedObjectiveValues.append(float(tunedBlock[objectiveKey]))
    # Stack the paired per-sample objective deltas of the target split.
    deltaValues = np.asarray(tunedObjectiveValues, dtype=np.float64) - np.asarray(baselineObjectiveValues,
                                                                                  dtype=np.float64)
    # Bootstrap the paired mean-delta distribution over the target sample indices.
    deltaBootstrap = BootstrapConfidenceInterval(deltaValues, statistic=None, nBoot=effectiveBootstrapSamples,
                                                 alpha=alphaLevel, seed=bootstrapSeed)
    # Resolve the mean paired delta estimate.
    meanDelta = float(deltaBootstrap["estimate"])
    # Resolve the lower confidence bound of the mean delta.
    deltaLow = float(deltaBootstrap["low"])
    # Resolve the upper confidence bound of the mean delta.
    deltaHigh = float(deltaBootstrap["high"])
    # Initialize the paired t-test p-value as not applicable.
    pairedTPValue = float("nan")
    # Attempt the paired t-test of the tuned versus baseline objective values.
    try:
      # Run the paired t-test through the HMB helper.
      pairedTPValue = float(PairedTTest(tunedObjectiveValues, baselineObjectiveValues)["pValue"])
    # Catch the degenerate failures of the tiny-split test.
    except Exception:
      # Leave the p-value as not applicable.
      pairedTPValue = float("nan")
    # Initialize the Wilcoxon p-value as not applicable.
    wilcoxonPValue = float("nan")
    # Attempt the Wilcoxon signed-rank test of the paired objective values.
    try:
      # Run the Wilcoxon signed-rank test through the HMB helper.
      wilcoxonPValue = float(WilcoxonSignedRankTest(tunedObjectiveValues, baselineObjectiveValues)["pValue"])
    # Catch the degenerate failures of the tiny-split test.
    except Exception:
      # Leave the p-value as not applicable.
      wilcoxonPValue = float("nan")
    # Compute the per-class pixel table of the baseline labeling.
    baselineClassRows = ComputePerClassPixelTable(targetCache, baselineScales, taskMode, classNames, classLabels)
    # Compute the per-class pixel table of the tuned labeling.
    tunedClassRows = ComputePerClassPixelTable(targetCache, tunedScales, taskMode, classNames, classLabels)
    # Count the target samples whose objective improved under the tuned scales.
    numImproved = int((deltaValues > 1e-12).sum())
    # Count the target samples whose objective degraded under the tuned scales.
    numDegraded = int((deltaValues < -1e-12).sum())
    # Count the target samples whose objective stayed unchanged.
    numUnchanged = int(len(deltaValues) - numImproved - numDegraded)
    # Resolve the output directory of the seed analysis.
    outputDir = seedDir / "ThresholdAnalysis"
    # Create the output directory of the seed analysis.
    outputDir.mkdir(parents=True, exist_ok=True)
    # Assemble the learned-scales record of the seed run.
    learnedScalesRecord = {
      "Experiment"             : experimentDir.name,
      "Seed"                   : seedDir.name,
      "TaskMode"               : taskMode,
      "StatMetric"             : statMetricKey,
      "TuningSplit"            : tuningSplit,
      "TargetSplit"            : targetSplit,
      "TunableClasses"         : list(tunableClassNames),
      "ScaleGrid"              : [float(value) for value in scaleGrid],
      "BaselineScales"         : [float(value) for value in baselineScales],
      "LearnedScales"          : [float(value) for value in tunedScales],
      "TuningObjectiveBaseline": float(tuningBaselineObjective),
      "TuningObjectiveTuned"   : float(tuningTunedObjective),
      "TargetObjectiveBaseline": float(targetBaselineObjective),
      "TargetObjectiveTuned"   : float(targetTunedObjective),
    }
    # Write the learned-scales JSON file with the numpy-safe encoder.
    with open(outputDir / "LearnedScales.json", "w") as jsonFile:
      # Dump the learned-scales record with indentation.
      json.dump(learnedScalesRecord, jsonFile, indent=4, cls=NumpyEncoder)
    # Convert the trajectory rows into a DataFrame.
    trajectoryFrame = pd.DataFrame(trajectoryRows)
    # Export the coordinate-ascent trajectory table.
    trajectoryFrame.to_csv(outputDir / "ThresholdTuningTrajectory.csv", index=False)
    # Convert the per-sample comparison rows into a DataFrame.
    comparisonFrame = pd.DataFrame(comparisonRows)
    # Export the per-sample tuned-versus-baseline table.
    comparisonFrame.to_csv(outputDir / "TuningVsBaseline.csv", index=False)
    # Plot the per-class improvement panels with the bootstrap delta interval.
    PlotTuningImprovement(baselineClassRows, tunedClassRows, objectiveKey, meanDelta, deltaLow, deltaHigh,
                          outputDir / "TuningImprovement.png", figureDpi)
    # Assemble the per-class lookup dictionaries of the summary.
    baselineClassLookup = {row["ClassName"]: {"Dice": row["Dice"], "IoU": row["IoU"]} for row in baselineClassRows}
    # Assemble the tuned per-class lookup dictionary of the summary.
    tunedClassLookup = {row["ClassName"]: {"Dice": row["Dice"], "IoU": row["IoU"]} for row in tunedClassRows}
    # Assemble the summary dictionary with CamelCase keys.
    summaryDictionary = {
      "Experiment"             : experimentDir.name,
      "Seed"                   : seedDir.name,
      "ModelName"              : modelName,
      "TaskMode"               : taskMode,
      "ClassNames"             : list(classNames),
      "ClassLabels"            : list(classLabels),
      "StatMetric"             : statMetricKey,
      "ObjectiveKey"           : objectiveKey,
      "TargetSplit"            : targetSplit,
      "TuningSplit"            : tuningSplit,
      "ScaleGrid"              : [float(value) for value in scaleGrid],
      "CoordinateAscentPasses" : int(numPasses),
      "BootstrapSamples"       : int(bootstrapSamples),
      "BootstrapSeed"          : int(bootstrapSeed),
      "Alpha"                  : float(alphaLevel),
      "TunableClasses"         : list(tunableClassNames),
      "LearnedScales"          : [float(value) for value in tunedScales],
      "TuningObjectiveBaseline": float(tuningBaselineObjective),
      "TuningObjectiveTuned"   : float(tuningTunedObjective),
      "TargetObjectiveBaseline": float(targetBaselineObjective),
      "TargetObjectiveTuned"   : float(targetTunedObjective),
      "MeanTargetDelta"        : float(meanDelta),
      "DeltaCILow"             : float(deltaLow),
      "DeltaCIHigh"            : float(deltaHigh),
      "DeltaSignificant"       : bool(deltaLow > 0.0),
      "PairedTTestPValue"      : float(pairedTPValue),
      "WilcoxonPValue"         : float(wilcoxonPValue),
      "NumTargetSamples"       : int(len(targetCache["SampleNames"])),
      "NumTuningSamples"       : int(len(tuningCache["SampleNames"])),
      "NumImprovedSamples"     : int(numImproved),
      "NumDegradedSamples"     : int(numDegraded),
      "NumUnchangedSamples"    : int(numUnchanged),
      "PerClassBaseline"       : baselineClassLookup,
      "PerClassTuned"          : tunedClassLookup,
    }
    # Write the summary JSON file with the numpy-safe encoder.
    with open(outputDir / "ThresholdSummary.json", "w") as jsonFile:
      # Dump the summary dictionary with indentation.
      json.dump(summaryDictionary, jsonFile, indent=4, cls=NumpyEncoder)
    # Initialize the interpretation paragraph list.
    interpretationLines = []
    # Append the overview paragraph.
    interpretationLines.append(
      f"Phase 10 tuned post-hoc per-class probability scales for the reference experiment {experimentDir.name}, seed run {seedDir.name} (task mode {taskMode}, {len(targetCache['SampleNames'])} {targetSplit} samples, {len(tuningCache['SampleNames'])} {tuningSplit} samples). The deterministic coordinate ascent searched the candidate grid {scaleGrid} for up to {numPasses} passes on the {tuningSplit} split, maximizing the per-sample {objectiveKey} computed by the Phase1 engine and averaged over the split.")
    # Append the tuning outcome paragraph.
    interpretationLines.append(
      f"On the {tuningSplit} split the objective moved from {tuningBaselineObjective:.6f} under the unit argmax scales to {tuningTunedObjective:.6f} after the tuning. The learned scales are " + ", ".join(
        f"{className}={float(scaleValue):.2f}" for className, scaleValue in zip(tunableClassNames,
                                                                                tunedScales)) + " (1.00 reproduces the plain argmax baseline; values below 1.00 suppress a class and values above 1.00 boost it)." + (
        " The binary task applies the single foreground scale to the sigmoid probability before the fixed 0.5 threshold." if (
          taskMode == "binary") else " The multi-class task multiplies every class probability channel by its scale and takes the per-pixel argmax."))
    # Append the target comparison paragraph.
    interpretationLines.append(
      f"Applied to the {targetSplit} split, the tuned scales changed the mean {objectiveKey} from {targetBaselineObjective:.6f} to {targetTunedObjective:.6f}. The paired per-sample mean delta is {meanDelta:+.6f} with the {100 * (1.0 - alphaLevel):.1f} percent bootstrap interval [{deltaLow:+.6f}, {deltaHigh:+.6f}] over {bootstrapSamples} resamples" + (
        ", so the improvement is significant at the configured level." if (
          deltaLow > 0.0) else ", so the change is not significant at the configured level.") + f" {numImproved} sample(s) improved, {numDegraded} degraded, and {numUnchanged} stayed unchanged; the paired t-test p-value is {pairedTPValue:.4f} and the Wilcoxon p-value is {wilcoxonPValue:.4f}.")
    # Append the per-class paragraph.
    interpretationLines.append("Per-class pixel profiles on the target split: " + "; ".join(
      f"{baselineRow['ClassName']} Dice {baselineRow['Dice']:.4f} to {tunedRow['Dice']:.4f}, IoU {baselineRow['IoU']:.4f} to {tunedRow['IoU']:.4f}"
      for baselineRow, tunedRow in zip(baselineClassRows, tunedClassRows)) + ".")
    # Append the caveat paragraph.
    interpretationLines.append(
      f"Caveats: the scales are tuned post hoc on {len(tuningCache['SampleNames'])} {tuningSplit} sample(s) and evaluated on {len(targetCache['SampleNames'])} {targetSplit} sample(s), so tiny splits make the improvement fragile; the tuning and target results share the same rebuilt checkpoint, and a deployment of the learned scales requires recalibration whenever the model, the loss, or the data distribution changes.")
    # Write the interpretation text file.
    with open(outputDir / "Interpretation.txt", "w") as textFile:
      # Write the joined interpretation paragraphs.
      textFile.write("\n\n".join(interpretationLines))
    # Report the completed seed analysis.
    fprint(f"{seedDir.name}: the threshold analysis artifacts were saved to {outputDir}.")
    # Shut down the data pipeline workers of the seed run.
    pipeline.Shutdown()
  # Report the completion of the phase.
  fprint("Threshold optimization analysis complete.")

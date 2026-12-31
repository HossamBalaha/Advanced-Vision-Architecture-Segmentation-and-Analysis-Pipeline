# ===============================================================================
# PHASE 4 - PIXEL CALIBRATION ANALYSIS.
# ===============================================================================
# This module resolves the reference experiment of the segmentation grid, rebuilds its best checkpoint per seed, and measures the pixel-level calibration of every foreground class on the target split.

# Import the argparse module for command-line interface.
import argparse
# Import the csv module for writing the calibration table.
import csv
# Import the json module for data serialization.
import json
# Import the traceback module for detailed error reports.
import traceback
# Import the numpy module under the alias used by the HMB helpers.
import numpy as np
# Import the torch module for tensor computations.
import torch
# Import the console printing helper.
from HMB.LoggingHelper import fprint
# Import the HMB calibration metric helpers.
from HMB.PerformanceMetrics import ComputeBrierScore, ComputeECE
# Import the matplotlib publication style helper.
from HMB.PlotsHelper import UpdateMatplotlibSettings
# Import the model checkpoint loading helper.
from HMB.PyTorchHelper import LoadModel
# Import the configuration and JSON serialization helpers.
from HMB.SerializationHelper import NumpyEncoder, ReadProjectConfig
# Import the pyplot module from matplotlib.
from matplotlib import pyplot as plt
# Import the Path module for filesystem paths.
from pathlib import Path
# Import the tqdm module for progress bars.
from tqdm import tqdm

# Import the frozen engine helpers of the training pipeline.
from Phase1_PyTorchUNetSegmentationPipeline import BuildSegmentationModel, ComputePredictionFromLogits, \
  PyTorchSegmentationDataPipeline


# Resolve the reference experiment from the aggregated raw results table.
def ResolveReferenceExperiment(baseOutputDir, splitName, statMetricName):
  '''
  Resolve the best experiment of the requested split from the aggregated table.
  '''

  # Map the configured statistic names to the raw results columns.
  metricColumnMap = {"Dice": "MeanDice", "IoU": "MeanIoU", "F1": "Weighted F1", "PixelAccuracy": "Micro Accuracy"}
  # Resolve the metric column falling back to the mean Dice column.
  metricColumn = metricColumnMap.get(str(statMetricName), "MeanDice")
  # Resolve the raw results table path of the experiments root.
  rawResultsPath = Path(baseOutputDir) / "RawResults.csv"
  # Raise an explicit error when the aggregated table is missing.
  if (not rawResultsPath.exists()):
    # Fail loudly because the reference experiment cannot be resolved.
    raise FileNotFoundError(
      f"\"RawResults.csv\" not found at \"{rawResultsPath}\". Cannot resolve the reference experiment.")
  # Initialize the best record collector.
  bestRecord = None
  # Initialize the best metric value tracker.
  bestValue = None
  # Open the raw results table for reading.
  with open(rawResultsPath, "r", newline="") as csvFile:
    # Create the dictionary reader of the raw results table.
    csvReader = csv.DictReader(csvFile)
    # Iterate over every record of the aggregated table.
    for record in csvReader:
      # Skip the records of the other splits.
      if (record.get("SplitName") != splitName):
        # Continue to the next record.
        continue
      # Skip the records that miss the metric column.
      if (record.get(metricColumn) in (None, "")):
        # Continue to the next record.
        continue
      # Parse the metric value of the current record.
      metricValue = float(record[metricColumn])
      # Keep the first record when no best record exists yet.
      if ((bestValue is None) or (metricValue > bestValue)):
        # Store the current record as the best record.
        bestRecord = dict(record)
        # Store the current metric value as the best value.
        bestValue = metricValue
  # Raise an explicit error when no record matched the requested split.
  if (bestRecord is None):
    # Fail loudly listing the requested split and metric column.
    raise ValueError(
      f"No records found for split \"{splitName}\" with metric column \"{metricColumn}\" in \"RawResults.csv\".")
  # Resolve the experiment name of the best record.
  experimentName = bestRecord["ExperimentName"]
  # Resolve the experiment directory of the best record.
  experimentDir = Path(baseOutputDir) / experimentName
  # Raise an explicit error when the experiment folder is missing.
  if (not experimentDir.is_dir()):
    # Fail loudly because the analysis cannot proceed without the artifacts.
    raise FileNotFoundError(f"The reference experiment folder \"{experimentDir}\" does not exist.")
  # Report the resolved reference experiment.
  fprint(f"Reference experiment: {experimentName} | Split: {splitName} | {metricColumn}: {bestValue:.6f}")
  # Return the experiment name and directory.
  return experimentName, experimentDir


# Discover the sorted seed folders of one experiment directory.
def DiscoverSeedFolders(experimentDir):
  '''
  Collect every seed folder of the reference experiment in sorted order.
  '''

  # Initialize the seed folder collector.
  seedFolders = []
  # Iterate over every entry of the experiment directory in sorted order.
  for candidate in sorted(Path(experimentDir).iterdir()):
    # Keep only the directories that follow the seed folder convention.
    if (candidate.is_dir() and (candidate.name.startswith("Seed-"))):
      # Append the seed folder to the collector.
      seedFolders.append(candidate)
  # Return the sorted seed folder list.
  return seedFolders


# Stream the split once and collect the per-class pixel calibration pairs.
def CollectPixelCalibrationData(model, dataLoader, classLabels, taskMode, device):
  '''
  Collect the predicted class probability and the binary ground truth per pixel.
  '''

  # Initialize the probability chunk collectors keyed by the class label.
  probabilityChunks = {int(label): [] for label in classLabels}
  # Initialize the ground-truth chunk collectors keyed by the class label.
  truthChunks = {int(label): [] for label in classLabels}
  # Move the model to the target device.
  model = model.to(device)
  # Switch the model to evaluation mode.
  model.eval()
  # Disable the gradient computation of the streaming pass.
  with torch.no_grad():
    # Iterate over the split batches with a progress bar.
    for inputs, masks in tqdm(dataLoader, desc="Streaming calibration pixels", leave=False):
      # Move the input batch to the target device.
      inputs = inputs.to(device)
      # Run the forward pass of the segmentation model.
      logits = model(inputs)
      # Convert the logits into the canonical probability layout.
      probabilities, _ = ComputePredictionFromLogits(logits, taskMode)
      # Move the ground-truth masks to the numpy device.
      maskNumpy = masks.numpy()
      # Iterate over every foreground class of the task.
      for label in classLabels:
        # Resolve the probability channel of the current class.
        channelIdx = 1 if (taskMode == "binary") else int(label)
        # Guard against a class label outside the model channel range.
        if (channelIdx >= probabilities.shape[1]):
          # Raise an explicit error for the unsupported label layout.
          raise ValueError(
            f"Class label {label} has no probability channel in a model output of {probabilities.shape[1]} channels.")
        # Append the flattened class probabilities of the batch.
        probabilityChunks[int(label)].append(probabilities[:, channelIdx, :, :].reshape(-1).astype(np.float32))
        # Append the flattened binary ground truth of the class.
        truthChunks[int(label)].append((maskNumpy == int(label)).astype(np.uint8).reshape(-1))
  # Assemble the concatenated per-class calibration arrays.
  classData = {}
  # Iterate over every foreground class of the task.
  for label in classLabels:
    # Concatenate the probability chunks of the class.
    classProbabilities = np.concatenate(probabilityChunks[int(label)]) if (
      len(probabilityChunks[int(label)]) > 0) else np.zeros(0, dtype=np.float32)
    # Concatenate the ground-truth chunks of the class.
    classTruths = np.concatenate(truthChunks[int(label)]) if (len(truthChunks[int(label)]) > 0) else np.zeros(0,
                                                                                                              dtype=np.uint8)
    # Store the concatenated calibration pair of the class.
    classData[int(label)] = {"Probabilities": classProbabilities, "Truths": classTruths}
  # Return the per-class calibration data.
  return classData


# Compute the equal-width bin statistics of one class calibration pair.
def ComputeBinStatistics(probabilities, truths, bins):
  '''
  Compute the per-bin count, mean probability, and observed frequency.
  '''

  # Resolve the equal-width bin edges over the unit probability interval.
  binEdges = np.linspace(0.0, 1.0, bins + 1)
  # Initialize the per-bin statistics list.
  binStats = []
  # Iterate over every bin of the equal-width partition.
  for binIdx in range(bins):
    # Resolve the lower edge of the current bin.
    lowerEdge = float(binEdges[binIdx])
    # Resolve the upper edge of the current bin.
    upperEdge = float(binEdges[binIdx + 1])
    # Select the pixels of the current bin with the HMB edge convention.
    if (binIdx == 0):
      # The first bin is closed so a zero probability lands inside it.
      membership = (probabilities >= lowerEdge) & (probabilities <= upperEdge)
    else:
      # Every later bin is open at the lower edge to keep the partition disjoint.
      membership = (probabilities > lowerEdge) & (probabilities <= upperEdge)
    # Count the pixels of the current bin.
    binCount = int(np.count_nonzero(membership))
    # Resolve the statistics of an empty bin.
    if (binCount == 0):
      # Append the empty-bin record with null moments.
      binStats.append(
        {"Index"          : binIdx, "LowerEdge": lowerEdge, "UpperEdge": upperEdge, "Count": 0,
         "MeanProbability": None, "ObservedFrequency": None})
      # Continue to the next bin.
      continue
    # Compute the mean predicted probability of the bin.
    meanProbability = float(probabilities[membership].mean())
    # Compute the observed foreground frequency of the bin.
    observedFrequency = float(truths[membership].astype(np.float64).mean())
    # Append the bin statistics record.
    binStats.append({"Index"          : binIdx, "LowerEdge": lowerEdge, "UpperEdge": upperEdge, "Count": binCount,
                     "MeanProbability": meanProbability, "ObservedFrequency": observedFrequency})
  # Return the per-bin statistics list.
  return binStats


# Compute the adaptive expected calibration error with equal-mass probability bins.
def ComputeAdaptiveECE(probabilities, truths, bins):
  '''
  Compute the expected calibration error over equal-mass probability chunks.
  '''

  # Resolve the pixel count of the calibration pair.
  pixelCount = int(probabilities.shape[0])
  # Return zero for an empty calibration pair.
  if (pixelCount == 0):
    # Report the degenerate adaptive error of the empty pair.
    return 0.0
  # Sort the calibration pairs by the predicted probability for the equal-mass partition.
  sortIndices = np.argsort(probabilities, kind="stable")
  # Reorder the probabilities into the sorted sequence.
  sortedProbabilities = probabilities[sortIndices]
  # Reorder the truths into the same sorted sequence.
  sortedTruths = truths[sortIndices].astype(np.float64)
  # Resolve the equal-mass chunk boundaries over the sorted pixel sequence.
  chunkBoundaries = np.linspace(0, pixelCount, bins + 1).astype(np.int64)
  # Initialize the adaptive error accumulator.
  adaptiveEce = 0.0
  # Iterate over every equal-mass chunk of the partition.
  for chunkIdx in range(bins):
    # Resolve the start index of the current chunk.
    startIndex = int(chunkBoundaries[chunkIdx])
    # Resolve the end index of the current chunk.
    endIndex = int(chunkBoundaries[chunkIdx + 1])
    # Skip the empty chunks of a partition finer than the pixel count.
    if (endIndex <= startIndex):
      # Continue to the next chunk.
      continue
    # Resolve the pixel count of the current chunk.
    chunkCount = endIndex - startIndex
    # Compute the mean predicted probability of the chunk.
    chunkMeanProbability = float(sortedProbabilities[startIndex:endIndex].mean())
    # Compute the observed foreground frequency of the chunk.
    chunkObservedFrequency = float(sortedTruths[startIndex:endIndex].mean())
    # Accumulate the weighted calibration gap of the chunk.
    adaptiveEce += (chunkCount / pixelCount) * abs(chunkObservedFrequency - chunkMeanProbability)
  # Return the adaptive expected calibration error.
  return float(adaptiveEce)


# Compute the per-bin Dice scores of the bin-membership masks against the ground truth.
def ComputeBinDiceList(probabilities, truths, bins):
  '''
  Compute the Dice of every probability bin against the binary ground truth.

  The bin-membership mask thresholds the predicted probabilities at the bin
  edges (the first bin is closed at zero, every later bin is open at its lower
  edge), and the Dice compares that mask against the binary ground truth of
  the class; a bin that is empty together with an empty ground truth scores
  a perfect one by convention.
  '''

  # Resolve the equal-width bin edges over the unit probability interval.
  binEdges = np.linspace(0.0, 1.0, bins + 1)
  # Cast the ground truth to the boolean convention of the overlap counts.
  truthMask = truths.astype(bool)
  # Precompute the negated ground-truth mask for the false-positive counts.
  notTruthMask = ~truthMask
  # Initialize the per-bin Dice list.
  binDice = []
  # Iterate over every bin of the equal-width partition.
  for binIdx in range(bins):
    # Resolve the lower edge of the current bin.
    lowerEdge = float(binEdges[binIdx])
    # Resolve the upper edge of the current bin.
    upperEdge = float(binEdges[binIdx + 1])
    # Select the pixels of the current bin with the HMB edge convention.
    if (binIdx == 0):
      # The first bin is closed so a zero probability lands inside it.
      membership = (probabilities >= lowerEdge) & (probabilities <= upperEdge)
    else:
      # Every later bin is open at the lower edge to keep the partition disjoint.
      membership = (probabilities > lowerEdge) & (probabilities <= upperEdge)
    # Count the true positives of the bin-membership mask.
    truePositives = int(np.count_nonzero(membership & truthMask))
    # Count the false positives of the bin-membership mask.
    falsePositives = int(np.count_nonzero(membership & notTruthMask))
    # Count the false negatives of the bin-membership mask.
    falseNegatives = int(np.count_nonzero(~membership & truthMask))
    # Resolve the Dice denominator of the bin overlap.
    denominator = (2 * truePositives) + falsePositives + falseNegatives
    # Resolve the Dice score with the empty-pair convention.
    diceValue = ((2.0 * truePositives) / denominator) if (denominator > 0) else 1.0
    # Append the Dice score of the current bin.
    binDice.append(float(diceValue))
  # Return the per-bin Dice list.
  return binDice


# Plot the per-class reliability diagrams of the pixel calibration.
def PlotReliabilityDiagrams(classAnalysis, outputDir, dpi):
  '''
  Draw one reliability diagram per foreground class with the identity diagonal.
  '''

  # Resolve the class names in the recorded order.
  classNames = list(classAnalysis.keys())
  # Resolve the column count of the panel grid.
  columnCount = min(3, max(1, len(classNames)))
  # Resolve the row count of the panel grid.
  rowCount = int(np.ceil(len(classNames) / columnCount))
  # Create the reliability diagram figure.
  figure, axes = plt.subplots(rowCount, columnCount, figsize=(5 * columnCount, 5 * rowCount), squeeze=False)
  # Iterate over every class panel.
  for panelIdx, className in enumerate(classNames):
    # Resolve the axis of the current panel.
    axis = axes[panelIdx // columnCount][panelIdx % columnCount]
    # Resolve the class record of the current panel.
    classRecord = classAnalysis[className]
    # Draw the identity diagonal of the perfectly calibrated model.
    axis.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="grey", linewidth=1.2, label="Perfect calibration")
    # Initialize the non-empty bin coordinate collectors.
    binMeans, binFrequencies = [], []
    # Iterate over every bin record of the class.
    for binRecord in classRecord["Bins"]:
      # Skip the empty bins of the partition.
      if ((binRecord["Count"] == 0) or (binRecord["MeanProbability"] is None)):
        # Continue to the next bin.
        continue
      # Collect the mean predicted probability of the bin.
      binMeans.append(binRecord["MeanProbability"])
      # Collect the observed foreground frequency of the bin.
      binFrequencies.append(binRecord["ObservedFrequency"])
    # Draw the reliability polyline of the current class.
    axis.plot(binMeans, binFrequencies, marker="o", markersize=5, linewidth=2.0, color=plt.cm.tab10(panelIdx % 10),
              label="Observed frequency")
    # Set the x-axis limits of the reliability diagram.
    axis.set_xlim([0.0, 1.0])
    # Set the y-axis limits of the reliability diagram.
    axis.set_ylim([0.0, 1.0])
    # Keep the panel square so the diagonal stays the identity line.
    axis.set_aspect("equal")
    # Set the x-axis label of the reliability diagram.
    axis.set_xlabel("Mean predicted probability", fontsize=12, fontweight="bold")
    # Set the y-axis label of the reliability diagram.
    axis.set_ylabel("Observed foreground frequency", fontsize=12, fontweight="bold")
    # Set the panel title with the class calibration errors.
    axis.set_title(
      f"{className} | ECE={classRecord['ECE']:.4f} | AdaptiveECE={classRecord['AdaptiveECE']:.4f} | Brier={classRecord['Brier']:.4f}",
      fontsize=11, fontweight="bold")
    # Add the panel legend.
    axis.legend(loc="upper left", fontsize=9)
  # Hide the unused panels of the grid.
  for panelIdx in range(len(classNames), rowCount * columnCount):
    # Remove the axis of the unused panel.
    axes[panelIdx // columnCount][panelIdx % columnCount].axis("off")
  # Adjust the figure layout.
  figure.tight_layout()
  # Resolve the figure file path.
  figurePath = str(Path(outputDir) / "ReliabilityDiagrams.png")
  # Save the reliability diagram figure.
  figure.savefig(figurePath, dpi=dpi, bbox_inches="tight")
  # Close the reliability diagram figure.
  plt.close(figure)
  # Report the saved figure path.
  fprint(f"Reliability diagrams saved to {figurePath}")


# Plot the per-class confidence histograms with the per-bin Dice overlay.
def PlotConfidenceHistograms(classAnalysis, bins, outputDir, dpi):
  '''
  Draw the pixel-mass histogram per probability bin with the per-bin Dice line.
  '''

  # Resolve the class names in the recorded order.
  classNames = list(classAnalysis.keys())
  # Resolve the column count of the panel grid.
  columnCount = min(3, max(1, len(classNames)))
  # Resolve the row count of the panel grid.
  rowCount = int(np.ceil(len(classNames) / columnCount))
  # Create the confidence histogram figure.
  figure, axes = plt.subplots(rowCount, columnCount, figsize=(6 * columnCount, 5 * rowCount), squeeze=False)
  # Resolve the bin centers of the equal-width partition.
  binCenters = (np.arange(bins) + 0.5) / bins
  # Iterate over every class panel.
  for panelIdx, className in enumerate(classNames):
    # Resolve the axis of the current panel.
    axis = axes[panelIdx // columnCount][panelIdx % columnCount]
    # Resolve the class record of the current panel.
    classRecord = classAnalysis[className]
    # Collect the pixel counts of every probability bin.
    binCounts = [binRecord["Count"] for binRecord in classRecord["Bins"]]
    # Draw the confidence histogram bars of the class.
    axis.bar(binCenters, binCounts, width=(1.0 / bins), color="#4C72B0", edgecolor="white", label="Pixels per bin")
    # Use a logarithmic y-axis so thin confidence strata stay visible.
    axis.set_yscale("log")
    # Set the x-axis limits of the histogram.
    axis.set_xlim([0.0, 1.0])
    # Set the x-axis label of the histogram.
    axis.set_xlabel("Predicted probability bin", fontsize=12, fontweight="bold")
    # Set the y-axis label of the histogram.
    axis.set_ylabel("Pixel count (log scale)", fontsize=12, fontweight="bold")
    # Create the twin axis of the per-bin Dice overlay.
    twinAxis = axis.twinx()
    # Draw the per-bin Dice overlay line of the class.
    twinAxis.plot(binCenters, classRecord["PerBinDice"], marker="s", markersize=4, linewidth=2.0, color="#C44E52",
                  label="Per-bin Dice")
    # Set the twin axis limits of the Dice overlay.
    twinAxis.set_ylim([0.0, 1.05])
    # Set the twin axis label of the Dice overlay.
    twinAxis.set_ylabel("Dice of the bin mask", fontsize=12, fontweight="bold")
    # Set the panel title with the class mass summary.
    axis.set_title(
      f"{className} | MeanProbability={classRecord['MeanProbability']:.4f} | Pixels={classRecord['PixelCount']}",
      fontsize=11, fontweight="bold")
    # Collect the legend handles of the histogram axis.
    primaryHandles, primaryLabels = axis.get_legend_handles_labels()
    # Collect the legend handles of the twin axis.
    twinHandles, twinLabels = twinAxis.get_legend_handles_labels()
    # Add the combined legend of both axes.
    axis.legend(primaryHandles + twinHandles, primaryLabels + twinLabels, loc="upper center", fontsize=9)
  # Hide the unused panels of the grid.
  for panelIdx in range(len(classNames), rowCount * columnCount):
    # Remove the axis of the unused panel.
    axes[panelIdx // columnCount][panelIdx % columnCount].axis("off")
  # Adjust the figure layout.
  figure.tight_layout()
  # Resolve the figure file path.
  figurePath = str(Path(outputDir) / "ConfidenceHistograms.png")
  # Save the confidence histogram figure.
  figure.savefig(figurePath, dpi=dpi, bbox_inches="tight")
  # Close the confidence histogram figure.
  plt.close(figure)
  # Report the saved figure path.
  fprint(f"Confidence histograms saved to {figurePath}")


# Write the plain-text interpretation of the calibration analysis.
def WriteCalibrationInterpretation(outputDir, summary):
  '''
  Write the human-readable findings next to the calibration artifacts.
  '''

  # Initialize the interpretation line collector.
  lines = []
  # Append the title banner of the interpretation.
  lines.append("PIXEL CALIBRATION ANALYSIS - INTERPRETATION")
  # Append the separator line of the banner.
  lines.append("=" * 43)
  # Append the empty spacing line.
  lines.append("")
  # Append the provenance line of the analysis.
  lines.append(
    f"Reference experiment: {summary['ExperimentName']} | Seed folder: {summary['Seed']} | Split: {summary['Split']} | Samples: {summary['NumSamples']}.")
  # Append the methodology note of the streaming pass.
  lines.append(
    "The split was streamed once with the rebuilt best checkpoint, and the predicted foreground probability of every foreground class was collected for every pixel together with the binary ground truth of the class.")
  # Append the methodology note of the equal-width error.
  lines.append(
    f"The equal-width expected calibration error uses {summary['Bins']} bins through the HMB ComputeECE helper on the binary-event correctness path, and the adaptive expected calibration error uses a local equal-mass binning of the sorted probabilities with the same bin count.")
  # Append the methodology note of the Brier score.
  lines.append(
    "The Brier score per class and overall is computed through the HMB ComputeBrierScore helper as the mean squared difference between the predicted probability and the binary ground truth.")
  # Append the methodology note of the per-bin Dice overlay.
  lines.append(
    "The per-bin Dice of the confidence histograms thresholds the probabilities at the bin edges and compares the resulting bin-membership mask against the binary ground truth of the class.")
  # Append the empty spacing line.
  lines.append("")
  # Append the overall section banner.
  lines.append("OVERALL CALIBRATION")
  # Append the overall statistics line.
  lines.append(
    f"Overall: ECE={summary['Overall']['ECE']:.4f} | AdaptiveECE={summary['Overall']['AdaptiveECE']:.4f} | Brier={summary['Overall']['Brier']:.4f} | MeanProbability={summary['Overall']['MeanProbability']:.4f} over {summary['Overall']['PixelCount']} pixels.")
  # Interpret the overall calibration quality from the equal-width error.
  if (summary['Overall']['ECE'] < 0.02):
    # Append the well-calibrated conclusion.
    lines.append(
      "The overall expected calibration error is below 0.02, so the foreground probabilities are close to their observed frequencies on the equal-width partition.")
  elif (summary['Overall']['ECE'] < 0.10):
    # Append the moderately miscalibrated conclusion.
    lines.append(
      "The overall expected calibration error is moderate, so the foreground probabilities deviate noticeably from their observed frequencies in parts of the probability range.")
  else:
    # Append the strongly miscalibrated conclusion.
    lines.append(
      "The overall expected calibration error is large, so the foreground probabilities should not be read as true class frequencies without a post-hoc recalibration.")
  # Append the empty spacing line.
  lines.append("")
  # Append the per-class section banner.
  lines.append("PER-CLASS CALIBRATION")
  # Iterate over every foreground class of the analysis.
  for className, classRecord in summary["Classes"].items():
    # Append the class statistics line.
    lines.append(
      f"- {className}: ECE={classRecord['ECE']:.4f} | AdaptiveECE={classRecord['AdaptiveECE']:.4f} | Brier={classRecord['Brier']:.4f} | MeanProbability={classRecord['MeanProbability']:.4f} | ObservedFrequency={classRecord['ObservedFrequency']:.4f} | Pixels={classRecord['PixelCount']}.")
    # Resolve the direction of the average bias of the class.
    if (classRecord['MeanProbability'] > classRecord['ObservedFrequency'] + 0.01):
      # Append the over-confident conclusion.
      lines.append(
        f"  The class is over-confident on average: the mean predicted probability exceeds the observed foreground frequency by {classRecord['MeanProbability'] - classRecord['ObservedFrequency']:.4f}.")
    elif (classRecord['MeanProbability'] < classRecord['ObservedFrequency'] - 0.01):
      # Append the under-confident conclusion.
      lines.append(
        f"  The class is under-confident on average: the observed foreground frequency exceeds the mean predicted probability by {classRecord['ObservedFrequency'] - classRecord['MeanProbability']:.4f}.")
    else:
      # Append the unbiased conclusion.
      lines.append(
        "  The class is close to unbiased on average: the mean predicted probability matches the observed foreground frequency.")
    # Locate the best per-bin Dice of the class histogram.
    bestDice = max(classRecord["PerBinDice"]) if (len(classRecord["PerBinDice"]) > 0) else 0.0
    # Append the per-bin Dice observation.
    lines.append(
      f"  The best per-bin Dice of the confidence histogram is {bestDice:.4f}; high-Dice bins mark the probability strata whose pixels overlap the true foreground most strongly.")
  # Append the empty spacing line.
  lines.append("")
  # Append the closing recommendation banner.
  lines.append("RECOMMENDATIONS")
  # Append the recommendation on the reliability of the probabilities.
  lines.append(
    "Treat the exported foreground probabilities as calibrated only in the probability range where the reliability polyline follows the identity diagonal; strata far from the diagonal deserve a post-hoc recalibration or a tuned per-class threshold.")
  # Resolve the interpretation file path.
  interpretationPath = Path(outputDir) / "Interpretation.txt"
  # Write the interpretation text next to the figures.
  with open(interpretationPath, "w", encoding="utf-8") as textFile:
    # Write every interpretation line with a trailing newline.
    textFile.write("\n".join(lines) + "\n")
  # Report the saved interpretation path.
  fprint(f"Interpretation saved to {interpretationPath}")


# Run the complete pixel calibration analysis of one seed folder.
def RunCalibrationAnalysisForSeed(seedDir, config, splitName, device, dataDir, batchSize, numWorkers, splitRatio,
                                  splitSeed, bins, dpi):
  '''
  Rebuild one seed run, stream the target split, and export every artifact.
  '''

  # Report the start of the per-seed calibration analysis.
  fprint(f"Starting the pixel calibration analysis of {seedDir} on the {splitName} split.")
  # Resolve the effective run configuration path of the seed folder.
  runConfigPath = seedDir / "ConfigUsed.yaml"
  # Raise a clear error when the configuration echo is missing.
  if (not runConfigPath.exists()):
    # Fail loudly so the caller can skip the broken seed folder.
    raise FileNotFoundError(f"Missing \"ConfigUsed.yaml\" under \"{seedDir}\".")
  # Load the effective run configuration of the recorded run.
  runConfig = ReadProjectConfig(str(runConfigPath))
  # Resolve the split metrics JSON path of the seed folder.
  metricsJsonPath = seedDir / splitName / f"{splitName}EvaluationMetrics.json"
  # Raise a clear error when the split metrics are missing.
  if (not metricsJsonPath.exists()):
    # Fail loudly so the caller can skip the broken seed folder.
    raise FileNotFoundError(f"Missing \"{splitName}EvaluationMetrics.json\" under \"{seedDir / splitName}\".")
  # Load the split metrics of the recorded evaluation.
  with open(metricsJsonPath, "r") as metricsFile:
    # Parse the evaluation metrics JSON of the split.
    taskInfo = json.load(metricsFile)
  # Extract the segmentation task mode of the recorded run.
  taskMode = str(taskInfo.get("TaskMode", "binary"))
  # Extract the class names of the recorded run.
  classNames = list(taskInfo.get("ClassNames", ["Background", "Class1"]))
  # Extract the positive class labels of the recorded run.
  classLabels = [int(v) for v in taskInfo.get("ClassLabels", [1])]
  # Extract the model channel count of the recorded run.
  numClasses = int(taskInfo.get("NumClasses", 2))
  # Resolve the model name from the configuration echo or the experiment folder name.
  modelName = str(runConfig.get("ModelName", seedDir.parent.name.split("-")[1]))
  # Resolve the base channel count of the architecture.
  baseChannels = int(runConfig.get("BaseChannels", 64))
  # Resolve the encoder depth of the architecture.
  depth = int(runConfig.get("Depth", 4))
  # Resolve the upsampling mode of the architecture.
  upMode = str(runConfig.get("UpMode", "transpose"))
  # Resolve the normalization layer of the architecture.
  norm = str(runConfig.get("Norm", "batch"))
  # Resolve the dropout rate of the architecture.
  dropout = float(runConfig.get("Dropout", 0.0))
  # Resolve the input channel count of the architecture.
  inputChannels = int(runConfig.get("InputChannels", 3))
  # Resolve the image size of the recorded run falling back to the analysis configuration.
  imageSize = int(runConfig.get("ImageSize", config.get("ImageSize", 256)))
  # Resolve the pipeline class-count parameter that reproduces the recorded class layout.
  # The recorded NumClasses counts the model output channels (the multi-class head includes the
  # background channel) while the pipeline parameter counts the positive classes only, so the
  # binary task passes one positive class and the multi-class task strips the background channel.
  pipelineClassCount = 1 if (taskMode == "binary") else max(int(numClasses) - 1, 1)
  # Build the evaluation data pipeline without any augmentation.
  pipeline = PyTorchSegmentationDataPipeline(
    dataDir=dataDir,
    batchSize=batchSize,
    imageSize=imageSize,
    inputChannels=inputChannels,
    numClasses=pipelineClassCount,
    useAugmentation=False,
    numWorkers=numWorkers,
    splitRatio=splitRatio,
    splitSeed=splitSeed,
  )
  # Resolve the loader of the requested split.
  splitLoader = getattr(pipeline, splitName.lower(), None)
  # Raise a clear error when the requested split carries no loader.
  if (splitLoader is None):
    # Shut down the pipeline workers before failing.
    pipeline.Shutdown()
    # Fail loudly because the analysis needs the split samples.
    raise ValueError(f"Split \"{splitName}\" carries no data loader in the data pipeline.")
  # Warn about the shuffled order of the training loader.
  if (splitName == "Train"):
    # Report the shuffling caveat of the training split.
    fprint(
      "Warning: the training loader shuffles its batches, so the streamed order differs from the exported prediction table.")
  # Rebuild the segmentation architecture from the recorded configuration.
  model = BuildSegmentationModel(modelName, inputChannels=inputChannels, numClasses=numClasses,
                                 baseChannels=baseChannels, depth=depth, upMode=upMode, norm=norm, dropout=dropout)
  # Resolve the best checkpoint path of the seed folder.
  checkpointPath = seedDir / "BestModelCheckpoint.pth"
  # Raise a clear error when the best checkpoint is missing.
  if (not checkpointPath.exists()):
    # Shut down the pipeline workers before failing.
    pipeline.Shutdown()
    # Fail loudly because the analysis needs the trained weights.
    raise FileNotFoundError(f"Missing \"BestModelCheckpoint.pth\" under \"{seedDir}\".")
  # Load the best checkpoint weights into the rebuilt architecture.
  model = LoadModel(model, filename=str(checkpointPath), device=device)
  # Raise a clear error when the checkpoint loading failed.
  if (model is None):
    # Shut down the pipeline workers before failing.
    pipeline.Shutdown()
    # Fail loudly because the inference cannot proceed.
    raise RuntimeError(f"Failed to load the checkpoint \"{checkpointPath}\" into the rebuilt model.")
  # Collect the per-class pixel calibration pairs of the split.
  classData = CollectPixelCalibrationData(model, splitLoader, classLabels, taskMode, device)
  # Resolve the sample count of the streamed split.
  numSamples = len(splitLoader.dataset)
  # Raise a clear error when the split carries no samples.
  if (numSamples == 0):
    # Shut down the pipeline workers before failing.
    pipeline.Shutdown()
    # Fail loudly because the calibration needs pixels.
    raise ValueError(f"Split \"{splitName}\" carries no samples for the calibration analysis.")
  # Initialize the per-class analysis collector.
  classAnalysis = {}
  # Iterate over every foreground class of the task.
  for classIdx, classLabel in enumerate(classLabels):
    # Resolve the calibration pair of the current class.
    classProbabilities = classData[int(classLabel)]["Probabilities"]
    # Resolve the binary ground truth of the current class.
    classTruths = classData[int(classLabel)]["Truths"]
    # Compute the equal-width expected calibration error through the HMB helper.
    classEce = float(ComputeECE(classProbabilities, classTruths, binCount=bins))
    # Compute the adaptive expected calibration error through the local equal-mass binning.
    classAdaptiveEce = ComputeAdaptiveECE(classProbabilities, classTruths, bins)
    # Compute the Brier score through the HMB helper.
    rawBrier = ComputeBrierScore(classProbabilities, classTruths)
    # Guard the Brier score against the invalid-input fallback of the helper.
    classBrier = float(rawBrier) if (rawBrier is not None) else float("nan")
    # Compute the mean predicted probability of the class.
    meanProbability = float(classProbabilities.mean()) if (classProbabilities.shape[0] > 0) else 0.0
    # Compute the observed foreground frequency of the class.
    observedFrequency = float(classTruths.astype(np.float64).mean()) if (classTruths.shape[0] > 0) else 0.0
    # Compute the per-bin statistics of the class.
    binStats = ComputeBinStatistics(classProbabilities, classTruths, bins)
    # Compute the per-bin Dice overlay of the class.
    perBinDice = ComputeBinDiceList(classProbabilities, classTruths, bins)
    # Merge the per-bin Dice into the bin statistics records.
    for binIdx, binRecord in enumerate(binStats):
      # Attach the Dice score of the current bin record.
      binRecord["Dice"] = perBinDice[binIdx]
    # Resolve the foreground class name from the recorded class names.
    className = classNames[classIdx + 1] if ((classIdx + 1) < len(classNames)) else f"Class{classLabel}"
    # Store the analysis record of the current class.
    classAnalysis[className] = {
      "ClassLabel"        : int(classLabel),
      "ECE"               : classEce,
      "AdaptiveECE"       : float(classAdaptiveEce),
      "Brier"             : classBrier,
      "MeanProbability"   : meanProbability,
      "PixelCount"        : int(classProbabilities.shape[0]),
      "PositivePixelCount": int(np.count_nonzero(classTruths)),
      "ObservedFrequency" : observedFrequency,
      "Bins"              : binStats,
      "PerBinDice"        : perBinDice,
    }
  # Concatenate the calibration pairs of every foreground class into the overall pool.
  overallProbabilities = np.concatenate([classData[int(label)]["Probabilities"] for label in classLabels]) if (
    len(classLabels) > 0) else np.zeros(0, dtype=np.float32)
  # Concatenate the ground truths of every foreground class into the overall pool.
  overallTruths = np.concatenate([classData[int(label)]["Truths"] for label in classLabels]) if (
    len(classLabels) > 0) else np.zeros(0, dtype=np.uint8)
  # Compute the overall equal-width expected calibration error through the HMB helper.
  overallEce = float(ComputeECE(overallProbabilities, overallTruths, binCount=bins))
  # Compute the overall adaptive expected calibration error through the local equal-mass binning.
  overallAdaptiveEce = ComputeAdaptiveECE(overallProbabilities, overallTruths, bins)
  # Compute the overall Brier score through the HMB helper.
  rawOverallBrier = ComputeBrierScore(overallProbabilities, overallTruths)
  # Guard the overall Brier score against the invalid-input fallback of the helper.
  overallBrier = float(rawOverallBrier) if (rawOverallBrier is not None) else float("nan")
  # Assemble the overall analysis record.
  overallAnalysis = {
    "ECE"            : overallEce,
    "AdaptiveECE"    : float(overallAdaptiveEce),
    "Brier"          : overallBrier,
    "MeanProbability": float(overallProbabilities.mean()) if (overallProbabilities.shape[0] > 0) else 0.0,
    "PixelCount"     : int(overallProbabilities.shape[0]),
  }
  # Resolve the analysis output directory of the seed folder.
  outputDir = seedDir / "CalibrationAnalysis"
  # Create the analysis output directory.
  outputDir.mkdir(parents=True, exist_ok=True)
  # Plot the per-class reliability diagrams.
  PlotReliabilityDiagrams(classAnalysis, outputDir, dpi)
  # Plot the per-class confidence histograms with the Dice overlay.
  PlotConfidenceHistograms(classAnalysis, bins, outputDir, dpi)
  # Resolve the calibration table path.
  resultsCsvPath = outputDir / "CalibrationResults.csv"
  # Open the calibration table for writing.
  with open(resultsCsvPath, "w", newline="") as csvFile:
    # Create the CSV writer of the calibration table.
    csvWriter = csv.writer(csvFile)
    # Write the header row of the calibration table.
    csvWriter.writerow(["Class", "ECE", "AdaptiveECE", "Brier", "MeanProbability", "PixelCount"])
    # Iterate over every foreground class of the analysis.
    for className, classRecord in classAnalysis.items():
      # Write the calibration row of the current class.
      csvWriter.writerow([className, classRecord["ECE"], classRecord["AdaptiveECE"], classRecord["Brier"],
                          classRecord["MeanProbability"], classRecord["PixelCount"]])
    # Write the overall calibration row of the table.
    csvWriter.writerow(["Overall", overallAnalysis["ECE"], overallAnalysis["AdaptiveECE"], overallAnalysis["Brier"],
                        overallAnalysis["MeanProbability"], overallAnalysis["PixelCount"]])
  # Report the saved calibration table.
  fprint(f"Calibration results saved to {resultsCsvPath}")
  # Assemble the calibration summary dictionary.
  summary = {
    "ExperimentName"     : seedDir.parent.name,
    "Seed"               : seedDir.name,
    "Split"              : splitName,
    "TaskMode"           : taskMode,
    "ModelName"          : modelName,
    "NumSamples"         : int(numSamples),
    "ImageSize"          : int(imageSize),
    "Bins"               : int(bins),
    "Overall"            : overallAnalysis,
    "Classes"            : classAnalysis,
    "ImplementationNotes": {
      "EqualWidthECE": "Computed through the HMB ComputeECE helper with the 1D confidences and the 0/1 binary truths of the class (the correctness path with the first bin closed at zero).",
      "AdaptiveECE"  : "Computed through a local equal-mass binning of the sorted probabilities with the same bin count.",
      "Brier"        : "Computed through the HMB ComputeBrierScore helper over the class probabilities and the binary truths.",
      "PerBinDice"   : "Dice between the bin-membership mask (thresholded at the bin edges) and the binary ground truth of the class.",
    },
  }
  # Resolve the calibration summary path.
  summaryJsonPath = outputDir / "CalibrationSummary.json"
  # Save the calibration summary with the numpy-safe encoder.
  with open(summaryJsonPath, "w") as jsonFile:
    # Dump the summary dictionary into the JSON file.
    json.dump(summary, jsonFile, indent=4, cls=NumpyEncoder)
  # Report the saved calibration summary.
  fprint(f"Calibration summary saved to {summaryJsonPath}")
  # Write the plain-text interpretation of the calibration analysis.
  WriteCalibrationInterpretation(outputDir, summary)
  # Shut down the data pipeline workers.
  pipeline.Shutdown()
  # Report the completed seed analysis.
  fprint(f"Pixel calibration analysis of {seedDir.name} complete. Artifacts saved to {outputDir}")


# Execute the pixel calibration analysis from the configuration.
if (__name__ == "__main__"):
  # Apply the publication-quality matplotlib defaults.
  UpdateMatplotlibSettings()

  # Initialize the argument parser for the command-line interface.
  parser = argparse.ArgumentParser(description="Pixel Calibration Analysis of the Segmentation Pipeline")
  # Add the configuration file argument of the analysis.
  parser.add_argument(
    "--config",
    type=str,
    default="config.pytorch.yaml",
    help="Path to the YAML or JSON configuration file"
  )
  # Parse the command-line arguments into the namespace object.
  args = parser.parse_args()
  # Load the configuration from the requested file.
  config = ReadProjectConfig(args.config)
  # Resolve the experiments base directory from the configured output directory.
  baseOutputDir = str(Path(config.get("OutputDir", "Results")).parent)
  # Report the directory being scanned.
  fprint("Getting the results from:", baseOutputDir)
  # Resolve the target split name in the capitalized table convention.
  splitName = str(config.get("TargetSplit", "test")).strip().capitalize()
  # Report the selected split name.
  fprint(f"Using split \"{splitName}\".")
  # Resolve the configured statistic used to rank the experiments.
  statMetricName = str(config.get("StatMetric", "Dice"))
  # Resolve the reference experiment of the analysis.
  experimentName, experimentDir = ResolveReferenceExperiment(baseOutputDir, splitName, statMetricName)
  # Resolve the optional calibration section of the configuration.
  calibrationConfig = config.get("Calibration", {}) or {}
  # Resolve the confidence bin count of the calibration analysis.
  bins = int(calibrationConfig.get("Bins", 15))
  # Resolve the figure resolution of the calibration figures.
  dpi = int(calibrationConfig.get("Dpi", 720))
  # Extract the dataset root from the configuration.
  dataDir = config.get("DataDir", "./Data")
  # Extract the batch size of the evaluation loaders.
  batchSize = int(config.get("BatchSize", 16))
  # Extract the data loader worker count.
  numWorkers = int(config.get("NumWorkers", 2))
  # Extract the dataset split settings of the optional section.
  dataSplitConfig = config.get("DataSplit", {}) or {}
  # Extract the split ratio tuple from the split section.
  splitRatio = tuple(dataSplitConfig.get("Ratio", [0.8, 0.1, 0.1]))
  # Extract the split seed from the split section.
  splitSeed = int(dataSplitConfig.get("Seed", 1337))
  # Resolve the computation device from the configured preference.
  devicePref = str(config.get("Device", "auto"))
  # Fall back to the available accelerator when the automatic device is requested.
  if (devicePref == "auto"):
    # Use the CUDA accelerator when it is available and stay on the CPU otherwise.
    device = "cuda" if (torch.cuda.is_available()) else "cpu"
  else:
    # Use the explicitly configured device.
    device = devicePref
  # Report the selected computation device.
  fprint(f"Using device: {device}.")
  # Discover every seed folder of the reference experiment.
  seedDirs = DiscoverSeedFolders(experimentDir)
  # Raise an explicit error when the experiment carries no seed folder.
  if (len(seedDirs) == 0):
    # Fail loudly listing the experiment folder.
    raise FileNotFoundError(f"No \"Seed-*\" folders found under \"{experimentDir}\".")
  # Report the number of seed folders being analyzed.
  fprint(f"Analyzing {len(seedDirs)} seed folder(s): {[str(p.name) for p in seedDirs]}")
  # Iterate over every seed folder of the reference experiment.
  for seedDir in seedDirs:
    # Print the seed analysis banner.
    fprint(f"\n{'=' * 60}")
    # Report the seed folder being analyzed.
    fprint(f"Pixel calibration analysis | {experimentName} | {seedDir.name}")
    # Print the closing separator line of the banner.
    fprint(f"{'=' * 60}\n")
    # Wrap the per-seed analysis in the continuation guard.
    try:
      # Run the complete calibration analysis of the current seed folder.
      RunCalibrationAnalysisForSeed(
        seedDir=seedDir,
        config=config,
        splitName=splitName,
        device=device,
        dataDir=dataDir,
        batchSize=batchSize,
        numWorkers=numWorkers,
        splitRatio=splitRatio,
        splitSeed=splitSeed,
        bins=bins,
        dpi=dpi,
      )
    # Catch every exception of the per-seed analysis.
    except Exception as seedError:
      # Report the failed seed analysis.
      fprint(f"ERROR in the calibration analysis of {seedDir.name}: {seedError}")
      # Print the full traceback of the failure.
      traceback.print_exc()
      # Report the continuation to the next seed folder.
      fprint("Continuing to the next seed folder...")
      # Continue to the next seed folder.
      continue
  # Report the completion of every seed analysis.
  fprint("Pixel calibration analysis of every seed folder completed.")

# ===============================================================================
# PHASE 7 - MINORITY CLASS PRECISION-RECALL CURVES.
# ===============================================================================
# This module resolves the reference experiment of the segmentation grid, rebuilds its best checkpoint per seed, and computes the per-class pixel-level precision-recall curves with the small-structure minority classes highlighted.

# Import the argparse module for command-line interface.
import argparse
# Import the csv module for writing the metric table.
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
# Import the matplotlib publication style helper.
from HMB.PlotsHelper import UpdateMatplotlibSettings
# Import the model checkpoint loading helper.
from HMB.PyTorchHelper import LoadModel
# Import the configuration and JSON serialization helpers.
from HMB.SerializationHelper import NumpyEncoder, ReadProjectConfig
# Import the pyplot module from matplotlib.
from matplotlib import pyplot as plt
# Import the Line2D proxy for the combined legends.
from matplotlib.lines import Line2D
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


# Stream the split once and collect the per-class pixel probabilities, truths, and prevalences.
def CollectPixelClassData(model, dataLoader, classLabels, taskMode, device):
  '''
  Collect the per-pixel class probabilities and binary masks with the prevalences.
  '''

  # Initialize the probability chunk collectors keyed by the class label.
  probabilityChunks = {int(label): [] for label in classLabels}
  # Initialize the ground-truth chunk collectors keyed by the class label.
  truthChunks = {int(label): [] for label in classLabels}
  # Initialize the per-sample prevalence collectors keyed by the class label.
  prevalenceChunks = {int(label): [] for label in classLabels}
  # Move the model to the target device.
  model = model.to(device)
  # Switch the model to evaluation mode.
  model.eval()
  # Disable the gradient computation of the streaming pass.
  with torch.no_grad():
    # Iterate over the split batches with a progress bar.
    for inputs, masks in tqdm(dataLoader, desc="Streaming class pixels", leave=False):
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
        # Iterate over every sample of the batch for the prevalence collection.
        for sampleIdx in range(maskNumpy.shape[0]):
          # Collect the per-sample ground-truth pixel fraction of the class.
          prevalenceChunks[int(label)].append(float((maskNumpy[sampleIdx] == int(label)).mean()))
  # Assemble the concatenated per-class data arrays.
  classData = {}
  # Iterate over every foreground class of the task.
  for label in classLabels:
    # Concatenate the probability chunks of the class.
    classProbabilities = np.concatenate(probabilityChunks[int(label)]) if (
      len(probabilityChunks[int(label)]) > 0) else np.zeros(0, dtype=np.float32)
    # Concatenate the ground-truth chunks of the class.
    classTruths = np.concatenate(truthChunks[int(label)]) if (len(truthChunks[int(label)]) > 0) else np.zeros(0,
                                                                                                              dtype=np.uint8)
    # Concatenate the per-sample prevalence list of the class.
    classPrevalences = list(prevalenceChunks[int(label)])
    # Store the concatenated data of the class.
    classData[int(label)] = {"Probabilities"       : classProbabilities, "Truths": classTruths,
                             "PerSamplePrevalences": classPrevalences}
  # Return the per-class data.
  return classData


# Sweep the probability threshold grid and compute the pixel-level precision and recall.
def ComputePrecisionRecallCurve(probabilities, truths, thresholdCount):
  '''
  Compute the pixel-level precision-recall pairs over the threshold grid.
  '''

  # Build the swept probability threshold grid over the unit interval.
  thresholds = np.linspace(0.0, 1.0, max(2, int(thresholdCount)))
  # Cast the ground truth to the boolean convention of the overlap counts.
  truthMask = truths.astype(bool)
  # Count the ground-truth positives of the class.
  gtPositiveCount = int(np.count_nonzero(truthMask))
  # Initialize the precision and recall collectors.
  precisions, recalls = [], []
  # Iterate over every threshold of the swept grid.
  for threshold in thresholds:
    # Threshold the class probabilities at the current level.
    predMask = probabilities >= threshold
    # Count the predicted positives of the current threshold.
    predPositiveCount = int(np.count_nonzero(predMask))
    # Count the true positives of the current threshold.
    truePositiveCount = int(np.count_nonzero(predMask & truthMask))
    # Resolve the precision with the empty-prediction convention of one.
    precisionValue = (truePositiveCount / predPositiveCount) if (predPositiveCount > 0) else 1.0
    # Resolve the recall with the absent-class convention of zero.
    recallValue = (truePositiveCount / gtPositiveCount) if (gtPositiveCount > 0) else 0.0
    # Collect the precision of the current threshold.
    precisions.append(float(precisionValue))
    # Collect the recall of the current threshold.
    recalls.append(float(recallValue))
  # Return the threshold grid with the precision and recall arrays.
  return thresholds, np.asarray(precisions, dtype=np.float64), np.asarray(recalls, dtype=np.float64)


# Integrate the precision-recall curve with the trapezoid rule.
def ComputeAUPRC(precisions, recalls):
  '''
  Compute the area under the precision-recall curve by the trapezoid rule.
  '''

  # Guard the degenerate curve of a single point.
  if (len(recalls) < 2):
    # Report zero area for the degenerate curve.
    return 0.0
  # Resolve the recall-sorted point order of the curve.
  order = np.argsort(recalls, kind="stable")
  # Reorder the recall coordinates into the sorted sequence.
  sortedRecalls = recalls[order]
  # Reorder the precision coordinates into the same sequence.
  sortedPrecisions = precisions[order]
  # Sum the trapezoid areas between the consecutive curve points.
  area = float(np.sum((sortedRecalls[1:] - sortedRecalls[:-1]) * (sortedPrecisions[1:] + sortedPrecisions[:-1]) * 0.5))
  # Clip the tiny numerical artifacts of the integration.
  return float(max(0.0, area))


# Resolve the F1-optimal operating point of one precision-recall curve.
def ComputeBestF1OperatingPoint(thresholds, precisions, recalls):
  '''
  Resolve the threshold with the best pixel-level F1 score of the curve.
  '''

  # Initialize the best threshold tracker.
  bestThreshold = float(thresholds[0]) if (len(thresholds) > 0) else 0.0
  # Initialize the best F1 tracker.
  bestF1 = 0.0
  # Iterate over every operating point of the swept grid.
  for pointIdx in range(len(thresholds)):
    # Resolve the F1 denominator of the current operating point.
    denominator = precisions[pointIdx] + recalls[pointIdx]
    # Resolve the F1 score guarded against the zero denominator.
    f1Value = ((2.0 * precisions[pointIdx] * recalls[pointIdx]) / denominator) if (denominator > 0.0) else 0.0
    # Keep the first operating point when no point was seen yet.
    if ((pointIdx == 0) or (f1Value > bestF1)):
      # Store the threshold of the current operating point.
      bestThreshold = float(thresholds[pointIdx])
      # Store the F1 score of the current operating point.
      bestF1 = float(f1Value)
  # Return the F1-optimal threshold and its F1 score.
  return bestThreshold, bestF1


# Plot the per-class precision-recall curves with the zoomed minority panel.
def PlotPRCurves(classAnalysis, minorityPrevalence, outputDir, dpi):
  '''
  Draw every class curve on one canvas with a zoomed minority-only panel.
  '''

  # Collect the minority class names in the recorded order.
  minorityNames = [name for name, record in classAnalysis.items() if (record["IsMinority"])]
  # Collect the non-minority class names in the recorded order.
  regularNames = [name for name, record in classAnalysis.items() if (not record["IsMinority"])]
  # Initialize the class color lookup.
  colorLookup = {}
  # Assign the warm autumn colors to the minority classes.
  for colorIdx, className in enumerate(minorityNames):
    # Sample the autumn colormap for the current minority class.
    colorLookup[className] = plt.cm.autumn((colorIdx + 0.5) / max(1, len(minorityNames)))
  # Assign the cool winter colors to the non-minority classes.
  for colorIdx, className in enumerate(regularNames):
    # Sample the winter colormap for the current non-minority class.
    colorLookup[className] = plt.cm.winter((colorIdx + 0.5) / max(1, len(regularNames)))
  # Create the two-panel precision-recall figure.
  figure, (mainAxis, zoomAxis) = plt.subplots(1, 2, figsize=(15, 7))
  # Create the legend proxy of the prevalence baselines.
  baselineProxy = Line2D([0], [0], linestyle=":", color="black", linewidth=1.0, alpha=0.6)
  # Iterate over every class of the analysis on the main panel.
  for className, record in classAnalysis.items():
    # Resolve the minority tag of the legend entry.
    minorityTag = " [minority]" if (record["IsMinority"]) else ""
    # Draw the precision-recall curve of the class.
    mainAxis.plot(record["Recalls"], record["Precisions"], color=colorLookup[className],
                  linewidth=2.5 if (record["IsMinority"]) else 1.6,
                  label=f"{className}{minorityTag} (AUPRC={record['AUPRC']:.3f})")
    # Draw the prevalence baseline of the class.
    mainAxis.axhline(record["Prevalence"], color=colorLookup[className], linestyle=":", linewidth=1.0, alpha=0.45)
  # Set the x-axis limits of the main panel.
  mainAxis.set_xlim([0.0, 1.02])
  # Set the y-axis limits of the main panel.
  mainAxis.set_ylim([0.0, 1.02])
  # Set the x-axis label of the main panel.
  mainAxis.set_xlabel("Recall", fontsize=12, fontweight="bold")
  # Set the y-axis label of the main panel.
  mainAxis.set_ylabel("Precision", fontsize=12, fontweight="bold")
  # Set the title of the main panel.
  mainAxis.set_title("Per-Class Pixel Precision-Recall Curves", fontsize=13, fontweight="bold")
  # Collect the curve handles of the main panel.
  mainHandles, mainLabels = mainAxis.get_legend_handles_labels()
  # Add the combined legend of the curves and the prevalence baselines.
  mainAxis.legend(mainHandles + [baselineProxy], mainLabels + ["Prevalence baseline"], loc="lower left", fontsize=9)
  # Add the grid lines of the main panel.
  mainAxis.grid(True, linestyle="--", alpha=0.4)
  # Resolve the minority panel content.
  if (len(minorityNames) == 0):
    # Print the empty-panel note when no class is a minority at the threshold.
    zoomAxis.text(0.5, 0.5, f"No class is a minority at the prevalence threshold {minorityPrevalence}.", ha="center",
                  va="center", transform=zoomAxis.transAxes, fontsize=12)
  else:
    # Iterate over every minority class on the zoomed panel.
    for className in minorityNames:
      # Resolve the record of the current minority class.
      record = classAnalysis[className]
      # Draw the precision-recall curve of the minority class.
      zoomAxis.plot(record["Recalls"], record["Precisions"], color=colorLookup[className], linewidth=2.5,
                    label=f"{className} [minority] (AUPRC={record['AUPRC']:.3f})")
      # Draw the prevalence baseline of the minority class.
      zoomAxis.axhline(record["Prevalence"], color=colorLookup[className], linestyle=":", linewidth=1.0, alpha=0.45)
    # Collect the precision values of every minority curve.
    minorityPrecisions = np.concatenate(
      [np.asarray(classAnalysis[name]["Precisions"], dtype=np.float64) for name in minorityNames])
    # Resolve the lowest prevalence of the minority classes.
    lowestMinorityPrevalence = min(classAnalysis[name]["Prevalence"] for name in minorityNames)
    # Resolve the lower precision bound of the zoomed panel.
    zoomLower = max(0.0, min(float(minorityPrecisions.min()), 0.8 * lowestMinorityPrevalence))
    # Apply the zoomed limits so the minority curves and their baselines stay visible.
    zoomAxis.set_xlim([0.0, 1.02])
    # Apply the zoomed precision window of the minority panel.
    zoomAxis.set_ylim([zoomLower, 1.02])
  # Set the x-axis label of the zoomed panel.
  zoomAxis.set_xlabel("Recall", fontsize=12, fontweight="bold")
  # Set the y-axis label of the zoomed panel.
  zoomAxis.set_ylabel("Precision", fontsize=12, fontweight="bold")
  # Set the title of the zoomed panel.
  zoomAxis.set_title("Minority Classes (Zoomed)", fontsize=13, fontweight="bold")
  # Add the legend of the zoomed panel when it carries minority curves.
  if (len(minorityNames) > 0):
    # Add the minority legend of the zoomed panel.
    zoomAxis.legend(loc="lower left", fontsize=9)
  # Add the grid lines of the zoomed panel.
  zoomAxis.grid(True, linestyle="--", alpha=0.4)
  # Adjust the figure layout.
  figure.tight_layout()
  # Resolve the figure file path.
  figurePath = str(Path(outputDir) / "PRCurves.png")
  # Save the precision-recall figure.
  figure.savefig(figurePath, dpi=dpi, bbox_inches="tight")
  # Close the precision-recall figure.
  plt.close(figure)
  # Report the saved figure path.
  fprint(f"Precision-recall curves saved to {figurePath}")


# Write the plain-text interpretation of the minority class analysis.
def WriteMinorityInterpretation(outputDir, summary):
  '''
  Write the human-readable findings next to the precision-recall artifacts.
  '''

  # Initialize the interpretation line collector.
  lines = []
  # Append the title banner of the interpretation.
  lines.append("MINORITY CLASS PRECISION-RECALL ANALYSIS - INTERPRETATION")
  # Append the separator line of the banner.
  lines.append("=" * 55)
  # Append the empty spacing line.
  lines.append("")
  # Append the provenance line of the analysis.
  lines.append(
    f"Reference experiment: {summary['ExperimentName']} | Seed folder: {summary['Seed']} | Split: {summary['Split']} | Samples: {summary['NumSamples']}.")
  # Append the methodology note of the streaming pass.
  lines.append(
    "The split was streamed once with the rebuilt best checkpoint, and the predicted class probability of every foreground class was collected for every pixel together with the binary ground-truth mask of the class.")
  # Append the methodology note of the curve construction.
  lines.append(
    f"Every class curve sweeps {summary['ThresholdCount']} probability thresholds over the unit interval, computes the pixel-level precision and recall of every thresholded mask, and integrates the trapezoid area as the AUPRC.")
  # Append the methodology note of the prevalence definition.
  lines.append(
    "The class prevalence is the ground-truth pixel fraction of the class averaged over the samples of the split, and the dotted horizontal lines mark that random-guessing baseline on the curves.")
  # Append the methodology note of the minority criterion.
  lines.append(
    f"A class counts as a minority class when its prevalence stays below the configured threshold of {summary['MinorityPrevalenceThreshold']}.")
  # Append the empty spacing line.
  lines.append("")
  # Append the minority section banner.
  lines.append("MINORITY CLASSES")
  # Resolve the minority summary sentence.
  if (len(summary["MinorityClasses"]) == 0):
    # Append the no-minority conclusion.
    lines.append(
      f"No class falls below the prevalence threshold {summary['MinorityPrevalenceThreshold']}, so every foreground class is a majority structure on this split.")
  else:
    # Append the minority class list line.
    lines.append(f"Minority classes at the configured threshold: {', '.join(summary['MinorityClasses'])}.")
  # Append the empty spacing line.
  lines.append("")
  # Append the per-class section banner.
  lines.append("PER-CLASS CURVES AND OPERATING POINTS")
  # Iterate over every foreground class of the analysis.
  for className, record in summary["Classes"].items():
    # Resolve the minority tag of the class.
    minorityTag = " (minority)" if (record["IsMinority"]) else ""
    # Append the class statistics line.
    lines.append(
      f"- {className}{minorityTag}: Prevalence={record['Prevalence']:.4f} | AUPRC={record['AUPRC']:.4f} | BestF1={record['BestF1']:.4f} at threshold {record['BestF1Threshold']:.3f}.")
    # Resolve the skill ratio of the curve over its prevalence baseline.
    skillRatio = (record["AUPRC"] / record["Prevalence"]) if (record["Prevalence"] > 1e-12) else None
    # Append the skill interpretation guarded against a zero prevalence.
    if (skillRatio is None):
      # Append the absent-class conclusion.
      lines.append(
        "  The class carries no ground-truth pixels on this split, so its curve measures only the false-positive behavior of the probability channel.")
    elif (skillRatio > 1.5):
      # Append the skillful-ranking conclusion.
      lines.append(
        f"  The curve beats its prevalence baseline by a factor of {skillRatio:.2f}, so the probability ranking of the class carries real signal beyond the class imbalance.")
    elif (skillRatio > 1.0):
      # Append the weakly-skillful conclusion.
      lines.append(
        f"  The curve only mildly beats its prevalence baseline (factor {skillRatio:.2f}), so the ranking signal is weak relative to the imbalance.")
    else:
      # Append the uninformative-ranking conclusion.
      lines.append(
        f"  The curve stays at or below its prevalence baseline (factor {skillRatio:.2f}), so the probability channel barely separates the class from the background on this split.")
  # Append the empty spacing line.
  lines.append("")
  # Append the recommendation section banner.
  lines.append("RECOMMENDATIONS")
  # Append the operating-point recommendation.
  lines.append(
    "Use the exported F1-optimal thresholds as per-class operating points when the default argmax decision under-serves a minority class, and prefer recall-heavy thresholds on the minority curves when small structures must not be missed.")
  # Append the imbalance recommendation.
  lines.append(
    "Minority classes with a low AUPRC deserve region-based losses, oversampling of the samples that carry them, or post-hoc threshold tuning before any deployment claim about small structures.")
  # Resolve the interpretation file path.
  interpretationPath = Path(outputDir) / "Interpretation.txt"
  # Write the interpretation text next to the figures.
  with open(interpretationPath, "w", encoding="utf-8") as textFile:
    # Write every interpretation line with a trailing newline.
    textFile.write("\n".join(lines) + "\n")
  # Report the saved interpretation path.
  fprint(f"Interpretation saved to {interpretationPath}")


# Run the complete minority class precision-recall analysis of one seed folder.
def RunMinorityPRAnalysisForSeed(seedDir, config, splitName, device, dataDir, batchSize, numWorkers, splitRatio,
                                 splitSeed, minorityPrevalence, thresholdCount, dpi):
  '''
  Rebuild one seed run, stream the target split, and export every artifact.
  '''

  # Report the start of the per-seed analysis.
  fprint(f"Starting the minority class precision-recall analysis of {seedDir} on the {splitName} split.")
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
  # Collect the per-class pixel data of the split.
  classData = CollectPixelClassData(model, splitLoader, classLabels, taskMode, device)
  # Resolve the sample count of the streamed split.
  numSamples = len(splitLoader.dataset)
  # Raise a clear error when the split carries no samples.
  if (numSamples == 0):
    # Shut down the pipeline workers before failing.
    pipeline.Shutdown()
    # Fail loudly because the analysis needs pixels.
    raise ValueError(f"Split \"{splitName}\" carries no samples for the precision-recall analysis.")
  # Initialize the per-class analysis collector.
  classAnalysis = {}
  # Iterate over every foreground class of the task.
  for classIdx, classLabel in enumerate(classLabels):
    # Resolve the calibration pair of the current class.
    classProbabilities = classData[int(classLabel)]["Probabilities"]
    # Resolve the binary ground truth of the current class.
    classTruths = classData[int(classLabel)]["Truths"]
    # Resolve the per-sample prevalence list of the current class.
    classPrevalences = classData[int(classLabel)]["PerSamplePrevalences"]
    # Compute the swept precision-recall curve of the class.
    thresholds, precisions, recalls = ComputePrecisionRecallCurve(classProbabilities, classTruths, thresholdCount)
    # Compute the trapezoid area under the precision-recall curve.
    auprc = ComputeAUPRC(precisions, recalls)
    # Resolve the F1-optimal operating point of the curve.
    bestF1Threshold, bestF1 = ComputeBestF1OperatingPoint(thresholds, precisions, recalls)
    # Compute the sample-averaged prevalence of the class.
    prevalence = float(np.mean(classPrevalences)) if (len(classPrevalences) > 0) else 0.0
    # Compute the pooled pixel prevalence of the class.
    pooledPrevalence = float(classTruths.astype(np.float64).mean()) if (classTruths.shape[0] > 0) else 0.0
    # Resolve the minority flag of the class.
    isMinority = bool(prevalence < minorityPrevalence)
    # Resolve the foreground class name from the recorded class names.
    className = classNames[classIdx + 1] if ((classIdx + 1) < len(classNames)) else f"Class{classLabel}"
    # Store the analysis record of the current class.
    classAnalysis[className] = {
      "ClassLabel"        : int(classLabel),
      "Prevalence"        : prevalence,
      "PooledPrevalence"  : pooledPrevalence,
      "PositivePixelCount": int(np.count_nonzero(classTruths)),
      "PixelCount"        : int(classProbabilities.shape[0]),
      "AUPRC"             : float(auprc),
      "IsMinority"        : isMinority,
      "BestF1Threshold"   : float(bestF1Threshold),
      "BestF1"            : float(bestF1),
      "Thresholds"        : [float(v) for v in thresholds],
      "Precisions"        : [float(v) for v in precisions],
      "Recalls"           : [float(v) for v in recalls],
    }
  # Collect the minority class names in the recorded order.
  minorityClasses = [name for name, record in classAnalysis.items() if (record["IsMinority"])]
  # Report the resolved minority classes of the split.
  fprint(
    f"Minority classes below the prevalence threshold {minorityPrevalence}: {minorityClasses if (len(minorityClasses) > 0) else 'None'}")
  # Resolve the analysis output directory of the seed folder.
  outputDir = seedDir / "MinorityClassPRAnalysis"
  # Create the analysis output directory.
  outputDir.mkdir(parents=True, exist_ok=True)
  # Plot the per-class precision-recall curves with the zoomed minority panel.
  PlotPRCurves(classAnalysis, minorityPrevalence, outputDir, dpi)
  # Resolve the metric table path.
  metricsCsvPath = outputDir / "PRMetrics.csv"
  # Open the metric table for writing.
  with open(metricsCsvPath, "w", newline="") as csvFile:
    # Create the CSV writer of the metric table.
    csvWriter = csv.writer(csvFile)
    # Write the header row of the metric table.
    csvWriter.writerow(["ClassName", "Prevalence", "AUPRC", "IsMinority", "BestF1Threshold", "BestF1"])
    # Iterate over every foreground class of the analysis.
    for className, record in classAnalysis.items():
      # Write the metric row of the current class.
      csvWriter.writerow(
        [className, record["Prevalence"], record["AUPRC"], record["IsMinority"], record["BestF1Threshold"],
         record["BestF1"]])
  # Report the saved metric table.
  fprint(f"Precision-recall metrics saved to {metricsCsvPath}")
  # Assemble the analysis summary dictionary.
  summary = {
    "ExperimentName"             : seedDir.parent.name,
    "Seed"                       : seedDir.name,
    "Split"                      : splitName,
    "TaskMode"                   : taskMode,
    "ModelName"                  : modelName,
    "NumSamples"                 : int(numSamples),
    "ImageSize"                  : int(imageSize),
    "ThresholdCount"             : int(thresholdCount),
    "MinorityPrevalenceThreshold": float(minorityPrevalence),
    "MinorityClasses"            : minorityClasses,
    "Classes"                    : classAnalysis,
    "Notes"                      : {
      "Prevalence": "The sample-averaged ground-truth pixel fraction of the class over the split (the pooled pixel fraction is stored separately).",
      "AUPRC"     : "Trapezoid area under the recall-sorted precision-recall points of the swept threshold grid.",
      "Minority"  : "A class is a minority when its sample-averaged prevalence is strictly below the configured threshold.",
      "Baselines" : "The dotted horizontal lines on the figure mark the prevalence baseline of every class, the precision of a random ranker.",
    },
  }
  # Resolve the analysis summary path.
  summaryJsonPath = outputDir / "PRSummary.json"
  # Save the analysis summary with the numpy-safe encoder.
  with open(summaryJsonPath, "w") as jsonFile:
    # Dump the summary dictionary into the JSON file.
    json.dump(summary, jsonFile, indent=4, cls=NumpyEncoder)
  # Report the saved analysis summary.
  fprint(f"Precision-recall summary saved to {summaryJsonPath}")
  # Write the plain-text interpretation of the minority class analysis.
  WriteMinorityInterpretation(outputDir, summary)
  # Shut down the data pipeline workers.
  pipeline.Shutdown()
  # Report the completed seed analysis.
  fprint(f"Minority class precision-recall analysis of {seedDir.name} complete. Artifacts saved to {outputDir}")


# Execute the minority class precision-recall analysis from the configuration.
if (__name__ == "__main__"):
  # Apply the publication-quality matplotlib defaults.
  UpdateMatplotlibSettings()

  # Initialize the argument parser for the command-line interface.
  parser = argparse.ArgumentParser(description="Minority Class Precision-Recall Curves of the Segmentation Pipeline")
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
  # Resolve the optional minority precision-recall section of the configuration.
  minorityConfig = config.get("MinorityPR", {}) or {}
  # Resolve the prevalence threshold of the minority classes.
  minorityPrevalence = float(minorityConfig.get("MinorityPrevalence", 0.05))
  # Resolve the number of swept probability thresholds.
  thresholdCount = int(minorityConfig.get("Thresholds", 50))
  # Resolve the figure resolution of the precision-recall figures.
  dpi = int(minorityConfig.get("Dpi", 720))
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
    fprint(f"Minority class precision-recall analysis | {experimentName} | {seedDir.name}")
    # Print the closing separator line of the banner.
    fprint(f"{'=' * 60}\n")
    # Wrap the per-seed analysis in the continuation guard.
    try:
      # Run the complete precision-recall analysis of the current seed folder.
      RunMinorityPRAnalysisForSeed(
        seedDir=seedDir,
        config=config,
        splitName=splitName,
        device=device,
        dataDir=dataDir,
        batchSize=batchSize,
        numWorkers=numWorkers,
        splitRatio=splitRatio,
        splitSeed=splitSeed,
        minorityPrevalence=minorityPrevalence,
        thresholdCount=thresholdCount,
        dpi=dpi,
      )
    # Catch every exception of the per-seed analysis.
    except Exception as seedError:
      # Report the failed seed analysis.
      fprint(f"ERROR in the minority class analysis of {seedDir.name}: {seedError}")
      # Print the full traceback of the failure.
      traceback.print_exc()
      # Report the continuation to the next seed folder.
      fprint("Continuing to the next seed folder...")
      # Continue to the next seed folder.
      continue
  # Report the completion of every seed analysis.
  fprint("Minority class precision-recall analysis of every seed folder completed.")

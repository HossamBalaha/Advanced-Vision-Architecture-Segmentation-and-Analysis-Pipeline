import argparse  # Import the argparse module for the command-line interface.
import json  # Import the json module for reading the split evaluation metrics.
import traceback  # Import the traceback module for the per-seed failure reports.
import numpy as np  # Import the numpy module for the metric aggregations.
import pandas  # Import the pandas module for the reference experiment resolution.
import torch  # Import the torch module for the inference forward passes.
from HMB.LoggingHelper import fprint  # Import the console printing helper.
from HMB.PlotsHelper import UpdateMatplotlibSettings  # Import the matplotlib publication style helper.
from HMB.PyTorchHelper import LoadModel  # Import the model checkpoint loading helper.
from HMB.SerializationHelper import ReadProjectConfig  # Import the project configuration reader.
import matplotlib  # Import the matplotlib module for the backend selection.

# Select the headless Agg backend so the phase never requires a display server.
matplotlib.use("Agg")

from matplotlib import pyplot as plt  # Import the pyplot module from matplotlib.
from pathlib import Path  # Import the Path module for filesystem paths.
from tqdm import tqdm  # Import the tqdm module for progress bars.
from Phase1_PyTorchUNetSegmentationPipeline import (  # Import the frozen engine pieces of the Phase1 pipeline.
  BuildSegmentationModel,
  ComputePredictionFromLogits,
  ComputeSampleMetrics,
  DiscoverSegmentationPairs,
  LoadSegmentationPair,
  RenderColorCodedMask,
  RenderErrorMap,
  RenderSegmentationOverlay,
  ResolveDatasetSplitRoot,
  SegmentationImageMaskDataset,
  WriteColorLegendFile,
)

# Define the column titles of the five image panels of the gallery-style figures.
COLUMN_TITLES = ["Image", "Ground Truth", "Prediction", "Overlay", "Error Map"]


# Map the configured analysis metric to its column of the RawResults table.
def ResolveStatColumn(statMetric):
  '''
  Resolve the RawResults column that matches the configured StatMetric key.
  '''
  # Normalize the incoming metric name to the lowercase registry form.
  metricKey = str(statMetric).strip().lower()
  # Define the mapping from the configuration names to the raw column names.
  columnMap = {"dice": "MeanDice", "iou": "MeanIoU", "f1": "Weighted F1", "pixelaccuracy": "Micro Accuracy"}
  # Return the mapped column when the metric name is known.
  if (metricKey in columnMap):
    # Return the raw column name of the requested metric.
    return columnMap[metricKey]
  # Fall back to the mean Dice column for any unknown metric name.
  return "MeanDice"


# Resolve the best experiment of the grid from the aggregated RawResults table.
def ResolveReferenceExperiment(baseOutputDir, splitPrefix, statMetric):
  '''
  Resolve the reference experiment from RawResults.csv following the SPEC contract.
  '''
  # Resolve the raw results table of the experiment grid.
  rawResultsPath = Path(baseOutputDir) / "RawResults.csv"
  # Raise an explicit error when the aggregated table is missing.
  if (not rawResultsPath.exists()):
    # Fail loudly because the reference experiment cannot be resolved without the table.
    raise FileNotFoundError(
      f"RawResults.csv not found at {rawResultsPath}. Run Phase2B first to aggregate the experiment grid.")
  # Load the raw results table into a pandas DataFrame.
  recordsFrame = pandas.read_csv(rawResultsPath)
  # Filter the table rows by the requested split name.
  splitRecords = recordsFrame[recordsFrame["SplitName"] == splitPrefix]
  # Raise an explicit error when the requested split carries no record.
  if (splitRecords.empty):
    # Fail loudly instead of silently analyzing the wrong split.
    raise ValueError(f"No records found for split \"{splitPrefix}\" in RawResults.csv.")
  # Resolve the ranking column from the configured analysis metric.
  statColumn = ResolveStatColumn(statMetric)
  # Fall back to the mean Dice column when the mapped column is missing.
  if (statColumn not in splitRecords.columns):
    # Report the missing column before the fallback.
    fprint(f"Warning: stat column \"{statColumn}\" is missing from RawResults.csv; falling back to MeanDice.")
    # Use the mean Dice column as the ranking fallback.
    statColumn = "MeanDice"
  # Raise an explicit error when even the fallback column is missing.
  if (statColumn not in splitRecords.columns):
    # Fail loudly because the reference run cannot be ranked without the column.
    raise ValueError(f"The ranking column \"{statColumn}\" is missing from RawResults.csv.")
  # Convert the ranking column to numeric values with the silent coercion of junk.
  numericColumn = pandas.to_numeric(splitRecords[statColumn], errors="coerce")
  # Resolve the row index that maximizes the ranking column.
  bestRowIdx = numericColumn.idxmax()
  # Extract the winning record of the reference resolution.
  bestRecord = splitRecords.loc[bestRowIdx]
  # Extract the experiment name of the winning record.
  experimentName = str(bestRecord["ExperimentName"])
  # Resolve the experiment folder of the winning record.
  experimentDir = Path(baseOutputDir) / experimentName
  # Raise an explicit error when the experiment folder is missing.
  if (not experimentDir.is_dir()):
    # Fail loudly because every later step needs the experiment folder.
    raise FileNotFoundError(f"Reference experiment folder not found at {experimentDir}.")
  # Report the resolved reference experiment and its ranking score.
  fprint(
    f"Reference experiment: {experimentName} | Split: {splitPrefix} | Best {statColumn}: {float(bestRecord[statColumn]):.6f}")
  # Return the winning record and the resolved experiment directory.
  return bestRecord, experimentDir


# Load the recorded effective configuration of one seed run.
def LoadRunConfiguration(runDir):
  '''
  Load the ConfigUsed.yaml of one seed run folder.
  '''
  # Resolve the recorded configuration file of the seed run.
  configPath = Path(runDir) / "ConfigUsed.yaml"
  # Raise an explicit error when the recorded configuration is missing.
  if (not configPath.exists()):
    # Fail loudly because the model rebuild requires the recorded configuration.
    raise FileNotFoundError(
      f"ConfigUsed.yaml not found at {configPath}; the recorded run configuration is required to rebuild the model.")
  # Load and return the recorded configuration dictionary.
  return ReadProjectConfig(str(configPath))


# Load the split evaluation metadata of one seed run.
def LoadSplitMetadata(runDir, splitPrefix):
  '''
  Load the split evaluation metrics JSON that stores the task metadata.
  '''
  # Resolve the split evaluation metrics JSON of the seed run.
  metricsPath = Path(runDir) / splitPrefix / f"{splitPrefix}EvaluationMetrics.json"
  # Raise an explicit error when the split metrics file is missing.
  if (not metricsPath.exists()):
    # Fail loudly because the task mode and the class labels come from this file.
    raise FileNotFoundError(f"Split evaluation metrics not found at {metricsPath}.")
  # Open the split metrics file for reading.
  with open(metricsPath, "r") as metricsFile:
    # Parse and return the split evaluation metadata dictionary.
    return json.load(metricsFile)


# Resolve the dataset root that carries the requested split folder.
def ResolveAnalysisDataDir(runConfig, config, splitNameLower):
  '''
  Resolve the dataset root that carries the requested split folder.

  The resolution honors both dataset layouts of the training pipeline: roots that
  already carry the train/val/test split folders resolve directly, and flat
  Images/Masks roots resolve through the automatic SegSplit sibling folder the
  training pipeline materialized (DataDir/../SegSplit) - the exact contract of
  PyTorchSegmentationDataPipeline, so the interpretation phases never fail on a
  dataset the training phase itself accepted.
  '''
  # Initialize the candidate list of the dataset roots.
  candidateDirs = []
  # Extract the dataset root recorded by the finished run.
  recordedDataDir = runConfig.get("DataDir", None)
  # Queue the recorded dataset root when it is present.
  if (recordedDataDir is not None):
    # Append the recorded dataset root as the first candidate.
    candidateDirs.append(str(recordedDataDir))
  # Extract the dataset root of the analysis configuration.
  configuredDataDir = config.get("DataDir", "./Data")
  # Queue the configured dataset root when it is present and not already queued.
  if ((configuredDataDir is not None) and (str(configuredDataDir) not in candidateDirs)):
    # Append the configured dataset root as the fallback candidate.
    candidateDirs.append(str(configuredDataDir))
  # Iterate over every candidate dataset root.
  for candidateDir in candidateDirs:
    # Check whether the candidate carries the requested split folder directly.
    if ((Path(candidateDir) / splitNameLower).is_dir()):
      # Confirm the split folder carries discoverable image/mask pairs.
      splitImages, _ = DiscoverSegmentationPairs(str(Path(candidateDir) / splitNameLower))
      # Return the candidate when its split folder carries usable pairs.
      if (len(splitImages) > 0):
        # Return the split-root dataset root.
        return candidateDir
    # Check the automatic-split sibling root when the candidate is a flat pair layout.
    if (not ResolveDatasetSplitRoot(candidateDir)):
      # Resolve the automatic split root the training pipeline materialized beside the dataset.
      autoSplitRoot = Path(candidateDir).parent / "SegSplit"
      # Check whether the automatic split root carries the requested split folder.
      if ((autoSplitRoot / splitNameLower).is_dir()):
        # Confirm the automatic split folder carries discoverable image/mask pairs.
        splitImages, _ = DiscoverSegmentationPairs(str(autoSplitRoot / splitNameLower))
        # Return the automatic split root when its split folder carries usable pairs.
        if (len(splitImages) > 0):
          # Return the automatic split root of the flat layout.
          return str(autoSplitRoot)
  # Raise an explicit error when no candidate resolves the split.
  raise FileNotFoundError(
    f"None of the candidate dataset roots carries the \"{splitNameLower}\" split folder: {candidateDirs}. When the dataset uses the flat Images/Masks layout, make sure the SegSplit sibling folder of the training run exists (it is created by Phase1 next to DataDir).")


# Resolve the checkpoint path of one seed run honoring the configuration override.
def ResolveCheckpointPath(config, runDir):
  '''
  Resolve the checkpoint of the seed run with the SpecificCheckpointPath override.
  '''
  # Extract the optional explicit checkpoint path of the configuration.
  specificCheckpointPath = config.get("SpecificCheckpointPath", None)
  # Use the explicit checkpoint when the configuration provides one.
  if (specificCheckpointPath is not None):
    # Report the configuration override of the checkpoint.
    fprint(f"Using the specific checkpoint from the configuration: {specificCheckpointPath}")
    # Return the explicit checkpoint path.
    return Path(specificCheckpointPath)
  # Resolve the best checkpoint file of the seed run folder.
  return Path(runDir) / "BestModelCheckpoint.pth"


# Extract the finite Dice value of one dataset prediction entry.
def ExtractDice(entry):
  '''
  Extract the finite per-sample Dice value of one prediction entry.
  '''
  # Resolve the recorded Dice value of the entry.
  diceValue = float(entry["Metrics"].get("Dice", 0.0))
  # Guard the non-finite Dice values of degenerate samples.
  if (not np.isfinite(diceValue)):
    # Report the guarded degenerate value as zero.
    return 0.0
  # Return the finite Dice value of the entry.
  return diceValue


# Pick the annotation color of one sample row from its Dice value.
def PickDiceColor(diceValue):
  '''
  Pick the red, orange, or green annotation color from the Dice value.
  '''
  # Mark the failing samples with the red annotation color.
  if (diceValue < 0.5):
    # Return the red failure color of the annotation.
    return "#C44E52"
  # Mark the moderate samples with the orange annotation color.
  if (diceValue < 0.8):
    # Return the orange moderate color of the annotation.
    return "#DD8452"
  # Mark the excellent samples with the green annotation color.
  return "#55A868"


# Run the inference pass over one split and collect the per-sample entries.
def CollectDatasetPredictions(model, dataLoader, classLabels, taskMode, device):
  '''
  Run the inference pass over one split and collect the per-sample entries.
  '''
  # Initialize the per-sample entry list of the split.
  sampleEntries = []
  # Initialize the running sample index of the split.
  sampleIndex = 0
  # Resolve the label storage dtype from the class label range.
  storageDtype = np.uint8 if (max(classLabels) < 256) else np.int64
  # Disable the gradient computation of the inference pass.
  with torch.no_grad():
    # Iterate over the split batches with a progress bar.
    for inputs, masks in tqdm(dataLoader, desc="Collecting dataset predictions", leave=False):
      # Move the input batch to the target device.
      inputs = inputs.to(device)
      # Run the forward pass of the segmentation model.
      logits = model(inputs)
      # Convert the logits into the probability and label maps.
      probabilities, labelMaps = ComputePredictionFromLogits(logits, taskMode)
      # Move the ground-truth masks to the numpy domain.
      maskNumpy = masks.numpy()
      # Iterate over every sample of the current batch.
      for batchIdx in range(labelMaps.shape[0]):
        # Resolve the predicted label map of the current sample.
        predMap = labelMaps[batchIdx]
        # Resolve the ground-truth label map of the current sample.
        gtMap = maskNumpy[batchIdx]
        # Compute the per-sample metric block of the pair.
        sampleMetrics = ComputeSampleMetrics(predMap, gtMap, classLabels, taskMode)
        # Resolve the sample file name of the current pair.
        sampleName = Path(dataLoader.dataset.imageFiles[sampleIndex]).stem
        # Resolve the foreground probability summary of the current sample.
        if (taskMode == "binary"):
          # Take the sigmoid foreground channel of the binary head.
          meanForegroundProbability = float(probabilities[batchIdx, 1, :, :].mean())
        else:
          # Compute the mean probability of the predicted class per pixel.
          meanForegroundProbability = float(probabilities[batchIdx].max(axis=0).mean())
        # Attach the probability summary to the metric block.
        sampleMetrics["MeanForegroundProbability"] = meanForegroundProbability
        # Assemble the per-sample entry of the dataset interpretation.
        entry = {"SampleName": sampleName, "ImagePath": dataLoader.dataset.imageFiles[sampleIndex],
                 "MaskPath"  : dataLoader.dataset.maskFiles[sampleIndex], "PredMap": predMap.astype(storageDtype),
                 "GtMap"     : gtMap.astype(storageDtype), "Metrics": sampleMetrics}
        # Append the entry to the split list.
        sampleEntries.append(entry)
        # Advance the running sample index of the split.
        sampleIndex += 1
  # Return the per-sample entry list of the split.
  return sampleEntries


# Draw one sample row of a gallery-style figure.
def DrawSampleRow(axesGrid, rowIdx, entry, classLabels, overlayAlpha, annotationText, annotationColor,
                  withColumnTitles):
  '''
  Draw one sample row with the metric margin and the five image panels.
  '''
  # Resolve the predicted label map of the row sample.
  predMap = entry["PredMap"]
  # Resolve the ground-truth label map of the row sample.
  gtMap = entry["GtMap"]
  # Re-load the RGB display image of the row sample at the model input size.
  displayImage, _ = LoadSegmentationPair(entry["ImagePath"], entry["MaskPath"], int(predMap.shape[0]), 3)
  # Render the color-coded ground-truth mask panel.
  gtColored = RenderColorCodedMask(gtMap, classLabels)
  # Render the color-coded predicted mask panel.
  predColored = RenderColorCodedMask(predMap, classLabels)
  # Render the blended overlay of the prediction on the source image.
  overlayArray = RenderSegmentationOverlay(displayImage, predMap, classLabels, alpha=overlayAlpha)
  # Render the color-coded error map panel of the pair.
  errorArray = RenderErrorMap(predMap, gtMap, classLabels)
  # Collect the panel arrays in the column order of the figure.
  panelArrays = [displayImage, gtColored, predColored, overlayArray, errorArray]
  # Resolve the annotation axes of the row margin.
  annotationAxes = axesGrid[rowIdx, 0]
  # Hide the annotation axes frame of the row margin.
  annotationAxes.axis("off")
  # Draw the metric annotation on the left margin of the row.
  annotationAxes.text(0.5, 0.5, annotationText, ha="center", va="center", fontsize=8.5, fontweight="bold",
                      color=annotationColor, transform=annotationAxes.transAxes)
  # Iterate over the five image panels of the row.
  for panelIdx, panelArray in enumerate(panelArrays):
    # Resolve the panel axes of the current column.
    panelAxes = axesGrid[rowIdx, panelIdx + 1]
    # Draw the panel array on the axes.
    panelAxes.imshow(panelArray)
    # Hide the axis decorations of the panel.
    panelAxes.axis("off")
    # Set the column titles on the first row only.
    if (withColumnTitles):
      # Set the column title of the current panel.
      panelAxes.set_title(COLUMN_TITLES[panelIdx], fontsize=10, fontweight="bold")


# Export the dataset-wide interpretation gallery as PNG and PDF figures.
def ExportInterpretationGallery(galleryEntries, outputDir, classLabels, overlayAlpha, dpi, experimentName, runName,
                                splitPrefix):
  '''
  Export the ranked dataset-wide interpretation gallery as PNG and PDF.
  '''
  # Resolve the row count of the gallery.
  numRows = len(galleryEntries)
  # Return early when the gallery has no row to draw.
  if (numRows == 0):
    # Report the empty gallery and skip the export.
    fprint("The interpretation gallery is empty; no sample was selected for the export.")
    # Return to the caller without a figure.
    return
  # Create the gallery figure with the metric margin column.
  figure, axesGrid = plt.subplots(nrows=numRows, ncols=6, figsize=(19.5, max(6.0, 2.35 * numRows)), squeeze=False,
                                  gridspec_kw={"width_ratios": [1.15, 1.0, 1.0, 1.0, 1.0, 1.0]})
  # Iterate over every ranked row of the gallery.
  for rowIdx, entry in enumerate(galleryEntries):
    # Resolve the sample name of the row.
    sampleName = entry["SampleName"]
    # Extract the finite Dice value of the row sample.
    diceValue = ExtractDice(entry)
    # Extract the intersection-over-union value of the row sample.
    iouValue = float(entry["Metrics"].get("IoU", 0.0))
    # Compose the left-margin annotation of the row.
    annotationText = f"{sampleName}\nDice: {diceValue:.4f}\nIoU: {iouValue:.4f}"
    # Resolve the annotation color from the Dice value.
    annotationColor = PickDiceColor(diceValue)
    # Draw the current row of the gallery.
    DrawSampleRow(axesGrid, rowIdx, entry, classLabels, overlayAlpha, annotationText, annotationColor, (rowIdx == 0))
  # Set the title of the metric margin column.
  axesGrid[0, 0].set_title("Sample / Metrics", fontsize=10, fontweight="bold")
  # Compose the gallery suptitle with the ranking policy.
  figure.suptitle(
    f"Interpretation Gallery | {experimentName} | {runName} | {splitPrefix} Split | Samples Ranked by Ascending Dice (Failures First)",
    fontsize=13, fontweight="bold")
  # Adjust the gallery layout below the suptitle.
  plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.98))
  # Resolve the PNG output path of the gallery.
  galleryPngPath = Path(outputDir) / "InterpretationGallery.png"
  # Save the gallery figure as the high-resolution PNG.
  plt.savefig(galleryPngPath, dpi=dpi, bbox_inches="tight")
  # Resolve the PDF output path of the gallery.
  galleryPdfPath = Path(outputDir) / "InterpretationGallery.pdf"
  # Save the gallery figure as the vector PDF.
  plt.savefig(galleryPdfPath, dpi=dpi, bbox_inches="tight")
  # Close the gallery figure.
  plt.close(figure)
  # Report the exported gallery paths.
  fprint(f"Interpretation gallery saved to {galleryPngPath} and {galleryPdfPath}")


# Compute the false-positive and false-negative pixel budget of one pair.
def ComputeErrorBudget(predMap, gtMap, classLabels):
  '''
  Compute the false-positive and false-negative pixel budget of one pair.
  '''
  # Binarize the prediction to the foreground union of the known classes.
  predUnion = np.isin(predMap, classLabels)
  # Binarize the ground truth to the same foreground union.
  gtUnion = np.isin(gtMap, classLabels)
  # Count the false-positive pixels of the pair.
  fpPixels = int((predUnion & ~gtUnion).sum())
  # Count the false-negative pixels of the pair.
  fnPixels = int((~predUnion & gtUnion).sum())
  # Resolve the total error pixel count of the pair.
  totalErrorPixels = fpPixels + fnPixels
  # Compute the false-positive share of the error budget.
  fpShare = (float(fpPixels) / float(totalErrorPixels)) if (totalErrorPixels > 0) else 0.5
  # Classify the dominant error type from the error budget.
  if (totalErrorPixels == 0):
    # Report the perfect foreground overlap of the pair.
    dominantType = "no foreground error pixels"
  elif (fpShare > 0.6):
    # Report the over-segmentation dominance of the pair.
    dominantType = "false-positive dominant (over-segmentation)"
  elif (fpShare < 0.4):
    # Report the under-segmentation dominance of the pair.
    dominantType = "false-negative dominant (under-segmentation)"
  else:
    # Report the mixed error budget of the pair.
    dominantType = "mixed over- and under-segmentation"
  # Return the error pixel counts, the share, and the dominant type.
  return fpPixels, fnPixels, fpShare, dominantType


# Export the contrast sheet of the worst and best samples of the split.
def ExportBestVsWorstContrast(worstEntries, bestEntries, outputDir, classLabels, overlayAlpha, dpi, experimentName,
                              runName, splitPrefix):
  '''
  Export the side-by-side contrast sheet of the worst and best samples.
  '''
  # Concatenate the worst group and the best group into the row list.
  contrastEntries = list(worstEntries) + list(bestEntries)
  # Resolve the row count of the contrast sheet.
  numRows = len(contrastEntries)
  # Return early when the contrast sheet has no row to draw.
  if (numRows == 0):
    # Report the empty contrast sheet and skip the export.
    fprint("The best vs worst contrast sheet is empty; the split carried no sample.")
    # Return to the caller without a figure.
    return
  # Build the group label list aligned with the contrast row list.
  groupLabels = [f"Worst {idx + 1}" for idx in range(len(worstEntries))] + [f"Best {idx + 1}" for idx in
                                                                            range(len(bestEntries))]
  # Create the contrast figure with the metric margin column.
  figure, axesGrid = plt.subplots(nrows=numRows, ncols=6, figsize=(19.5, max(6.0, 2.55 * numRows)), squeeze=False,
                                  gridspec_kw={"width_ratios": [1.25, 1.0, 1.0, 1.0, 1.0, 1.0]})
  # Iterate over every contrast row of the sheet.
  for rowIdx, entry in enumerate(contrastEntries):
    # Resolve the sample name of the row.
    sampleName = entry["SampleName"]
    # Extract the finite Dice value of the row sample.
    diceValue = ExtractDice(entry)
    # Extract the intersection-over-union value of the row sample.
    iouValue = float(entry["Metrics"].get("IoU", 0.0))
    # Extract the boundary F1 value of the row sample.
    boundaryF1Value = float(entry["Metrics"].get("BoundaryF1", 0.0))
    # Compose the left-margin annotation of the contrast row.
    annotationText = f"{groupLabels[rowIdx]}: {sampleName}\nDice: {diceValue:.4f}\nIoU: {iouValue:.4f}\nBoundaryF1: {boundaryF1Value:.4f}"
    # Resolve the annotation color from the Dice value.
    annotationColor = PickDiceColor(diceValue)
    # Draw the current row of the contrast sheet.
    DrawSampleRow(axesGrid, rowIdx, entry, classLabels, overlayAlpha, annotationText, annotationColor, (rowIdx == 0))
  # Set the title of the metric margin column.
  axesGrid[0, 0].set_title("Group / Sample / Metrics", fontsize=10, fontweight="bold")
  # Compose the contrast suptitle with the group policy.
  figure.suptitle(
    f"Best vs Worst Contrast | {experimentName} | {runName} | {splitPrefix} Split | Three Highest and Three Lowest Dice Samples",
    fontsize=13, fontweight="bold")
  # Adjust the contrast layout below the suptitle.
  plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.98))
  # Resolve the output path of the contrast sheet.
  contrastPath = Path(outputDir) / "BestVsWorstContrast.png"
  # Save the contrast figure at the configured resolution.
  plt.savefig(contrastPath, dpi=dpi, bbox_inches="tight")
  # Close the contrast figure.
  plt.close(figure)
  # Report the exported contrast sheet path.
  fprint(f"Best vs worst contrast sheet saved to {contrastPath}")


# Export the Dice distribution histogram of the whole split.
def ExportDiceDistribution(sampleEntries, galleryEntries, outputDir, dpi, experimentName, runName, splitPrefix):
  '''
  Export the Dice distribution histogram with the exported samples highlighted.
  '''
  # Collect the finite Dice values of every split sample.
  allDiceValues = [ExtractDice(entry) for entry in sampleEntries]
  # Collect the finite Dice values of the exported gallery samples.
  exportedDiceValues = [ExtractDice(entry) for entry in galleryEntries]
  # Create the histogram figure of the split.
  figure = plt.figure(figsize=(10.0, 6.0))
  # Draw the histogram of the whole split over the unit Dice range.
  plt.hist(allDiceValues, bins=np.linspace(0.0, 1.0, 21), color="#4C72B0", edgecolor="white", alpha=0.85)
  # Initialize the legend label flag of the exported sample lines.
  firstExportedLine = True
  # Iterate over every exported Dice value.
  for diceValue in exportedDiceValues:
    # Draw the highlight line of the exported sample.
    plt.axvline(diceValue, color="#C44E52", linestyle="--", linewidth=1.4, alpha=0.8,
                label=("Exported gallery samples" if (firstExportedLine) else None))
    # Consume the legend label flag after the first line.
    firstExportedLine = False
  # Compute the mean Dice of the split.
  meanDice = float(np.mean(allDiceValues)) if (len(allDiceValues) > 0) else 0.0
  # Compute the median Dice of the split.
  medianDice = float(np.median(allDiceValues)) if (len(allDiceValues) > 0) else 0.0
  # Draw the mean Dice reference line of the split.
  plt.axvline(meanDice, color="#55A868", linestyle="-", linewidth=1.8, label=f"Mean Dice = {meanDice:.4f}")
  # Draw the median Dice reference line of the split.
  plt.axvline(medianDice, color="#8172B3", linestyle="-.", linewidth=1.8, label=f"Median Dice = {medianDice:.4f}")
  # Set the x-axis label of the histogram.
  plt.xlabel("Per-Sample Dice", fontsize=12, fontweight="bold")
  # Set the y-axis label of the histogram.
  plt.ylabel("Sample Count", fontsize=12, fontweight="bold")
  # Set the histogram title with the run context.
  plt.title(f"Dice Distribution | {experimentName} | {runName} | {splitPrefix} Split", fontsize=13, fontweight="bold")
  # Add the histogram legend.
  plt.legend()
  # Adjust the histogram layout.
  plt.tight_layout()
  # Resolve the output path of the histogram.
  histogramPath = Path(outputDir) / "DiceDistribution.png"
  # Save the histogram figure at the configured resolution.
  plt.savefig(histogramPath, dpi=dpi, bbox_inches="tight")
  # Close the histogram figure.
  plt.close(figure)
  # Report the exported histogram path.
  fprint(f"Dice distribution histogram saved to {histogramPath}")


# Compose the plain-text interpretation report of one seed run.
def BuildInterpretationText(contextInfo, sampleEntries, galleryEntries, worstEntries, bestEntries):
  '''
  Compose the plain-text interpretation report of one seed run.
  '''
  # Extract the reference context fields of the report.
  experimentName = contextInfo["ExperimentName"]
  # Extract the seed run name of the report.
  runName = contextInfo["RunName"]
  # Extract the analyzed split name of the report.
  splitPrefix = contextInfo["SplitPrefix"]
  # Extract the resolved checkpoint path of the report.
  checkpointPath = contextInfo["CheckpointPath"]
  # Extract the model description of the report.
  modelDescription = contextInfo["ModelDescription"]
  # Extract the segmentation task mode of the report.
  taskMode = contextInfo["TaskMode"]
  # Extract the class names text of the report.
  classNamesText = contextInfo["ClassNamesText"]
  # Extract the class labels of the error budget analysis.
  classLabels = contextInfo["ClassLabels"]
  # Extract the class labels text of the report.
  classLabelsText = contextInfo["ClassLabelsText"]
  # Extract the gallery export flag of the report.
  exportGallery = contextInfo["ExportGallery"]
  # Resolve the sample count of the analyzed split.
  sampleCount = len(sampleEntries)
  # Collect the finite Dice values of the whole split.
  allDiceValues = [ExtractDice(entry) for entry in sampleEntries]
  # Collect the finite intersection-over-union values of the whole split.
  allIoUValues = [float(entry["Metrics"].get("IoU", 0.0)) for entry in sampleEntries]
  # Initialize the finite boundary F1 collector of the split.
  boundaryValues = []
  # Iterate over every sample entry of the split.
  for entry in sampleEntries:
    # Resolve the boundary F1 value of the current entry.
    boundaryValue = float(entry["Metrics"].get("BoundaryF1", float("nan")))
    # Keep the finite boundary F1 values only.
    if (np.isfinite(boundaryValue)):
      # Append the finite boundary F1 value to the collector.
      boundaryValues.append(boundaryValue)
  # Compute the mean Dice of the split.
  meanDice = float(np.mean(allDiceValues)) if (len(allDiceValues) > 0) else 0.0
  # Compute the median Dice of the split.
  medianDice = float(np.median(allDiceValues)) if (len(allDiceValues) > 0) else 0.0
  # Compute the standard deviation of the split Dice.
  stdDice = float(np.std(allDiceValues)) if (len(allDiceValues) > 0) else 0.0
  # Compute the mean intersection-over-union of the split.
  meanIoU = float(np.mean(allIoUValues)) if (len(allIoUValues) > 0) else 0.0
  # Compute the mean boundary F1 of the split.
  meanBoundaryF1 = float(np.mean(boundaryValues)) if (len(boundaryValues) > 0) else float("nan")
  # Resolve the best sample entry of the split.
  bestSplitEntry = max(sampleEntries, key=ExtractDice)
  # Resolve the worst sample entry of the split.
  worstSplitEntry = min(sampleEntries, key=ExtractDice)
  # Resolve the sample name of the best split sample.
  bestSplitName = bestSplitEntry["SampleName"]
  # Resolve the sample name of the worst split sample.
  worstSplitName = worstSplitEntry["SampleName"]
  # Resolve the Dice value of the best split sample.
  bestSplitDice = ExtractDice(bestSplitEntry)
  # Resolve the Dice value of the worst split sample.
  worstSplitDice = ExtractDice(worstSplitEntry)
  # Compose the artifact line of the gallery export.
  galleryArtifactText = f"InterpretationGallery.png + InterpretationGallery.pdf ({len(galleryEntries)} ranked rows)" if (
    exportGallery) else "gallery skipped (Interpretation.ExportGallery is false)"
  # Initialize the line collector of the report.
  textLines = []
  # Compose the separator string of the report banners.
  separator = "=" * 60
  # Append the report header block.
  textLines.append("ADVANCED INTERPRETATION ON DATASET SUMMARY")
  # Append the separator line under the header.
  textLines.append(separator)
  # Append the empty spacing line of the header block.
  textLines.append("")
  # Append the reference resolution block of the report.
  textLines.append(f"Reference experiment: {experimentName}")
  # Append the seed run name of the report.
  textLines.append(f"Seed run: {runName}")
  # Append the analyzed split and its sample count.
  textLines.append(f"Split analyzed: {splitPrefix} ({sampleCount} samples)")
  # Append the resolved checkpoint path.
  textLines.append(f"Checkpoint: {checkpointPath}")
  # Append the rebuilt model description.
  textLines.append(f"Model architecture: {modelDescription}")
  # Append the resolved task mode and class configuration.
  textLines.append(f"Task mode: {taskMode} | Classes: {classNamesText} | Labels: {classLabelsText}")
  # Append the empty spacing line after the reference block.
  textLines.append("")
  # Append the exported artifact line of the report.
  textLines.append(
    f"Exported artifacts: {galleryArtifactText}, BestVsWorstContrast.png ({len(worstEntries)} worst and {len(bestEntries)} best samples), DiceDistribution.png (Dice histogram of the whole split).")
  # Append the empty spacing line after the artifact block.
  textLines.append("")
  # Append the split performance header of the report.
  textLines.append("Split performance:")
  # Append the Dice statistics line of the split.
  textLines.append(f"- Mean Dice: {meanDice:.4f} | Median Dice: {medianDice:.4f} | Std Dice: {stdDice:.4f}")
  # Append the intersection-over-union and boundary statistics line.
  textLines.append(f"- Mean IoU: {meanIoU:.4f} | Mean BoundaryF1: {meanBoundaryF1:.4f}")
  # Append the best and worst sample line of the split.
  textLines.append(
    f"- Best sample: {bestSplitName} (Dice: {bestSplitDice:.4f}) | Worst sample: {worstSplitName} (Dice: {worstSplitDice:.4f})")
  # Append the empty spacing line after the performance block.
  textLines.append("")
  # Append the gallery ranking header of the report.
  textLines.append(f"Gallery ranking (ascending Dice, failures first, {len(galleryEntries)} exported rows):")
  # Iterate over every exported gallery row.
  for rankIdx, entry in enumerate(galleryEntries):
    # Extract the sample name of the current row.
    sampleName = entry["SampleName"]
    # Extract the finite Dice value of the current row.
    diceValue = ExtractDice(entry)
    # Extract the intersection-over-union value of the current row.
    iouValue = float(entry["Metrics"].get("IoU", 0.0))
    # Extract the boundary F1 value of the current row.
    boundaryF1Value = float(entry["Metrics"].get("BoundaryF1", 0.0))
    # Append the ranking line of the current row.
    textLines.append(
      f"{rankIdx + 1}. {sampleName} | Dice: {diceValue:.4f} | IoU: {iouValue:.4f} | BoundaryF1: {boundaryF1Value:.4f}")
  # Append the empty spacing line after the ranking block.
  textLines.append("")
  # Append the failure pattern header of the report.
  textLines.append(f"Failure pattern analysis ({len(worstEntries)} worst samples):")
  # Initialize the worst sample report list of the failure block.
  worstReports = []
  # Iterate over every worst sample entry.
  for entry in worstEntries:
    # Compute the error pixel budget of the current worst sample.
    fpPixels, fnPixels, fpShare, dominantType = ComputeErrorBudget(entry["PredMap"], entry["GtMap"], classLabels)
    # Assemble the report tuple of the current worst sample.
    worstReports.append((entry, fpPixels, fnPixels, fpShare, dominantType))
    # Extract the sample name of the current worst sample.
    sampleName = entry["SampleName"]
    # Extract the finite Dice value of the current worst sample.
    diceValue = ExtractDice(entry)
    # Append the failure line of the current worst sample.
    textLines.append(
      f"- {sampleName} | Dice: {diceValue:.4f} | FP pixels: {fpPixels} | FN pixels: {fnPixels} | FP share: {fpShare:.3f} | Dominant error type: {dominantType}")
  # Append the empty spacing line after the failure block.
  textLines.append("")
  # Append the findings header of the report.
  textLines.append("Findings:")
  # Append the gallery policy finding of the report.
  textLines.append(
    f"The gallery ranks the exported samples by ascending Dice so the failure cases appear first; the worst sample of the split is {worstSplitName} with a Dice of {worstSplitDice:.4f}.")
  # Count the false-positive dominant samples among the worst group.
  fpDominantCount = sum(
    1 for _, _, _, _, dominantType in worstReports if (dominantType == "false-positive dominant (over-segmentation)"))
  # Count the false-negative dominant samples among the worst group.
  fnDominantCount = sum(
    1 for _, _, _, _, dominantType in worstReports if (dominantType == "false-negative dominant (under-segmentation)"))
  # Resolve the overall failure mode text of the worst group.
  if (fpDominantCount > fnDominantCount):
    # Name over-segmentation as the dominant failure mode.
    overallModeText = "over-segmentation"
  elif (fnDominantCount > fpDominantCount):
    # Name under-segmentation as the dominant failure mode.
    overallModeText = "under-segmentation"
  else:
    # Name the mixed pattern as the dominant failure mode.
    overallModeText = "a mixed over- and under-segmentation pattern"
  # Append the failure mode finding of the report.
  textLines.append(
    f"Across the {len(worstReports)} worst samples, {fpDominantCount} are false-positive dominant (over-segmentation) and {fnDominantCount} are false-negative dominant (under-segmentation); the dominant failure mode of this split is {overallModeText}.")
  # Append the distribution finding of the report.
  textLines.append(
    f"The split Dice distribution has a mean of {meanDice:.4f} and a median of {medianDice:.4f}; the samples exported to the gallery are highlighted in DiceDistribution.png and cover the lowest-Dice tail of the split.")
  # Append the small-split note when the contrast groups overlap by construction.
  if (sampleCount < 6):
    # Explain the deduplication of the contrast groups on small splits.
    textLines.append(
      f"The split carries fewer than six samples, so the best group of the contrast sheet excludes the samples already shown in the worst group ({len(bestEntries)} best sample(s) exported).")
  # Append the panel legend note of the report.
  textLines.append(
    "Every panel row shows the original image, the color-coded ground-truth mask, the color-coded prediction (both rendered with the fixed Phase1 palette), the blended overlay, and the error map where green marks true positives, red marks false positives, and blue marks false negatives.")
  # Join the report lines and return the text.
  return "\n".join(textLines) + "\n"


# Run the per-seed dataset-wide interpretation exports of the reference run.
def ProcessSeedRun(runDir, config, splitPrefix, interpretationConfig, device, overlayAlpha, experimentName):
  '''
  Run the per-seed dataset-wide interpretation exports of the reference run.
  '''
  # Compose the separator string of the console banners.
  bannerSeparator = "=" * 60
  # Print the opening banner of the seed run.
  fprint(f"\n{bannerSeparator}")
  # Report the seed run being processed.
  fprint(f"Phase3B dataset interpretation | Experiment: {experimentName} | Seed run: {runDir.name}")
  # Print the closing banner line of the seed header.
  fprint(f"{bannerSeparator}\n")
  # Load the recorded effective configuration of the seed run.
  runConfig = LoadRunConfiguration(runDir)
  # Load the split evaluation metadata of the seed run.
  splitMetrics = LoadSplitMetadata(runDir, splitPrefix)
  # Extract the segmentation task mode of the split.
  taskMode = str(splitMetrics.get("TaskMode", "binary"))
  # Extract the ordered class label list of the split.
  classLabels = [int(v) for v in splitMetrics.get("ClassLabels", [])]
  # Extract the ordered class name list of the split.
  classNames = [str(v) for v in splitMetrics.get("ClassNames", [])]
  # Raise an explicit error when no positive class label is recorded.
  if (len(classLabels) == 0):
    # Fail loudly because the rendering helpers need the positive class labels.
    raise ValueError(f"The split evaluation metrics of {runDir.name} carry no positive class label.")
  # Extract the model architecture name of the recorded run.
  modelName = str(runConfig.get("ModelName", "")).strip()
  # Raise an explicit error when the model name is not recorded.
  if (modelName == ""):
    # Fail loudly because the architecture cannot be rebuilt without the name.
    raise ValueError(f"The ModelName key is missing from the ConfigUsed.yaml of {runDir.name}.")
  # Extract the architecture hyperparameters with the Phase1 defaults.
  baseChannels = int(runConfig.get("BaseChannels", 64))
  # Extract the encoder depth of the recorded architecture.
  depth = int(runConfig.get("Depth", 4))
  # Extract the upsampling mode of the recorded architecture.
  upMode = str(runConfig.get("UpMode", "transpose"))
  # Extract the normalization layer of the recorded architecture.
  norm = str(runConfig.get("Norm", "batch"))
  # Extract the dropout rate of the recorded architecture.
  dropout = float(runConfig.get("Dropout", 0.0))
  # Extract the input channel count of the recorded run.
  inputChannels = int(runConfig.get("InputChannels", 3))
  # Extract the model input image size of the recorded run.
  imageSize = int(runConfig.get("ImageSize", 256))
  # Extract the model output channel count recorded by the split evaluation.
  recordedNumClasses = splitMetrics.get("NumClasses", None)
  # Extract the configured class count of the recorded run.
  configuredNumClasses = runConfig.get("NumClasses", None)
  # Resolve the model output channel count preferring the recorded head of the checkpoint.
  if ((recordedNumClasses is not None) and (int(recordedNumClasses) > 0)):
    # Use the model channel count recorded by the split evaluation metadata.
    numClasses = int(recordedNumClasses)
  elif ((configuredNumClasses is not None) and (int(configuredNumClasses) > 0)):
    # Fall back to the configured class count of the recorded run.
    numClasses = int(configuredNumClasses)
  else:
    # Derive the channel count from the task mode when nothing is recorded.
    numClasses = 1 if (taskMode == "binary") else (len(classLabels) + 1)
  # Report the rebuilt architecture configuration.
  fprint(
    f"Rebuilding model: {modelName} | InputChannels: {inputChannels} | NumClasses: {numClasses} | BaseChannels: {baseChannels} | Depth: {depth} | UpMode: {upMode} | Norm: {norm} | Dropout: {dropout}")
  # Resolve the dataset root that carries the requested split folder.
  dataDir = ResolveAnalysisDataDir(runConfig, config, splitPrefix.lower())
  # Report the resolved dataset root of the analysis.
  fprint(f"Analysis dataset root: {dataDir} | Split folder: {splitPrefix.lower()}")
  # Discover the aligned image and mask file lists of the split.
  imageFiles, maskFiles = DiscoverSegmentationPairs(str(Path(dataDir) / splitPrefix.lower()))
  # Raise an explicit error when the split carries no image/mask pair.
  if (len(imageFiles) == 0):
    # Fail loudly because the dataset interpretation needs split samples.
    raise ValueError(f"No image/mask pairs discovered in the {splitPrefix} split folder of {dataDir}.")
  # Build the split dataset without the paired augmentation.
  dataset = SegmentationImageMaskDataset(imageFiles, maskFiles, imageSize, inputChannels)
  # Build the ordered split loader of the inference pass.
  dataLoader = torch.utils.data.DataLoader(dataset, batch_size=int(runConfig.get("BatchSize", 16)), shuffle=False,
                                           num_workers=0, pin_memory=False, drop_last=False)
  # Resolve the checkpoint path of the seed run.
  checkpointPath = ResolveCheckpointPath(config, runDir)
  # Rebuild the segmentation architecture from the recorded configuration.
  model = BuildSegmentationModel(modelName, inputChannels=inputChannels, numClasses=numClasses,
                                 baseChannels=baseChannels, depth=depth, upMode=upMode, norm=norm, dropout=dropout)
  # Load the best checkpoint weights into the rebuilt architecture.
  model = LoadModel(model, filename=str(checkpointPath), device=device)
  # Raise an explicit error when the checkpoint could not be loaded.
  if (model is None):
    # Fail loudly with the missing checkpoint path.
    raise FileNotFoundError(f"Checkpoint could not be loaded from {checkpointPath}.")
  # Move the model to the target device.
  model = model.to(device)
  # Switch the model to evaluation mode.
  model.eval()
  # Resolve the output folder of the dataset interpretation exports.
  outputDir = Path(runDir) / "InterpretationOnDataset"
  # Create the output folder of the dataset interpretation exports.
  outputDir.mkdir(parents=True, exist_ok=True)
  # Write the color legend text file of the dataset interpretation folder.
  WriteColorLegendFile(outputDir, classNames, classLabels, overlayAlpha)
  # Report the output folder of the seed run.
  fprint(f"Interpretation output folder: {outputDir}")
  # Resolve the sample cap of the interpretation section.
  maxSamples = interpretationConfig.get("MaxSamples", 20)
  # Resolve the gallery export flag of the interpretation section.
  exportGallery = bool(interpretationConfig.get("ExportGallery", True))
  # Resolve the figure resolution of the interpretation section.
  dpi = int(interpretationConfig.get("Dpi", 720))
  # Run the inference pass and collect the per-sample entries of the split.
  sampleEntries = CollectDatasetPredictions(model, dataLoader, classLabels, taskMode, device)
  # Raise an explicit error when the split carried no sample.
  if (len(sampleEntries) == 0):
    # Fail loudly because the dataset interpretation needs at least one sample.
    raise ValueError(f"The {splitPrefix} split of {dataDir} carried no evaluable sample.")
  # Rank the samples by ascending Dice so the failure cases appear first.
  rankedEntries = sorted(sampleEntries, key=ExtractDice)
  # Resolve the exported gallery rows bounded by the sample cap.
  galleryEntries = rankedEntries if (maxSamples is None) else rankedEntries[:int(maxSamples)]
  # Select the three worst samples of the ascending ranking.
  worstEntries = rankedEntries[:3]
  # Collect the sample names of the worst group.
  worstNames = {entry["SampleName"] for entry in worstEntries}
  # Select the three best samples excluding the worst group members.
  bestEntries = [entry for entry in reversed(rankedEntries) if (entry["SampleName"] not in worstNames)][:3]
  # Export the ranked interpretation gallery when the section requests it.
  if (exportGallery):
    # Export the gallery as the PNG and PDF figures.
    ExportInterpretationGallery(galleryEntries, outputDir, classLabels, overlayAlpha, dpi, experimentName, runDir.name,
                                splitPrefix)
  # Export the best vs worst contrast sheet of the split.
  ExportBestVsWorstContrast(worstEntries, bestEntries, outputDir, classLabels, overlayAlpha, dpi, experimentName,
                            runDir.name, splitPrefix)
  # Export the Dice distribution histogram of the whole split.
  ExportDiceDistribution(sampleEntries, galleryEntries, outputDir, dpi, experimentName, runDir.name, splitPrefix)
  # Compose the model description of the interpretation report.
  modelDescription = f"{modelName} | BaseChannels: {baseChannels} | Depth: {depth} | UpMode: {upMode} | Norm: {norm} | Dropout: {dropout} | InputChannels: {inputChannels} | ImageSize: {imageSize} | NumClasses: {numClasses}"
  # Assemble the reference context of the interpretation report.
  contextInfo = {"ExperimentName": experimentName, "RunName": runDir.name, "SplitPrefix": splitPrefix,
                 "CheckpointPath": str(checkpointPath), "ModelDescription": modelDescription, "TaskMode": taskMode,
                 "ClassNamesText": ", ".join(classNames), "ClassLabelsText": str(classLabels),
                 "ClassLabels"   : classLabels, "ExportGallery": exportGallery}
  # Compose the plain-text interpretation report of the seed run.
  summaryText = BuildInterpretationText(contextInfo, sampleEntries, galleryEntries, worstEntries, bestEntries)
  # Resolve the interpretation text path of the seed run.
  textPath = outputDir / "Interpretation.txt"
  # Write the interpretation report next to the exported figures.
  with open(textPath, "w") as textFile:
    # Write the composed report into the text file.
    textFile.write(summaryText)
  # Report the exported interpretation report.
  fprint(f"Interpretation report saved to {textPath}")
  # Assemble the seed run summary of the console report.
  runSummary = {"SeedRun"       : runDir.name, "OutputDir": str(outputDir), "NumSamples": len(sampleEntries),
                "NumGalleryRows": len(galleryEntries), "InterpretationText": str(textPath)}
  # Return the seed run summary to the main loop.
  return runSummary


# Execute the dataset-wide interpretation exports of the reference experiment.
if (__name__ == "__main__"):
  # Apply the publication-quality matplotlib defaults.
  UpdateMatplotlibSettings()

  # Report the phase start banner.
  fprint("Starting Advanced Interpretation On Dataset Phase (Phase3B)...")
  # Initialize the argument parser for the command-line interface.
  parser = argparse.ArgumentParser(description="U-Net Family Advanced Interpretation On Dataset")
  # Add the configuration file argument of the phase.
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
  # Report the directory holding the experiment grid.
  fprint("Getting the results from:", baseOutputDir)
  # Resolve the capitalized split prefix of the analysis.
  splitPrefix = str(config.get("TargetSplit", "test")).strip().lower().capitalize()
  # Report the split selected for the analysis.
  fprint(f"Using split \"{splitPrefix}\" for the dataset interpretation.")
  # Extract the configured analysis metric of the reference resolution.
  statMetric = config.get("StatMetric", "Dice")
  # Extract the interpretation section with its documented defaults.
  interpretationConfig = config.get("Interpretation", {}) or {}
  # Extract the overlay blend opacity of the interpretation panels.
  overlayAlpha = float(config.get("OverlayAlpha", 0.45))
  # Resolve the computation device from the configured preference.
  devicePref = config.get("Device", "auto")
  # Resolve the effective computation device of the inference passes.
  if (devicePref == "auto"):
    # Use CUDA when available and fall back to the CPU.
    device = "cuda" if (torch.cuda.is_available()) else "cpu"
  else:
    # Use the explicitly configured device.
    device = devicePref
  # Report the resolved computation device.
  fprint(f"Using device: {device}.")
  # Resolve the reference experiment from the aggregated raw results.
  bestRecord, experimentDir = ResolveReferenceExperiment(baseOutputDir, splitPrefix, statMetric)
  # Collect the seed run folders of the reference experiment.
  seedDirs = sorted([d for d in experimentDir.iterdir() if (d.is_dir() and d.name.startswith("Seed-"))])
  # Raise an explicit error when the experiment carries no seed run folder.
  if (len(seedDirs) == 0):
    # Fail loudly listing the entries found inside the experiment folder.
    foundEntries = sorted([d.name for d in experimentDir.iterdir()])
    # Raise the explicit error with the found entries.
    raise FileNotFoundError(f"No Seed-* folders found inside {experimentDir}. Found entries: {foundEntries}.")
  # Report the seed runs selected for the dataset interpretation.
  fprint(f"Processing {len(seedDirs)} seed run(s): {[d.name for d in seedDirs]}")
  # Initialize the successful run summary list of the phase.
  runSummaries = []
  # Initialize the failed seed run counter of the phase.
  failedRuns = 0
  # Iterate over every seed run folder of the reference experiment.
  for seedDir in seedDirs:
    # Wrap the seed run processing in the continuation guard.
    try:
      # Run the per-seed dataset interpretation exports of the reference run.
      runSummary = ProcessSeedRun(seedDir, config, splitPrefix, interpretationConfig, device, overlayAlpha,
                                  experimentDir.name)
      # Collect the successful run summary.
      runSummaries.append(runSummary)
    # Catch every exception of the seed run processing.
    except Exception as runError:
      # Report the failed seed run.
      fprint(f"ERROR in seed run {seedDir.name}: {runError}")
      # Print the full traceback of the failure.
      traceback.print_exc()
      # Report the continuation to the next seed run.
      fprint("Continuing to the next seed run...")
      # Advance the failed seed run counter.
      failedRuns += 1
  # Raise an explicit error when every seed run failed.
  if (failedRuns == len(seedDirs)):
    # Fail loudly because the phase produced no artifact.
    raise RuntimeError(f"Every seed run of {experimentDir.name} failed during the dataset interpretation exports.")
  # Print the final completion banner of the phase.
  fprint("\n" + "=" * 60)
  # Report the completed dataset interpretation exports.
  fprint(
    f"Phase3B completed: {len(runSummaries)} of {len(seedDirs)} seed run(s) exported their dataset interpretation artifacts.")
  # Iterate over every successful run summary.
  for runSummary in runSummaries:
    # Extract the seed run name of the current summary.
    seedRunName = runSummary["SeedRun"]
    # Extract the gallery row count of the current summary.
    galleryRowCount = runSummary["NumGalleryRows"]
    # Extract the evaluated sample count of the current summary.
    evaluatedSampleCount = runSummary["NumSamples"]
    # Extract the artifact folder of the current summary.
    artifactFolder = runSummary["OutputDir"]
    # Report the artifact folder of the current seed run.
    fprint(
      f"  {seedRunName}: {galleryRowCount} gallery row(s) over {evaluatedSampleCount} sample(s) -> {artifactFolder}")
  # Print the closing separator of the completion banner.
  fprint("=" * 60)

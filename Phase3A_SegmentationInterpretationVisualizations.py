import argparse  # Import the argparse module for the command-line interface.
import csv  # Import the csv module for writing the interpretation summary table.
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
from PIL import Image  # Import the Image module for the raw label map exports.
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


# Save one raw label map as the class-index PNG of the Masks folder.
def SaveLabelMapPng(labelMap, filePath):
  '''
  Save one raw label map as a class-index PNG file.
  '''
  # Resolve the maximum label value of the map.
  maxValue = int(labelMap.max()) if (labelMap.size > 0) else 0
  # Save the map as the eight-bit index image when the label range fits.
  if (maxValue < 256):
    # Save the label map through the eight-bit PNG convention.
    Image.fromarray(labelMap.astype(np.uint8)).save(filePath)
  else:
    # Save the wide label map through the thirty-two-bit PNG convention.
    Image.fromarray(labelMap.astype(np.int32), mode="I").save(filePath)


# Export the five-panel interpretation sheet of one sample.
def ExportSampleSheet(entry, sheetsDir, classLabels, overlayAlpha, dpi):
  '''
  Export the five-panel interpretation sheet of one sample.
  '''
  # Resolve the sample name of the sheet.
  sampleName = entry["SampleName"]
  # Resolve the predicted label map of the sample.
  predMap = entry["PredMap"]
  # Resolve the ground-truth label map of the sample.
  gtMap = entry["GtMap"]
  # Re-load the RGB display image of the sample at the model input size.
  displayImage, _ = LoadSegmentationPair(entry["ImagePath"], entry["MaskPath"], int(predMap.shape[0]), 3)
  # Render the color-coded ground-truth mask panel.
  gtColored = RenderColorCodedMask(gtMap, classLabels)
  # Render the color-coded predicted mask panel.
  predColored = RenderColorCodedMask(predMap, classLabels)
  # Render the blended overlay of the prediction on the source image.
  overlayArray = RenderSegmentationOverlay(displayImage, predMap, classLabels, alpha=overlayAlpha)
  # Render the color-coded error map of the pair.
  errorArray = RenderErrorMap(predMap, gtMap, classLabels)
  # Collect the panel arrays in the export order of the sheet.
  panelArrays = [displayImage, gtColored, predColored, overlayArray, errorArray]
  # Define the panel titles of the sheet.
  panelTitles = ["Original Image", "Ground Truth Mask", "Predicted Mask", "Overlay", "Error Map"]
  # Create the five-panel figure of the sheet.
  figure = plt.figure(figsize=(20.0, 4.6))
  # Iterate over every panel of the sheet.
  for panelIdx, panelArray in enumerate(panelArrays):
    # Add the subplot axes of the current panel.
    panelAxes = figure.add_subplot(1, len(panelArrays), panelIdx + 1)
    # Draw the panel array on the axes.
    panelAxes.imshow(panelArray)
    # Set the panel title of the current panel.
    panelAxes.set_title(panelTitles[panelIdx], fontsize=11, fontweight="bold")
    # Hide the axis decorations of the panel.
    panelAxes.axis("off")
  # Resolve the metric block of the sample.
  sampleMetrics = entry["Metrics"]
  # Extract the Dice value of the sample.
  diceValue = float(sampleMetrics.get("Dice", 0.0))
  # Extract the intersection-over-union value of the sample.
  iouValue = float(sampleMetrics.get("IoU", 0.0))
  # Extract the boundary F1 value of the sample.
  boundaryF1Value = float(sampleMetrics.get("BoundaryF1", 0.0))
  # Compose the sheet title with the sample name and its per-sample metrics.
  figure.suptitle(f"{sampleName} | Dice: {diceValue:.4f} | IoU: {iouValue:.4f} | BoundaryF1: {boundaryF1Value:.4f}",
                  fontsize=13, fontweight="bold")
  # Adjust the panel layout of the sheet.
  plt.tight_layout()
  # Resolve the output path of the sheet figure.
  sheetPath = Path(sheetsDir) / f"{sampleName}_Sheet.png"
  # Save the sheet figure at the configured resolution.
  plt.savefig(sheetPath, dpi=dpi, bbox_inches="tight")
  # Close the sheet figure.
  plt.close(figure)
  # Report the exported sheet path.
  fprint(f"Exported interpretation sheet: {sheetPath}")


# Write the per-sample interpretation summary CSV of one seed run.
def WriteSummaryCsv(sampleRecords, csvPath):
  '''
  Write the per-sample interpretation summary table of one seed run.
  '''
  # Define the header fields of the interpretation summary table.
  headerFields = ["SampleName", "Dice", "IoU", "Precision", "Recall", "F1", "BoundaryF1", "MeanForegroundProbability"]
  # Open the summary CSV file for writing.
  with open(csvPath, "w", newline="") as csvFile:
    # Create the CSV writer of the summary table.
    csvWriter = csv.writer(csvFile)
    # Write the header row of the summary table.
    csvWriter.writerow(headerFields)
    # Iterate over every per-sample record of the split.
    for record in sampleRecords:
      # Write the record row aligned with the header fields.
      csvWriter.writerow([record.get(field, "") for field in headerFields])
  # Report the exported summary table.
  fprint(f"Interpretation summary table saved to {csvPath}")


# Compose the plain-text interpretation report of one seed run.
def BuildInterpretationText(contextInfo, sampleRecords, exportedCount, maxSamples):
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
  # Extract the class labels text of the report.
  classLabelsText = contextInfo["ClassLabelsText"]
  # Resolve the sample count of the analyzed split.
  sampleCount = len(sampleRecords)
  # Collect the per-sample Dice values of the split.
  diceValues = np.array([float(record.get("Dice", 0.0)) for record in sampleRecords], dtype=np.float64)
  # Collect the per-sample intersection-over-union values of the split.
  iouValues = np.array([float(record.get("IoU", 0.0)) for record in sampleRecords], dtype=np.float64)
  # Initialize the finite boundary F1 collector of the split.
  boundaryValues = []
  # Iterate over every per-sample record of the split.
  for record in sampleRecords:
    # Resolve the boundary F1 value of the current record.
    boundaryValue = float(record.get("BoundaryF1", float("nan")))
    # Keep the finite boundary F1 values only.
    if (np.isfinite(boundaryValue)):
      # Append the finite boundary F1 value to the collector.
      boundaryValues.append(boundaryValue)
  # Compute the mean Dice of the split.
  meanDice = float(np.mean(diceValues)) if (diceValues.size > 0) else 0.0
  # Compute the median Dice of the split.
  medianDice = float(np.median(diceValues)) if (diceValues.size > 0) else 0.0
  # Compute the standard deviation of the split Dice.
  stdDice = float(np.std(diceValues)) if (diceValues.size > 0) else 0.0
  # Compute the mean intersection-over-union of the split.
  meanIoU = float(np.mean(iouValues)) if (iouValues.size > 0) else 0.0
  # Compute the mean boundary F1 of the split.
  meanBoundaryF1 = float(np.mean(boundaryValues)) if (len(boundaryValues) > 0) else float("nan")
  # Resolve the best sample record by the Dice value.
  bestRecord = max(sampleRecords, key=lambda record: float(record.get("Dice", 0.0)))
  # Resolve the worst sample record by the Dice value.
  worstRecord = min(sampleRecords, key=lambda record: float(record.get("Dice", 0.0)))
  # Extract the sample name of the best record.
  bestName = str(bestRecord.get("SampleName", ""))
  # Extract the Dice value of the best record.
  bestDice = float(bestRecord.get("Dice", 0.0))
  # Extract the sample name of the worst record.
  worstName = str(worstRecord.get("SampleName", ""))
  # Extract the Dice value of the worst record.
  worstDice = float(worstRecord.get("Dice", 0.0))
  # Resolve the export budget text of the report.
  maxSamplesText = "unlimited" if (maxSamples is None) else str(int(maxSamples))
  # Initialize the line collector of the report.
  textLines = []
  # Compose the separator string of the report banners.
  separator = "=" * 60
  # Append the report header block.
  textLines.append("SEGMENTATION INTERPRETATION VISUALIZATIONS SUMMARY")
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
  # Append the exported artifact block of the report.
  textLines.append(
    f"Exported interpretation sheets: {exportedCount} of {sampleCount} split samples (budget: {maxSamplesText}).")
  # Append the artifact folder notes of the report.
  textLines.append(
    "Per-sample sheets: Sheets/ | Raw label maps: Masks/ | Per-sample metrics: InterpretationSummary.csv.")
  # Append the empty spacing line after the artifact block.
  textLines.append("")
  # Append the split metric overview header of the report.
  textLines.append("Split metric overview (recomputed by this phase):")
  # Append the Dice statistics line of the split.
  textLines.append(f"- Mean Dice: {meanDice:.4f} | Median Dice: {medianDice:.4f} | Std Dice: {stdDice:.4f}")
  # Append the intersection-over-union and boundary statistics line.
  textLines.append(f"- Mean IoU: {meanIoU:.4f} | Mean BoundaryF1: {meanBoundaryF1:.4f}")
  # Append the best and worst sample line of the split.
  textLines.append(
    f"- Best sample: {bestName} (Dice: {bestDice:.4f}) | Worst sample: {worstName} (Dice: {worstDice:.4f})")
  # Append the empty spacing line after the metric block.
  textLines.append("")
  # Append the findings header of the report.
  textLines.append("Findings:")
  # Append the recomputation note of the phase.
  textLines.append(
    f"The reference model was rebuilt from ConfigUsed.yaml and BestModelCheckpoint.pth, and the full {splitPrefix} split was re-inferred to regenerate every artifact of this report.")
  # Append the export policy note of the phase.
  textLines.append(
    f"The exported sheets cover the first {exportedCount} sample(s) of the split in the loader order, bounded by the Interpretation.MaxSamples budget of {maxSamplesText}.")
  # Append the panel legend note of the phase.
  textLines.append(
    "Every sheet shows the original image, the color-coded ground-truth mask, the color-coded prediction (both rendered with the fixed Phase1 palette), the blended overlay, and the error map where green marks true positives, red marks false positives, and blue marks false negatives.")
  # Append the reading note of the summary table.
  textLines.append(
    "The per-sample Dice, IoU, precision, recall, F1, boundary F1, and mean foreground probability of every split sample are tabulated in InterpretationSummary.csv for the quantitative follow-up analyses.")
  # Join the report lines and return the text.
  return "\n".join(textLines) + "\n"


# Run the per-seed interpretation exports of the reference experiment.
def ProcessSeedRun(runDir, config, splitPrefix, interpretationConfig, device, overlayAlpha, experimentName):
  '''
  Run the per-seed interpretation exports of the reference experiment.
  '''
  # Compose the separator string of the console banners.
  bannerSeparator = "=" * 60
  # Print the opening banner of the seed run.
  fprint(f"\n{bannerSeparator}")
  # Report the seed run being processed.
  fprint(f"Phase3A interpretation exports | Experiment: {experimentName} | Seed run: {runDir.name}")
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
    # Fail loudly because the interpretation exports need split samples.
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
  # Resolve the output folder of the interpretation exports.
  outputDir = Path(runDir) / "InterpretationVisualizations"
  # Resolve the sheets subfolder of the per-sample figures.
  sheetsDir = outputDir / "Sheets"
  # Resolve the masks subfolder of the raw label maps.
  masksDir = outputDir / "Masks"
  # Create the output folder tree of the interpretation exports.
  sheetsDir.mkdir(parents=True, exist_ok=True)
  # Create the masks subfolder of the raw label maps.
  masksDir.mkdir(parents=True, exist_ok=True)
  # Write the color legend text file of the interpretation export folder.
  WriteColorLegendFile(outputDir, classNames, classLabels, overlayAlpha)
  # Report the output folder of the seed run.
  fprint(f"Interpretation output folder: {outputDir}")
  # Resolve the sample export budget of the interpretation section.
  maxSamples = interpretationConfig.get("MaxSamples", 20)
  # Resolve the figure resolution of the interpretation section.
  dpi = int(interpretationConfig.get("Dpi", 720))
  # Resolve the label storage dtype from the class label range.
  storageDtype = np.uint8 if (max(classLabels) < 256) else np.int64
  # Initialize the per-sample record list of the split.
  sampleRecords = []
  # Initialize the running sample index of the split.
  sampleIndex = 0
  # Initialize the exported sheet counter of the split.
  exportedCount = 0
  # Disable the gradient computation of the inference pass.
  with torch.no_grad():
    # Iterate over the split batches with a progress bar.
    for inputs, masks in tqdm(dataLoader, desc=f"Interpreting {splitPrefix}", leave=False):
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
        sampleName = Path(dataset.imageFiles[sampleIndex]).stem
        # Resolve the foreground probability summary of the current sample.
        if (taskMode == "binary"):
          # Take the sigmoid foreground channel of the binary head.
          meanForegroundProbability = float(probabilities[batchIdx, 1, :, :].mean())
        else:
          # Compute the mean probability of the predicted class per pixel.
          meanForegroundProbability = float(probabilities[batchIdx].max(axis=0).mean())
        # Assemble the per-sample record of the summary table.
        record = {"SampleName": sampleName, **sampleMetrics, "MeanForegroundProbability": meanForegroundProbability}
        # Append the per-sample record to the split table.
        sampleRecords.append(record)
        # Export the interpretation artifacts while the export budget lasts.
        if ((maxSamples is None) or (exportedCount < int(maxSamples))):
          # Assemble the export entry of the current sample.
          entry = {"SampleName": sampleName, "ImagePath": dataset.imageFiles[sampleIndex],
                   "MaskPath"  : dataset.maskFiles[sampleIndex], "PredMap": predMap.astype(storageDtype),
                   "GtMap"     : gtMap.astype(storageDtype), "Metrics": sampleMetrics}
          # Export the five-panel interpretation sheet of the sample.
          ExportSampleSheet(entry, sheetsDir, classLabels, overlayAlpha, dpi)
          # Save the color-coded predicted mask so the export reads at a glance.
          Image.fromarray(
            (RenderColorCodedMask(entry["PredMap"].astype(np.int64), classLabels) * 255.0).astype(np.uint8)).save(
            masksDir / f"{sampleName}_Prediction.png")
          # Save the color-coded ground-truth mask with the same palette.
          Image.fromarray(
            (RenderColorCodedMask(entry["GtMap"].astype(np.int64), classLabels) * 255.0).astype(np.uint8)).save(
            masksDir / f"{sampleName}_GroundTruth.png")
          # Save the raw predicted label map as the class-index PNG for programmatic use.
          SaveLabelMapPng(entry["PredMap"], masksDir / f"{sampleName}_PredictionIndex.png")
          # Save the raw ground-truth label map as the class-index PNG for programmatic use.
          SaveLabelMapPng(entry["GtMap"], masksDir / f"{sampleName}_GroundTruthIndex.png")
          # Advance the exported sheet counter.
          exportedCount += 1
        # Advance the running sample index of the split.
        sampleIndex += 1
  # Raise an explicit error when the split carried no sample.
  if (len(sampleRecords) == 0):
    # Fail loudly because the interpretation exports need at least one sample.
    raise ValueError(f"The {splitPrefix} split of {dataDir} carried no evaluable sample.")
  # Resolve the summary CSV path of the seed run.
  csvPath = outputDir / "InterpretationSummary.csv"
  # Write the per-sample interpretation summary table.
  WriteSummaryCsv(sampleRecords, csvPath)
  # Compose the model description of the interpretation report.
  modelDescription = f"{modelName} | BaseChannels: {baseChannels} | Depth: {depth} | UpMode: {upMode} | Norm: {norm} | Dropout: {dropout} | InputChannels: {inputChannels} | ImageSize: {imageSize} | NumClasses: {numClasses}"
  # Assemble the reference context of the interpretation report.
  contextInfo = {"ExperimentName": experimentName, "RunName": runDir.name, "SplitPrefix": splitPrefix,
                 "CheckpointPath": str(checkpointPath), "ModelDescription": modelDescription, "TaskMode": taskMode,
                 "ClassNamesText": ", ".join(classNames), "ClassLabelsText": str(classLabels)}
  # Compose the plain-text interpretation report of the seed run.
  summaryText = BuildInterpretationText(contextInfo, sampleRecords, exportedCount, maxSamples)
  # Resolve the interpretation text path of the seed run.
  textPath = outputDir / "Interpretation.txt"
  # Write the interpretation report next to the exported figures.
  with open(textPath, "w") as textFile:
    # Write the composed report into the text file.
    textFile.write(summaryText)
  # Report the exported interpretation report.
  fprint(f"Interpretation report saved to {textPath}")
  # Assemble the seed run summary of the console report.
  runSummary = {"SeedRun"          : runDir.name, "OutputDir": str(outputDir), "NumSamples": len(sampleRecords),
                "NumExportedSheets": exportedCount, "SummaryCsv": str(csvPath), "InterpretationText": str(textPath)}
  # Return the seed run summary to the main loop.
  return runSummary


# Execute the per-sample interpretation exports of the reference experiment.
if (__name__ == "__main__"):
  # Apply the publication-quality matplotlib defaults.
  UpdateMatplotlibSettings()

  # Report the phase start banner.
  fprint("Starting Segmentation Interpretation Visualizations Phase (Phase3A)...")
  # Initialize the argument parser for the command-line interface.
  parser = argparse.ArgumentParser(description="U-Net Family Segmentation Interpretation Visualizations")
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
  fprint(f"Using split \"{splitPrefix}\" for the interpretation exports.")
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
  # Report the seed runs selected for the interpretation exports.
  fprint(f"Processing {len(seedDirs)} seed run(s): {[d.name for d in seedDirs]}")
  # Initialize the successful run summary list of the phase.
  runSummaries = []
  # Initialize the failed seed run counter of the phase.
  failedRuns = 0
  # Iterate over every seed run folder of the reference experiment.
  for seedDir in seedDirs:
    # Wrap the seed run processing in the continuation guard.
    try:
      # Run the per-seed interpretation exports of the reference experiment.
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
    raise RuntimeError(f"Every seed run of {experimentDir.name} failed during the interpretation exports.")
  # Print the final completion banner of the phase.
  fprint("\n" + "=" * 60)
  # Report the completed interpretation exports.
  fprint(
    f"Phase3A completed: {len(runSummaries)} of {len(seedDirs)} seed run(s) exported their interpretation artifacts.")
  # Iterate over every successful run summary.
  for runSummary in runSummaries:
    # Extract the seed run name of the current summary.
    seedRunName = runSummary["SeedRun"]
    # Extract the exported sheet count of the current summary.
    exportedSheetCount = runSummary["NumExportedSheets"]
    # Extract the evaluated sample count of the current summary.
    evaluatedSampleCount = runSummary["NumSamples"]
    # Extract the artifact folder of the current summary.
    artifactFolder = runSummary["OutputDir"]
    # Report the artifact folder of the current seed run.
    fprint(f"  {seedRunName}: {exportedSheetCount} sheet(s) over {evaluatedSampleCount} sample(s) -> {artifactFolder}")
  # Print the closing separator of the completion banner.
  fprint("=" * 60)

# ===============================================================================
# ALT PHASE 1 - MODEL-ZOO INDIVIDUAL EXPERIMENTS OF THE U-NET FAMILY (TOP-K).
# ===============================================================================
# The alternative model-zoo study of the segmentation pipeline.
# Every U-Net variant of the configured list runs as its OWN complete experiment.
# All models share the identical protocol: the same data split and the same loaders.
# The protocol uses the first Optimizer entry and the first LossFunction entry.
# The protocol uses the shared seed (the first Seeds entry or ModelZoo.Seed).
# The protocol inherits every hyperparameter from the top-level configuration.
# No architecture plays the baseline role of another architecture.
# The shared data pipeline is built exactly once and its loaders are reused by every model.
# The worker shutdown of the shared pipeline happens once at the very end of the study.
# Each model owns its complete artifact bundle inside UNet-<ModelName>/.
# The bundle carries the Phase1 training artifacts: best checkpoint, resumable last checkpoint, and history.
# The bundle carries the full evaluation bundle of Phase1 EvaluateSegmentationModel for Test and Val.
# The bundle adds the probability-level extras of the study.
# The extras are the pixel reliability diagram with the pixel ECE.
# The extras are the per-class pixel precision-recall curves.
# The extras are the foreground score distribution histogram and the failed-samples table.
# The failed-samples table lists every Test sample whose Dice falls below 0.5.
# The extras are the bootstrap confidence interval of the selection metric.
# The bootstrap uses StatisticalValidation.BootstrapSamples capped at 2000 resamples for speed.
# The cap keeps every model interval cheap on the CPU while the seeded draw stays reproducible.
# Each model is wrapped in its own ResourceMonitor while ResourceMonitoring is enabled.
# The monitor phases record the training, the evaluation, and the probability export.
# WriteProfile persists the profile JSON plus the sampling CSV inside the model folder.
# The study then ranks the models by the mean selection metric.
# The study draws the ranking figure with the bootstrap confidence whiskers.
# The study exports the TopK members for the fusion study.
# The study-level artifacts are ModelZooRanking.csv, ModelZooRanking.png, TopKSelection.json, and ZooSummary.json.
# The study-level artifacts continue with Interpretation.txt and the shared MaskClassHistograms.png.
# Every model runs inside a continuation guard so one failing architecture never stops the study.
# The failure of a model is recorded under FailedModels of the study summary.

# Import the argparse module for the command-line interface.
import argparse  # Command-line interface of the study.
import copy  # Deep copies of the per-model configuration echoes.
import csv  # Reading and writing the ranking and prediction tables.
import gc  # Garbage collection between the individual experiments.
import json  # Serialization of the reports and summaries.
import numpy as np  # Numerical array operations of the study.
import torch  # Tensor computations and the quick latency probe.
import yaml  # Writing the per-model ConfigUsed.yaml echoes.
from datetime import datetime  # Timestamp of the study folder name.
from HMB.Initializations import SeedEverything  # Reproducibility of every run.
from HMB.LoggingHelper import fprint  # Console printing helper.
from HMB.PerformanceMetrics import (  # Metric and figure helpers of the HMB package.
  ComputeECE,
  ComputeECEPlotReliability,
  HistoryPlotter,
  PlotPRCCurve,
)
from HMB.PlotsHelper import UpdateMatplotlibSettings  # Publication matplotlib defaults.
from HMB.PyTorchHelper import (  # PyTorch training utilities of the HMB package.
  GetParamCount,
  LoadModel,
  MeasureLatency,
)
from HMB.ResourceMonitorHelper import ResourceMonitor  # Background resource monitor.
from HMB.SerializationHelper import NumpyEncoder, ReadProjectConfig  # Config and JSON helpers.
from HMB.StatisticalAnalysisHelper import BootstrapConfidenceInterval  # Bootstrap interval helper.
from matplotlib import pyplot as plt  # Plotting interface for the study figures.
from pathlib import Path  # Cross-platform filesystem paths.
from tqdm import tqdm  # Progress bars of the study loops.
from typing import Any, Dict, List, Tuple  # Typing constructs of the signatures.

# Import the frozen Phase1 engine pieces (zero duplicated training logic).
from Phase1_PyTorchUNetSegmentationPipeline import (  # The reusable engine helpers of the main pipeline.
  ComputePredictionFromLogits,
  CreateFitSegmentationModel,
  EvaluateSegmentationModel,
  PlotMaskClassHistograms,
  PyTorchSegmentationDataPipeline,
  ResolveModelName,
)

# Define the cap of the bootstrap resample count for the ranking intervals.
BOOTSTRAP_SAMPLE_CAP = 2000

# Define the floor of the bootstrap resample count required by the HMB helper.
BOOTSTRAP_SAMPLE_FLOOR = 100

# Define the pixel budget of the probability-level extras.
MAX_PIXEL_EXPORT = 200000

# Define the per-sample Dice threshold of the failed-samples table.
FAILURE_DICE_THRESHOLD = 0.5

# Map the selection metric names onto the per-sample columns of the prediction tables.
SELECTION_METRIC_COLUMNS = {"TestDice": "Dice", "TestIoU": "IoU", "TestF1": "F1", "TestPixelAccuracy": "PixelAccuracy"}


# Resolve the ordered list of the zoo architectures of the study.
def ResolveZooModels(config: Dict[str, Any], zooConfig: Dict[str, Any]) -> List[str]:
  '''
  Resolve the zoo model names from ModelZoo.Models or the shared ModelName list.
  '''

  # Collect the configured zoo override names without empty entries.
  configuredZoo = [str(name).strip() for name in (zooConfig.get("Models", None) or []) if (str(name).strip())]
  # Resolve the effective model list from the override or the main configuration.
  modelNames = configuredZoo if (configuredZoo) else config.get("ModelName", "UNet")
  # Normalize a single model name string into the list form.
  modelNames = [modelNames] if (isinstance(modelNames, str)) else list(modelNames)
  # Fail loudly when the resolution produced no architecture.
  if (len(modelNames) == 0):
    # Raise the actionable configuration error.
    raise ValueError("No zoo models resolved: set ModelName or ModelZoo.Models in the configuration.")
  # Validate every resolved name against the Phase1 architecture registry.
  validatedNames = []
  # Iterate over every resolved model name.
  for modelName in modelNames:
    # Validate the current name and append the resolved registry name.
    validatedNames.append(ResolveModelName(str(modelName).strip()))
  # Return the validated and de-duplicated architecture list preserving the order.
  return list(dict.fromkeys(validatedNames))


# Resolve one ModelZoo override key with the top-level configuration fallback.
def ResolveOverrideKey(zooConfig: Dict[str, Any], config: Dict[str, Any], key: str, default: Any) -> Any:
  '''
  Return the ModelZoo override of one key or the inherited top-level value.
  '''

  # Resolve the ModelZoo override value of the key.
  overrideValue = zooConfig.get(key, None)
  # Return the override when it is not null.
  if (overrideValue is not None):
    # Return the explicitly overridden value.
    return overrideValue
  # Return the inherited top-level configuration value with its default.
  return config.get(key, default)


# Resolve the shared training protocol applied identically to every zoo model.
def ResolveZooProtocol(config: Dict[str, Any], zooConfig: Dict[str, Any]) -> Dict[str, Any]:
  '''
  Assemble the shared-protocol dictionary of the study with CamelCase keys.

  Every hyperparameter inherits the top-level configuration exactly as the main
  pipeline reads it; the ModelZoo section overrides only the keys it sets.
  '''

  # Resolve the configured optimizer list in the list form.
  optimizers = config.get("Optimizer", "AdamW")
  # Normalize a single optimizer string into the list form.
  optimizers = [optimizers] if (isinstance(optimizers, str)) else list(optimizers)
  # Resolve the configured loss list in the list form.
  lossFunctions = config.get("LossFunction", "Dice")
  # Normalize a single loss name into the list form.
  lossFunctions = [lossFunctions] if (isinstance(lossFunctions, str)) else list(lossFunctions)
  # Resolve the dataset split settings of the optional section.
  dataSplitConfig = config.get("DataSplit", {}) or {}
  # Resolve the ModelZoo optimizer override.
  optimizerOverride = zooConfig.get("OptimizerName", None)
  # Resolve the first optimizer entry of the shared protocol when no override is set.
  sharedOptimizer = str(optimizerOverride) if (optimizerOverride is not None) else str(
    optimizers[0] if (optimizers) else "AdamW")
  # Resolve the ModelZoo loss override.
  lossOverride = zooConfig.get("LossFunction", None)
  # Resolve the first loss entry of the shared protocol when no override is set.
  sharedLoss = str(lossOverride) if (lossOverride is not None) else str(lossFunctions[0] if (lossFunctions) else "Dice")
  # Assemble the shared protocol dictionary.
  protocol = {
    "OptimizerName"         : sharedOptimizer,
    "LossFunction"          : sharedLoss,
    "NumEpochs"             : int(ResolveOverrideKey(zooConfig, config, "NumEpochs", 50)),
    "BatchSize"             : int(ResolveOverrideKey(zooConfig, config, "BatchSize", 16)),
    "ImageSize"             : int(ResolveOverrideKey(zooConfig, config, "ImageSize", 256)),
    "BaseChannels"          : int(ResolveOverrideKey(zooConfig, config, "BaseChannels", 64)),
    "LearningRate"          : float(ResolveOverrideKey(zooConfig, config, "LearningRate", 1e-4)),
    "Patience"              : int(ResolveOverrideKey(zooConfig, config, "Patience", 25)),
    "Scheduler"             : str(ResolveOverrideKey(zooConfig, config, "Scheduler", "None")),
    "Device"                : str(ResolveOverrideKey(zooConfig, config, "Device", "auto")),
    "WeightDecay"           : float(config.get("WeightDecay", 1e-4)),
    "UseAmp"                : bool(config.get("UseAmp", False)),
    "AccumulationSteps"     : int(config.get("AccumulationSteps", 1)),
    "UseEma"                : bool(config.get("UseEma", False)),
    "UseAugmentation"       : bool(config.get("UseAugmentation", True)),
    "GeometricProbability"  : float(config.get("GeometricProbability", 0.5)),
    "PhotometricProbability": float(config.get("PhotometricProbability", 0.3)),
    "MaxGradNorm"           : config.get("MaxGradNorm", None),
    "SaveEvery"             : config.get("SaveEvery", None),
    "ResumeFromCheckpoint"  : bool(config.get("ResumeFromCheckpoint", False)),
    "JudgeBy"               : str(config.get("JudgeBy", "val_dice")),
    "PosWeight"             : config.get("PosWeight", "Auto"),
    "MaxPredictionExports"  : config.get("MaxPredictionExports", 25),
    "OverlayAlpha"          : float(config.get("OverlayAlpha", 0.45)),
    "InputChannels"         : int(config.get("InputChannels", 3)),
    "NumClasses"            : config.get("NumClasses", None),
    "Depth"                 : int(config.get("Depth", 4)),
    "UpMode"                : str(config.get("UpMode", "transpose")),
    "Norm"                  : str(config.get("Norm", "batch")),
    "Dropout"               : float(config.get("Dropout", 0.0)),
    "NumWorkers"            : int(config.get("NumWorkers", 2)),
    "SplitRatio"            : tuple(dataSplitConfig.get("Ratio", [0.8, 0.1, 0.1])),
    "SplitSeed"             : int(dataSplitConfig.get("Seed", 1337)),
  }
  # Return the resolved shared protocol dictionary.
  return protocol


# Resolve the root folder receiving the zoo study folder.
def ResolveStudyResultsRoot(config: Dict[str, Any]) -> str:
  '''
  Resolve Project.ResultsRoot or the parent of the configured OutputDir.
  '''

  # Resolve the optional Project section of the configuration.
  projectConfig = config.get("Project", {}) or {}
  # Return the explicitly configured results root when present.
  if (projectConfig.get("ResultsRoot", None)):
    # Return the explicit root directory.
    return str(projectConfig["ResultsRoot"])
  # Derive the default root as the parent of the configured output directory.
  return str(Path(config.get("OutputDir", "Results")).parent)


# Create the timestamped study folder receiving every model experiment.
def CreateStudyFolder(resultsRoot: str) -> str:
  '''
  Create the UNet-ModelZoo_<YYYYMMDD>_<HHMMSS> study folder under the root.
  '''

  # Resolve the timestamp token of the study folder name.
  timestampToken = datetime.now().strftime("%Y%m%d_%H%M%S")
  # Resolve the study folder path from the root and the timestamp.
  studyFolder = Path(resultsRoot) / f"UNet-ModelZoo_{timestampToken}"
  # Create the study folder.
  studyFolder.mkdir(parents=True, exist_ok=True)
  # Return the created study folder path.
  return str(studyFolder)


# Stream one split and collect the per-pixel probability maps.
def CollectPixelProbabilities(model: torch.nn.Module, dataLoader: torch.utils.data.DataLoader, taskMode: str,
                              device: str) -> Tuple[np.ndarray, np.ndarray]:
  '''
  Run one deterministic inference pass and return the probabilities and masks.

  The pixel budget of the probability-level extras is applied during the
  collection so the memory of the extras never grows past the configured cap:
  once the accumulated pixel count exceeds the budget a seeded draw keeps the
  budget and the remaining batches extend the kept pool under the same cap.
  '''

  # Initialize the collected probability block list.
  probabilityBlocks = []
  # Initialize the collected ground-truth block list.
  groundTruthBlocks = []
  # Initialize the collected pixel counter.
  collectedPixels = 0
  # Initialize the seeded pixel subsampling generator.
  subsampleGenerator = np.random.RandomState(int(0))
  # Switch the model to evaluation mode.
  model.eval()
  # Disable the gradient computation of the collection pass.
  with torch.no_grad():
    # Stream the split batches with a progress bar.
    for inputs, masks in tqdm(dataLoader, desc="Collecting pixel probabilities", leave=False):
      # Move the input batch to the target device.
      inputs = inputs.to(device)
      # Forward the batch through the model.
      logits = model(inputs)
      # Convert the logits into the probability maps through Phase1.
      probabilities, _ = ComputePredictionFromLogits(logits, taskMode)
      # Reshape the probability block into the row-per-pixel layout.
      flatProbs = probabilities.transpose(0, 2, 3, 1).reshape(-1, probabilities.shape[1])
      # Flatten the ground-truth masks into the row-per-pixel vector.
      flatMasks = masks.numpy().reshape(-1)
      # Append the flattened probability block to the collector.
      probabilityBlocks.append(flatProbs.astype(np.float32))
      # Append the flattened ground-truth block to the collector.
      groundTruthBlocks.append(flatMasks.astype(np.int64))
      # Accumulate the collected pixel count.
      collectedPixels += int(flatProbs.shape[0])
      # Apply the pixel budget once the collected pool exceeds it.
      if (collectedPixels > MAX_PIXEL_EXPORT):
        # Concatenate the collected blocks into the current pool.
        pooledProbs = np.concatenate(probabilityBlocks, axis=0)
        # Concatenate the collected ground-truth blocks.
        pooledMasks = np.concatenate(groundTruthBlocks, axis=0)
        # Draw the budget indices from the current pool without replacement.
        keepIndices = np.sort(
          subsampleGenerator.choice(pooledProbs.shape[0], min(pooledProbs.shape[0], MAX_PIXEL_EXPORT), replace=False))
        # Keep the sampled probability rows under the budget.
        probabilityBlocks = [pooledProbs[keepIndices]]
        # Keep the sampled ground-truth rows under the budget.
        groundTruthBlocks = [pooledMasks[keepIndices]]
        # Reset the collected pixel counter to the kept budget size.
        collectedPixels = int(probabilityBlocks[0].shape[0])
  # Concatenate the final probability pool.
  pixelProbabilities = np.concatenate(probabilityBlocks, axis=0) if (probabilityBlocks) else np.zeros((0, 1),
                                                                                                      dtype=np.float32)
  # Concatenate the final ground-truth pool.
  pixelGroundTruth = np.concatenate(groundTruthBlocks, axis=0) if (groundTruthBlocks) else np.zeros((0,),
                                                                                                    dtype=np.int64)
  # Return the pixel probability matrix and the pixel label vector.
  return pixelProbabilities, pixelGroundTruth


# Export the probability-level extras of one finished zoo model.
def ExportProbabilityExtras(
  model: torch.nn.Module,
  dataLoader: torch.utils.data.DataLoader,
  classNames: List[str],
  taskMode: str,
  device: str,
  modelFolder: str,
  calibrationBins: int,
  dpi: int,
) -> Dict[str, Any]:
  '''
  Export the pixel reliability diagram, the pixel PR curves, and the score histogram.
  '''

  # Collect the per-pixel probabilities of the split.
  pixelProbabilities, pixelGroundTruth = CollectPixelProbabilities(model, dataLoader, taskMode, device)
  # Fail loudly when the split carried no pixel.
  if (pixelGroundTruth.shape[0] == 0):
    # Raise the explicit empty-split error.
    raise ValueError("The probability extras collected no pixel; the split loader is empty.")
  # Resolve the per-pixel confidences and predictions of the reliability diagram.
  confidences = pixelProbabilities.max(axis=1)
  # Resolve the per-pixel predicted labels.
  predictions = pixelProbabilities.argmax(axis=1)
  # Compute and save the pixel reliability diagram through the HMB helper.
  pixelEce, binAccuracies, binConfidences, binCounts = ComputeECEPlotReliability(
    confidences,
    predictions,
    pixelGroundTruth,
    nBins=calibrationBins,
    title="Pixel Reliability Diagram",
    display=False,
    save=True,
    fileName=str(Path(modelFolder) / "PixelReliabilityDiagram.png"),
    dpi=dpi,
    returnFig=False,
  )
  # Cross-check the diagram ECE with the standalone HMB ECE helper.
  standaloneEce = float(ComputeECE(pixelProbabilities, pixelGroundTruth, binCount=calibrationBins))
  # Write the reliability bin table next to the diagram.
  with open(Path(modelFolder) / "PixelReliabilityBins.csv", "w", newline="") as csvFile:
    # Create the CSV writer of the bin table.
    csvWriter = csv.writer(csvFile)
    # Write the header row of the bin table.
    csvWriter.writerow(["Bin", "BinConfidence", "BinAccuracy", "BinCount"])
    # Iterate over every confidence bin of the diagram.
    for binIdx in range(len(binAccuracies)):
      # Write the metric row of the current bin.
      csvWriter.writerow(
        [binIdx + 1, float(binConfidences[binIdx]), float(binAccuracies[binIdx]), int(binCounts[binIdx])])
  # Plot and save the per-class pixel precision-recall curves through the HMB helper.
  PlotPRCCurve(
    pixelGroundTruth,
    pixelProbabilities,
    classes=list(classNames),
    areProbabilities=True,
    title="Per-Class Pixel Precision-Recall Curves",
    figSize=(6.5, 6.5),
    display=False,
    save=True,
    fileName=str(Path(modelFolder) / "PixelPRCurves.png"),
    dpi=dpi,
    returnFig=False,
  )
  # Resolve the foreground score of every pixel (one minus the background probability).
  foregroundScores = 1.0 - pixelProbabilities[:, 0]
  # Resolve the histogram bin edges of the score distribution.
  histogramValues, histogramEdges = np.histogram(foregroundScores, bins=50, range=(0.0, 1.0))
  # Compute the bin centers of the score distribution.
  histogramCenters = 0.5 * (histogramEdges[:-1] + histogramEdges[1:])
  # Create the score distribution figure.
  plt.figure(figsize=(7.5, 5.5))
  # Draw the score distribution bars.
  plt.bar(histogramCenters, histogramValues, width=(histogramEdges[1] - histogramEdges[0]), color="#2a6f97",
          edgecolor="#014f86", alpha=0.85)
  # Mark the conventional 0.5 decision threshold.
  plt.axvline(0.5, color="#d62828", linestyle="--", linewidth=1.5, label="Threshold 0.5")
  # Set the x-axis label of the score distribution.
  plt.xlabel("Foreground Probability (1 - Background)", fontsize=12, fontweight="bold")
  # Set the y-axis label of the score distribution.
  plt.ylabel("Pixel Count", fontsize=12, fontweight="bold")
  # Set the figure title.
  plt.title("Foreground Score Distribution per Pixel", fontsize=13, fontweight="bold")
  # Add the threshold legend to the figure.
  plt.legend()
  # Add a light grid for readability.
  plt.grid(True, alpha=0.3)
  # Adjust the figure layout.
  plt.tight_layout()
  # Resolve the score distribution figure path.
  scoreFigurePath = str(Path(modelFolder) / "ScoreDistribution.png")
  # Save the score distribution figure.
  plt.savefig(scoreFigurePath, dpi=dpi, bbox_inches="tight")
  # Close the score distribution figure.
  plt.close()
  # Assemble the extras summary dictionary.
  extrasSummary = {
    "PixelCount"             : int(pixelGroundTruth.shape[0]),
    "PixelBudget"            : int(MAX_PIXEL_EXPORT),
    "PixelBudgetApplied"     : bool(pixelGroundTruth.shape[0] >= MAX_PIXEL_EXPORT),
    "PixelEce"               : float(pixelEce),
    "PixelEceStandalone"     : standaloneEce,
    "CalibrationBins"        : int(calibrationBins),
    "MeanForegroundScore"    : float(np.mean(foregroundScores)),
    "ForegroundPixelFraction": float(np.mean(pixelGroundTruth > 0)),
  }
  # Return the extras summary dictionary.
  return extrasSummary


# Read one numeric per-sample column of a detailed predictions table.
def ReadSampleMetricColumn(csvPath: Path, columnName: str) -> List[float]:
  '''
  Read one metric column of the per-sample detailed predictions CSV.
  '''

  # Fail loudly when the predictions table is missing.
  if (not csvPath.exists()):
    # Raise the explicit missing-table error.
    raise FileNotFoundError(f"The detailed predictions table is missing at {csvPath}.")
  # Initialize the value collector of the column.
  values = []
  # Read the predictions table row by row.
  with open(csvPath, "r", newline="") as csvFile:
    # Create the dictionary reader of the table.
    reader = csv.DictReader(csvFile)
    # Iterate over every per-sample row.
    for row in reader:
      # Parse the requested metric cell of the row.
      try:
        # Convert the metric cell into a floating-point value.
        values.append(float(row.get(columnName, "nan")))
      except (TypeError, ValueError):
        # Skip the rows whose metric cell is unreadable.
        continue
  # Return the collected metric values.
  return values


# Export the failed-samples table of one finished zoo model.
def ExportFailedSamplesTable(testCsvPath: Path, modelFolder: str, failureThreshold: float) -> Dict[str, Any]:
  '''
  Write the failed-samples table (per-sample Dice below the threshold).
  '''

  # Read the detailed predictions table of the Test split.
  with open(testCsvPath, "r", newline="") as csvFile:
    # Read every row of the table into the row list.
    rows = list(csv.reader(csvFile))
  # Resolve the header row of the table.
  headerRow = rows[0] if (rows) else []
  # Collect the failed rows whose Dice cell falls below the threshold.
  failedRows = []
  # Iterate over every data row of the table.
  for dataRow in rows[1:]:
    # Skip the malformed rows safely.
    if (len(dataRow) < len(headerRow)):
      # Continue to the next data row.
      continue
    # Parse the Dice cell of the current row.
    try:
      # Convert the Dice cell into a floating-point value.
      diceValue = float(dataRow[headerRow.index("Dice")])
    except (ValueError, IndexError):
      # Continue to the next row when the Dice cell is unreadable.
      continue
    # Keep the row when its Dice falls below the failure threshold.
    if (diceValue < failureThreshold):
      # Append the failed row to the collector.
      failedRows.append(dataRow)
  # Resolve the failed-samples table path.
  failedTablePath = Path(modelFolder) / "FailedSamples.csv"
  # Write the failed-samples table with the preserved columns.
  with open(failedTablePath, "w", newline="") as csvFile:
    # Create the CSV writer of the failed-samples table.
    csvWriter = csv.writer(csvFile)
    # Write the preserved header row.
    csvWriter.writerow(headerRow)
    # Write every failed sample row.
    csvWriter.writerows(failedRows)
  # Assemble the failed-samples summary dictionary.
  failedSummary = {
    "FailureThreshold": float(failureThreshold),
    "TotalSamples"    : int(len(rows) - 1),
    "FailedSamples"   : int(len(failedRows)),
    "TablePath"       : str(failedTablePath),
  }
  # Return the failed-samples summary dictionary.
  return failedSummary


# Bootstrap the confidence interval of the selection metric of one model.
def BootstrapSelectionMetric(sampleValues: List[float], requestedSamples: int, confidenceLevel: float, seed: int,
                             selectionMetric: str) -> Dict[str, Any]:
  '''
  Bootstrap the selection metric interval with the documented resample cap.

  The requested StatisticalValidation.BootstrapSamples count is capped at 2000
  resamples so every model interval stays cheap on the CPU while the seeded
  generator keeps the interval reproducible; the floor of 100 resamples
  satisfies the stability requirement of the HMB bootstrap helper.
  '''

  # Resolve the effective bootstrap resample count under the cap and the floor.
  effectiveSamples = max(BOOTSTRAP_SAMPLE_FLOOR, min(int(requestedSamples), BOOTSTRAP_SAMPLE_CAP))
  # Resolve the two-sided alpha of the requested confidence level.
  alpha = 1.0 - float(confidenceLevel)
  # Guard the degenerate empty-sample case without calling the HMB helper.
  if (len(sampleValues) == 0):
    # Return the zeroed degenerate interval dictionary.
    return {"SelectionMetric"          : selectionMetric, "Mean": 0.0, "CiLow": 0.0, "CiHigh": 0.0,
            "ConfidenceLevel"          : float(confidenceLevel), "BootstrapSamples": effectiveSamples,
            "BootstrapSamplesRequested": int(requestedSamples), "BootstrapSampleCap": BOOTSTRAP_SAMPLE_CAP,
            "Seed"                     : int(seed), "SampleCount": 0}
  # Run the seeded percentile bootstrap through the HMB statistical helper.
  bootstrapResult = BootstrapConfidenceInterval(sampleValues, statistic=None, nBoot=effectiveSamples, alpha=alpha,
                                                seed=seed)
  # Assemble the selection metric bootstrap dictionary.
  bootstrapSummary = {
    "SelectionMetric"          : selectionMetric,
    "Mean"                     : float(bootstrapResult["estimate"]),
    "CiLow"                    : float(bootstrapResult["low"]),
    "CiHigh"                   : float(bootstrapResult["high"]),
    "ConfidenceLevel"          : float(confidenceLevel),
    "BootstrapSamples"         : int(effectiveSamples),
    "BootstrapSamplesRequested": int(requestedSamples),
    "BootstrapSampleCap"       : BOOTSTRAP_SAMPLE_CAP,
    "Seed"                     : int(seed),
    "SampleCount"              : int(len(sampleValues)),
  }
  # Return the selection metric bootstrap dictionary.
  return bootstrapSummary


# Measure the quick forward latency of one finished zoo model.
def MeasureQuickLatency(model: torch.nn.Module, inputChannels: int, imageSize: int, device: str, runs: int = 10) -> \
  Tuple[float, float]:
  '''
  Measure the quick mean forward latency in milliseconds on the run device.
  '''

  # Resolve the torch device object of the measurement.
  torchDevice = torch.device(device)
  # Create the dummy input tensor of one single-sample batch.
  dummyInput = torch.zeros(1, inputChannels, imageSize, imageSize)
  # Guard the latency measurement behind a defensive try block.
  try:
    # Measure the latency through the HMB helper with the quick run count.
    meanMs, stdMs, _ = MeasureLatency(model, torchDevice, [dummyInput], runs=runs, warmup=3, useCudaEvents=False)
    # Return the mean and the standard deviation in milliseconds.
    return float(meanMs), float(stdMs)
  except Exception as latencyError:
    # Report the failed latency measurement and continue without it.
    fprint(f"The quick latency measurement failed ({latencyError}); the ranking column falls back to zero.")
    # Return the zeroed latency pair.
    return 0.0, 0.0


# Run one complete individual model experiment inside the zoo study.
def RunIndividualModelExperiment(
  config: Dict[str, Any],
  protocol: Dict[str, Any],
  modelName: str,
  modelFolder: str,
  zooSeed: int,
  pipeline: PyTorchSegmentationDataPipeline,
  effectiveDevice: str,
  dpi: int,
  statisticsConfig: Dict[str, Any],
  resourceMonitoringEnabled: bool,
) -> Dict[str, Any]:
  '''
  Train, evaluate, and annotate one zoo model under the identical shared protocol.
  '''

  # Report the individual experiment banner.
  fprint("=" * 60)
  # Report the starting individual experiment.
  fprint(
    f"Individual zoo experiment: {modelName} | seed {zooSeed} | optimizer {protocol['OptimizerName']} | loss {protocol['LossFunction']}")
  # Report the model folder of the experiment.
  fprint(f"Model folder: {modelFolder}")
  # Seed every random generator for the reproducible individual run.
  SeedEverything(zooSeed)
  # Empty the CUDA cache before the new experiment when a GPU is present.
  if (torch.cuda.is_available()):
    # Empty the CUDA allocator cache.
    torch.cuda.empty_cache()
  # Collect the unreachable garbage before the new experiment.
  gc.collect()
  # Allocate the per-model resource monitor writing into the model folder.
  resourceMonitor = None
  # Start the monitor when the branch is enabled.
  if (resourceMonitoringEnabled):
    # Construct the monitor writing the profile and the CSV log into the model folder.
    resourceMonitor = ResourceMonitor(str(modelFolder), config=(config.get("ResourceMonitoring", {}) or {}),
                                      logger=None, label=modelName)
    # Start the background sampling thread of the monitor.
    resourceMonitor.Start()
  # Mark the training phase for the resource monitor.
  if (resourceMonitor is not None):
    # Begin the named training phase.
    resourceMonitor.BeginPhase("Training")
  # Train the architecture through the Phase1 fitting engine with the shared loaders.
  trainedModel, history, trainConfigs = CreateFitSegmentationModel(
    trainLoader=pipeline.train,
    valLoader=pipeline.val,
    modelName=modelName,
    numClasses=int(pipeline.numClasses),
    taskMode=str(pipeline.taskMode),
    classLabels=list(pipeline.classLabels),
    numEpochs=protocol["NumEpochs"],
    learningRate=protocol["LearningRate"],
    device=effectiveDevice,
    outputDir=str(modelFolder),
    patience=protocol["Patience"],
    imageSize=protocol["ImageSize"],
    optimizerName=protocol["OptimizerName"],
    weightDecay=protocol["WeightDecay"],
    lossFunction=protocol["LossFunction"],
    schedulerName=protocol["Scheduler"],
    inputChannels=protocol["InputChannels"],
    baseChannels=protocol["BaseChannels"],
    depth=protocol["Depth"],
    upMode=protocol["UpMode"],
    norm=protocol["Norm"],
    dropout=protocol["Dropout"],
    useAmp=protocol["UseAmp"],
    accumulationSteps=protocol["AccumulationSteps"],
    useEma=protocol["UseEma"],
    maxGradNorm=protocol["MaxGradNorm"],
    saveEvery=protocol["SaveEvery"],
    resumeFromCheckpoint=protocol["ResumeFromCheckpoint"],
    judgeBy=protocol["JudgeBy"],
    posWeightConfig=protocol["PosWeight"],
    foregroundFraction=float(pipeline.foregroundFraction),
  )
  # Close the training phase for the resource monitor.
  if (resourceMonitor is not None):
    # End the named training phase.
    resourceMonitor.EndPhase("Training")
  # Save the training history JSON next to the checkpoint.
  with open(Path(modelFolder) / "TrainingHistory.json", "w") as historyFile:
    # Dump the history dictionary with the numpy-safe encoder.
    json.dump(history, historyFile, indent=4, cls=NumpyEncoder)
  # Plot and save the loss curves through the HMB history plotter.
  HistoryPlotter(
    history=history,
    title="Training History",
    metrics=("loss",),
    xLabel="Epochs",
    fontSize=14,
    save=True,
    savePath=str(Path(modelFolder) / "TrainingHistory.pdf"),
    dpi=dpi,
    display=False,
    figSize=(14, 5),
    returnFig=False,
    smooth=True,
  )
  # Plot and save the Dice curves through the HMB history plotter.
  HistoryPlotter(
    history=history,
    title="Segmentation Metric History",
    metrics=("dice",),
    xLabel="Epochs",
    fontSize=14,
    save=True,
    savePath=str(Path(modelFolder) / "TrainingHistoryDice.pdf"),
    dpi=dpi,
    display=False,
    figSize=(14, 5),
    returnFig=False,
    smooth=True,
  )
  # Close every figure left open by the history plotter calls.
  plt.close("all")
  # Reload the best checkpoint into the trained model for the evaluations.
  checkpointPath = str(Path(modelFolder) / "BestModelCheckpoint.pth")
  # Fail loudly when the training produced no best checkpoint.
  if (not Path(checkpointPath).exists()):
    # Raise the explicit missing-checkpoint error.
    raise FileNotFoundError(f"The training produced no best checkpoint at {checkpointPath}.")
  # Load the best checkpoint weights through the HMB loader.
  trainedModel = LoadModel(trainedModel, filename=checkpointPath, device=effectiveDevice)
  # Fail loudly when the HMB loader could not restore the weights.
  if (trainedModel is None):
    # Raise the explicit load failure error.
    raise RuntimeError(f"Loading the best checkpoint failed for {checkpointPath}.")
  # Mark the evaluation phase for the resource monitor.
  if (resourceMonitor is not None):
    # Begin the named evaluation phase.
    resourceMonitor.BeginPhase("Evaluation")
  # Run the full Test split evaluation with the Phase1 artifact bundle.
  testMetrics = EvaluateSegmentationModel(
    model=trainedModel,
    dataLoader=pipeline.test,
    outputDir=str(modelFolder),
    savePlots=True,
    classNames=list(pipeline.classNames),
    classLabels=list(pipeline.classLabels),
    taskMode=str(pipeline.taskMode),
    numClasses=int(pipeline.numClasses),
    prefix="Test",
    device=effectiveDevice,
    maxPredictionExports=protocol["MaxPredictionExports"],
    overlayAlpha=protocol["OverlayAlpha"],
    dpi=dpi,
  )
  # Run the full Val split evaluation with the Phase1 artifact bundle.
  valMetrics = EvaluateSegmentationModel(
    model=trainedModel,
    dataLoader=pipeline.val,
    outputDir=str(modelFolder),
    savePlots=True,
    classNames=list(pipeline.classNames),
    classLabels=list(pipeline.classLabels),
    taskMode=str(pipeline.taskMode),
    numClasses=int(pipeline.numClasses),
    prefix="Val",
    device=effectiveDevice,
    maxPredictionExports=protocol["MaxPredictionExports"],
    overlayAlpha=protocol["OverlayAlpha"],
    dpi=dpi,
  )
  # Close the evaluation phase for the resource monitor.
  if (resourceMonitor is not None):
    # End the named evaluation phase.
    resourceMonitor.EndPhase("Evaluation")
  # Mark the probability export phase for the resource monitor.
  if (resourceMonitor is not None):
    # Begin the named probability export phase.
    resourceMonitor.BeginPhase("ProbabilityExport")
  # Export the probability-level extras computed from the Test split.
  extrasSummary = ExportProbabilityExtras(
    trainedModel,
    pipeline.test,
    list(pipeline.classNames),
    str(pipeline.taskMode),
    effectiveDevice,
    str(modelFolder),
    int(statisticsConfig.get("CalibrationBins", 15)),
    dpi,
  )
  # Resolve the Test detailed predictions table path.
  testCsvPath = Path(modelFolder) / "Test" / "TestDetailedPredictions.csv"
  # Export the failed-samples table of the Test split.
  failedSummary = ExportFailedSamplesTable(testCsvPath, str(modelFolder), FAILURE_DICE_THRESHOLD)
  # Report the failed-samples summary line.
  fprint(
    f"{modelName}: {failedSummary['FailedSamples']} of {failedSummary['TotalSamples']} Test samples fall below Dice {FAILURE_DICE_THRESHOLD}.")
  # Close the probability export phase for the resource monitor.
  if (resourceMonitor is not None):
    # End the named probability export phase.
    resourceMonitor.EndPhase("ProbabilityExport")
  # Resolve the effective per-sample column of the selection metric.
  selectionColumn = SELECTION_METRIC_COLUMNS.get(str(statisticsConfig.get("SelectionMetricResolved", "TestDice")),
                                                 "Dice")
  # Read the per-sample selection metric values of the Test split.
  selectionValues = ReadSampleMetricColumn(testCsvPath, selectionColumn)
  # Bootstrap the selection metric interval with the capped resample count.
  bootstrapSummary = BootstrapSelectionMetric(
    selectionValues,
    int(statisticsConfig.get("BootstrapSamples", 10000)),
    float(statisticsConfig.get("ConfidenceLevel", 0.95)),
    int(statisticsConfig.get("BootstrapSeed", zooSeed)),
    str(statisticsConfig.get("SelectionMetricResolved", "TestDice")),
  )
  # Measure the quick forward latency of the finished model.
  latencyMeanMs, latencyStdMs = MeasureQuickLatency(trainedModel, protocol["InputChannels"], protocol["ImageSize"],
                                                    effectiveDevice, runs=10)
  # Resolve the trainable parameter count of the finished model.
  parameterCount = int(GetParamCount(trainedModel, restrictGrad=True, formatMillions=False))
  # Report the finished model summary line.
  fprint(
    f"{modelName}: Test MeanDice={testMetrics.get('MeanDice', 0.0):.4f} | Test MeanIoU={testMetrics.get('MeanIoU', 0.0):.4f} | params={parameterCount} | latency={latencyMeanMs:.2f} ms | pixel ECE={extrasSummary['PixelEce']:.4f}")
  # Stop the monitor and persist the integrated resource profile.
  resourceProfile = None
  # Finalize the monitor when the branch is enabled.
  if (resourceMonitor is not None):
    # Stop the background sampling thread.
    resourceMonitor.Stop()
    # Persist the profile JSON inside the model folder (WriteProfile is the only writer).
    resourceMonitor.WriteProfile()
    # Resolve the integrated profile dictionary for the run report.
    resourceProfile = resourceMonitor.BuildProfile()
  # Assemble the per-model run report dictionary.
  runReport = {
    "Model"             : modelName,
    "Seed"              : int(zooSeed),
    "ModelFolder"       : str(modelFolder),
    "CheckpointPath"    : checkpointPath,
    "ParameterCount"    : parameterCount,
    "LatencyMeanMs"     : latencyMeanMs,
    "LatencyStdMs"      : latencyStdMs,
    "TestMeanDice"      : float(testMetrics.get("MeanDice", 0.0)),
    "TestMeanIoU"       : float(testMetrics.get("MeanIoU", 0.0)),
    "TestMeanBoundaryF1": float(testMetrics.get("MeanBoundaryF1", float("nan"))),
    "ValMeanDice"       : float(valMetrics.get("MeanDice", 0.0)),
    "TestSampleCount"   : int(testMetrics.get("NumSamples", 0)),
    "SelectionBootstrap": bootstrapSummary,
    "ProbabilityExtras" : extrasSummary,
    "FailedSamples"     : failedSummary,
    "ResourceProfile"   : resourceProfile,
  }
  # Persist the complete per-model run report JSON.
  with open(Path(modelFolder) / "ZooRunReport.json", "w") as jsonFile:
    # Dump the run report with the numpy-safe encoder.
    json.dump(runReport, jsonFile, indent=4, cls=NumpyEncoder)
  # Assemble the per-model configuration echo.
  configEcho = copy.deepcopy(config)
  # Record the effective model name in the echo.
  configEcho["ModelName"] = modelName
  # Record the effective optimizer in the echo.
  configEcho["Optimizer"] = protocol["OptimizerName"]
  # Record the effective loss function in the echo.
  configEcho["LossFunction"] = protocol["LossFunction"]
  # Record the shared trial seed in the echo.
  configEcho["Seed"] = int(zooSeed)
  # Record the effective output directory in the echo.
  configEcho["OutputDir"] = str(modelFolder)
  # Record the effective epoch count in the echo.
  configEcho["NumEpochs"] = protocol["NumEpochs"]
  # Record the effective batch size in the echo.
  configEcho["BatchSize"] = protocol["BatchSize"]
  # Record the effective image size in the echo.
  configEcho["ImageSize"] = protocol["ImageSize"]
  # Record the effective base channel count in the echo.
  configEcho["BaseChannels"] = protocol["BaseChannels"]
  # Record the effective learning rate in the echo.
  configEcho["LearningRate"] = protocol["LearningRate"]
  # Record the effective device in the echo.
  configEcho["Device"] = protocol["Device"]
  # Persist the per-model configuration echo.
  with open(Path(modelFolder) / "ConfigUsed.yaml", "w") as yamlFile:
    # Dump the echo configuration into the YAML file.
    yaml.dump(configEcho, yamlFile)
  # Free the model and the caches before the next individual experiment.
  del trainedModel
  # Empty the CUDA cache after the individual experiment.
  if (torch.cuda.is_available()):
    # Empty the CUDA allocator cache.
    torch.cuda.empty_cache()
  # Collect the unreachable garbage after the individual experiment.
  gc.collect()
  # Return the per-model run report dictionary.
  return runReport


# Rank the finished zoo models and resolve the TopK members for the fusion study.
def BuildZooRanking(runReports: List[Dict[str, Any]], selectionMetric: str, topK: int) -> Tuple[
  List[Dict[str, Any]], List[str]]:
  '''
  Sort the finished models by the mean selection metric and pick the top members.
  '''

  # Allocate the ranking record list.
  rankingRecords = []
  # Iterate over every finished run report.
  for runReport in runReports:
    # Resolve the bootstrap block of the selection metric.
    bootstrapBlock = runReport.get("SelectionBootstrap", {})
    # Resolve the resource profile block of the model.
    resourceProfile = runReport.get("ResourceProfile") or {}
    # Assemble the flat ranking record with the documented columns.
    rankingRecords.append({
      "Rank"                : 0,
      "ModelName"           : runReport["Model"],
      "SelectionMetricMean" : float(bootstrapBlock.get("Mean", 0.0)),
      "BootstrapCiLow"      : float(bootstrapBlock.get("CiLow", 0.0)),
      "BootstrapCiHigh"     : float(bootstrapBlock.get("CiHigh", 0.0)),
      "MeanDice"            : float(runReport.get("TestMeanDice", 0.0)),
      "MeanIoU"             : float(runReport.get("TestMeanIoU", 0.0)),
      "MeanBoundaryF1"      : float(runReport.get("TestMeanBoundaryF1", float("nan"))),
      "Parameters"          : int(runReport.get("ParameterCount", 0)),
      "AvgLatencyMs"        : float(runReport.get("LatencyMeanMs", 0.0)),
      "ResourceEnergyJoules": float(resourceProfile.get("TotalEnergyJoules", 0.0)) if (resourceProfile) else 0.0,
    })
  # Sort the records by the mean selection metric in descending order.
  rankingRecords = sorted(rankingRecords, key=lambda record: record["SelectionMetricMean"], reverse=True)
  # Assign the one-based rank of every record.
  for rankIdx, rankingRecord in enumerate(rankingRecords, start=1):
    # Store the one-based rank of the current record.
    rankingRecord["Rank"] = int(rankIdx)
  # Resolve the TopK model names feeding the fusion study.
  topModelNames = [record["ModelName"] for record in rankingRecords[:max(int(topK), 0)]]
  # Return the ranking records and the TopK model names in order.
  return rankingRecords, topModelNames


# Write the ranking CSV of the study.
def WriteRankingCsv(rankingRecords: List[Dict[str, Any]], studyFolder: str) -> str:
  '''
  Write ModelZooRanking.csv with the documented CamelCase columns.
  '''

  # Resolve the ranking CSV path.
  rankingCsvPath = Path(studyFolder) / "ModelZooRanking.csv"
  # Write the ranking table with a header row.
  with open(rankingCsvPath, "w", newline="") as csvFile:
    # Create the CSV writer of the ranking table.
    csvWriter = csv.writer(csvFile)
    # Write the header row of the ranking table.
    csvWriter.writerow(
      ["Rank", "ModelName", "SelectionMetricMean", "BootstrapCiLow", "BootstrapCiHigh", "MeanDice", "MeanIoU",
       "MeanBoundaryF1", "Parameters", "AvgLatencyMs", "ResourceEnergyJoules"])
    # Iterate over every ranking record.
    for rankingRecord in rankingRecords:
      # Write the ranking row of the current model.
      csvWriter.writerow([
        rankingRecord["Rank"],
        rankingRecord["ModelName"],
        rankingRecord["SelectionMetricMean"],
        rankingRecord["BootstrapCiLow"],
        rankingRecord["BootstrapCiHigh"],
        rankingRecord["MeanDice"],
        rankingRecord["MeanIoU"],
        rankingRecord["MeanBoundaryF1"],
        rankingRecord["Parameters"],
        rankingRecord["AvgLatencyMs"],
        rankingRecord["ResourceEnergyJoules"],
      ])
  # Return the written ranking CSV path.
  return str(rankingCsvPath)


# Plot the ranking bar figure with the bootstrap confidence whiskers.
def PlotModelZooRanking(rankingRecords: List[Dict[str, Any]], studyFolder: str, selectionMetric: str, topK: int,
                        dpi: int) -> str:
  '''
  Render and save ModelZooRanking.png with the CI whiskers and the TopK highlight.
  '''

  # Resolve the model name list of the figure in ranking order.
  modelNames = [record["ModelName"] for record in rankingRecords]
  # Resolve the selection metric means of the figure.
  metricMeans = np.asarray([record["SelectionMetricMean"] for record in rankingRecords], dtype=np.float64)
  # Resolve the asymmetric lower whisker offsets.
  lowerWhiskers = np.asarray(
    [max(record["SelectionMetricMean"] - record["BootstrapCiLow"], 0.0) for record in rankingRecords], dtype=np.float64)
  # Resolve the asymmetric upper whisker offsets.
  upperWhiskers = np.asarray(
    [max(record["BootstrapCiHigh"] - record["SelectionMetricMean"], 0.0) for record in rankingRecords],
    dtype=np.float64)
  # Resolve the TopK model name set of the highlight.
  topModelSet = set(modelNames[:max(int(topK), 0)])
  # Resolve the bar colors with the TopK highlight.
  barColors = ["#2a9d8f" if (name in topModelSet) else "#a8dadc" for name in modelNames]
  # Create the ranking figure.
  plt.figure(figsize=(max(7.0, 1.4 * len(modelNames)), 6.0))
  # Draw the ranking bars.
  plt.bar(np.arange(len(modelNames)), metricMeans, color=barColors, edgecolor="#1d3557", linewidth=0.8, alpha=0.95)
  # Draw the bootstrap confidence whiskers over the bars.
  plt.errorbar(np.arange(len(modelNames)), metricMeans, yerr=[lowerWhiskers, upperWhiskers], fmt="none",
               ecolor="#1d3557", elinewidth=1.6, capsize=6, capthick=1.6)
  # Annotate the metric value above every bar.
  for barIdx, metricValue in enumerate(metricMeans):
    # Write the metric value above the current bar.
    plt.text(barIdx, metricValue + upperWhiskers[barIdx] + 0.02, f"{metricValue:.3f}", ha="center", va="bottom",
             fontsize=9, fontweight="bold")
  # Set the x-axis ticks to the model names.
  plt.xticks(np.arange(len(modelNames)), modelNames, rotation=30, ha="right")
  # Set the y-axis label of the ranking figure.
  plt.ylabel(f"Mean {selectionMetric}", fontsize=12, fontweight="bold")
  # Set the figure title with the TopK annotation.
  plt.title(f"U-Net Model-Zoo Ranking by {selectionMetric} (Top {topK} highlighted)", fontsize=13, fontweight="bold")
  # Add a light grid for readability.
  plt.grid(True, axis="y", alpha=0.3)
  # Adjust the figure layout.
  plt.tight_layout()
  # Resolve the ranking figure path.
  rankingFigurePath = str(Path(studyFolder) / "ModelZooRanking.png")
  # Save the ranking figure.
  plt.savefig(rankingFigurePath, dpi=dpi, bbox_inches="tight")
  # Close the ranking figure.
  plt.close()
  # Return the saved ranking figure path.
  return rankingFigurePath


# Write the plain-text interpretation of the complete zoo study.
def WriteZooInterpretation(studyFolder: str, summary: Dict[str, Any], rankingRecords: List[Dict[str, Any]]) -> str:
  '''
  Write the human-readable Interpretation.txt of the study.
  '''

  # Resolve the interpretation file path.
  interpretationPath = Path(studyFolder) / "Interpretation.txt"
  # Open the interpretation file for writing.
  with open(interpretationPath, "w") as textFile:
    # Write the study header paragraph.
    textFile.write("AltPhase 1 - U-Net Model-Zoo Individual Experiments (Top-K Selection)\n")
    # Write the separator line of the header.
    textFile.write("=" * 78 + "\n\n")
    # Write the shared protocol paragraph.
    textFile.write("Every architecture of the study ran as its own complete experiment under the identical\n")
    textFile.write(f"shared protocol: seed {summary['Seed']}, optimizer {summary['Protocol']['OptimizerName']}, loss\n")
    textFile.write(
      f"{summary['Protocol']['LossFunction']}, {summary['Protocol']['NumEpochs']} epochs, batch size {summary['Protocol']['BatchSize']},\n")
    textFile.write(
      f"image size {summary['Protocol']['ImageSize']}, base channels {summary['Protocol']['BaseChannels']}, and learning rate\n")
    textFile.write(
      f"{summary['Protocol']['LearningRate']}. The data pipeline was built once and its split loaders were\n")
    textFile.write("reused by every model, so the split membership is shared across the whole zoo.\n\n")
    # Write the ranking paragraph.
    textFile.write(f"The models are ranked by the mean {summary['SelectionMetric']} of the Test split with the\n")
    textFile.write("bootstrap confidence interval of every mean (2000 resamples, the documented cap of the\n")
    textFile.write("configured StatisticalValidation.BootstrapSamples):\n\n")
    # Iterate over every ranking record.
    for rankingRecord in rankingRecords:
      # Assemble the ranking line of the current model as one continuous string.
      rankingLine = f"  {rankingRecord['Rank']}. {rankingRecord['ModelName']}: {summary['SelectionMetric']}={rankingRecord['SelectionMetricMean']:.4f} [{rankingRecord['BootstrapCiLow']:.4f}, {rankingRecord['BootstrapCiHigh']:.4f}], Dice={rankingRecord['MeanDice']:.4f}, IoU={rankingRecord['MeanIoU']:.4f}, params={rankingRecord['Parameters']}, latency={rankingRecord['AvgLatencyMs']:.2f} ms, energy={rankingRecord['ResourceEnergyJoules']:.1f} J\n"
      # Write the ranking line of the current model.
      textFile.write(rankingLine)
    # Write the TopK paragraph.
    textFile.write(
      f"\nThe top {summary['TopK']} member(s) exported for the fusion study: {', '.join(summary['TopModels'])}.\n")
    # Write the failed models paragraph when any model failed.
    if (len(summary["FailedModels"]) > 0):
      # Write the failed models header line.
      textFile.write("\nThe following architecture(s) failed and were skipped by the continuation guard:\n")
      # Iterate over every failed model record.
      for failedRecord in summary["FailedModels"]:
        # Write the failure line of the current model.
        textFile.write(f"  - {failedRecord['Model']}: {failedRecord['Error']}\n")
    # Write the per-model bundle paragraph.
    textFile.write("\nEvery finished model owns its complete bundle under UNet-<ModelName>/: the Phase1\n")
    # Continue the bundle paragraph.
    textFile.write("training artifacts (best checkpoint, resumable last checkpoint, training history and\n")
    # Continue the bundle paragraph.
    textFile.write("curves), the full Test and Val evaluation bundles (metrics JSON, detailed per-sample\n")
    # Continue the bundle paragraph.
    textFile.write("predictions, per-class metrics, pixel confusion matrix, prediction exports), the\n")
    # Continue the bundle paragraph.
    textFile.write("probability-level extras (pixel reliability diagram with the pixel ECE, per-class pixel\n")
    # Continue the bundle paragraph.
    textFile.write("precision-recall curves, foreground score distribution, failed-samples table below Dice\n")
    # Continue the bundle paragraph.
    textFile.write("0.5, and the selection metric bootstrap), the quick latency probe, the resource profile\n")
    # Finish the bundle paragraph.
    textFile.write("JSON with its sampling CSV, ZooRunReport.json, and ConfigUsed.yaml.\n\n")
    # Write the reading hint paragraph.
    textFile.write("Read ModelZooRanking.png for the ranked comparison with the confidence whiskers and\n")
    # Continue the reading hint paragraph.
    textFile.write("TopKSelection.json for the ordered fusion members. Overlapping bootstrap intervals\n")
    # Finish the reading hint paragraph.
    textFile.write("mean the ranking order is not settled at this sample size; treat the TopK order as\n")
    # Finish the final sentence.
    textFile.write("a shortlist for the fusion study rather than a decisive verdict.\n")
  # Return the written interpretation path.
  return str(interpretationPath)


# Execute the complete model-zoo study of the segmentation pipeline.
def RunModelZooStudy(config: Dict[str, Any]) -> Dict[str, Any]:
  '''
  Run every zoo model, rank the finished architectures, and export the TopK.
  '''

  # Resolve the model-zoo configuration section.
  zooConfig = config.get("ModelZoo", {}) or {}
  # Resolve the effective zoo model list.
  modelNames = ResolveZooModels(config, zooConfig)
  # Resolve the shared training protocol of the study.
  protocol = ResolveZooProtocol(config, zooConfig)
  # Resolve the shared trial seed of the study.
  seeds = config.get("Seeds", [42]) or [42]
  # Normalize a single integer seed into the list form.
  seeds = [seeds] if (isinstance(seeds, int)) else list(seeds)
  # Resolve the effective shared seed with the ModelZoo override.
  zooSeed = int(zooConfig.get("Seed", None) if (zooConfig.get("Seed", None) is not None) else seeds[0])
  # Resolve the ranking selection metric of the study.
  selectionMetric = str(zooConfig.get("SelectionMetric", "TestDice"))
  # Fail loudly when the selection metric is not a per-sample table column.
  if (selectionMetric not in SELECTION_METRIC_COLUMNS):
    # Raise the actionable configuration error.
    raise ValueError(
      f"Unsupported ModelZoo.SelectionMetric \"{selectionMetric}\". Available: {sorted(SELECTION_METRIC_COLUMNS.keys())}")
  # Resolve the number of top models feeding the fusion study.
  topK = int(zooConfig.get("TopK", 3))
  # Resolve the results root receiving the study folder.
  resultsRoot = ResolveStudyResultsRoot(config)
  # Create the timestamped study folder.
  studyFolder = CreateStudyFolder(resultsRoot)
  # Resolve the statistical validation section of the study.
  statisticsConfig = dict(config.get("StatisticalValidation", {}) or {})
  # Record the resolved selection metric inside the statistics dictionary.
  statisticsConfig["SelectionMetricResolved"] = selectionMetric
  # Record the shared bootstrap seed inside the statistics dictionary.
  statisticsConfig["BootstrapSeed"] = int(statisticsConfig.get("BootstrapSeed", zooSeed))
  # Resolve the visualization section of the study.
  visualizationConfig = config.get("Visualization", {}) if (isinstance(config.get("Visualization", {}), dict)) else {}
  # Resolve the figure resolution of the study.
  figureDpi = int(visualizationConfig.get("Dpi", 720))
  # Resolve the resource monitoring toggle of the study.
  resourceMonitoringEnabled = bool((config.get("ResourceMonitoring", {}) or {}).get("Enabled", True))
  # Resolve the effective computation device of the study.
  effectiveDevice = ("cuda" if (torch.cuda.is_available()) else "cpu") if (protocol["Device"] == "auto") else protocol[
    "Device"]
  # Print the study banner.
  fprint("=" * 60)
  # Print the study title.
  fprint("U-Net Model-Zoo Individual Experiments (Top-K Selection)")
  # Print the study folder.
  fprint(f"Study folder: {studyFolder}")
  # Print the effective model list.
  fprint(f"Models: {modelNames}")
  # Print the shared protocol summary.
  fprint(
    f"Shared protocol: seed={zooSeed} | optimizer={protocol['OptimizerName']} | loss={protocol['LossFunction']} | epochs={protocol['NumEpochs']} | batch={protocol['BatchSize']} | image={protocol['ImageSize']} | baseChannels={protocol['BaseChannels']} | lr={protocol['LearningRate']} | device={effectiveDevice}")
  # Print the selection metric and the TopK.
  fprint(f"Selection metric: {selectionMetric} | TopK: {topK} | resource monitoring: {resourceMonitoringEnabled}")
  # Print the closing separator line of the banner.
  fprint("=" * 60)
  # Validate the image size divisibility before building the loaders.
  if ((protocol["ImageSize"] % 16) != 0):
    # Raise the explicit image size error of the U-Net family encoders.
    raise ValueError(f"ImageSize must be divisible by 16 for the U-Net family encoders (got {protocol['ImageSize']}).")
  # Build the shared data pipeline exactly once for the whole study.
  pipeline = PyTorchSegmentationDataPipeline(
    dataDir=str(config.get("DataDir", "./Data")),
    batchSize=protocol["BatchSize"],
    imageSize=protocol["ImageSize"],
    inputChannels=protocol["InputChannels"],
    numClasses=protocol["NumClasses"],
    useAugmentation=protocol["UseAugmentation"],
    geometricProbability=protocol["GeometricProbability"],
    photometricProbability=protocol["PhotometricProbability"],
    numWorkers=protocol["NumWorkers"],
    splitRatio=protocol["SplitRatio"],
    splitSeed=protocol["SplitSeed"],
  )
  # Fail loudly when the dataset carries no training split.
  if (pipeline.train is None):
    # Raise the explicit missing-training-split error.
    raise FileNotFoundError(
      f"No training split found under {config.get('DataDir', './Data')}; the zoo study needs a train folder.")
  # Mirror the loader fallbacks of the main pipeline so every model has both splits.
  if (pipeline.val is None):
    # Report the validation fallback loudly.
    fprint("Warning: Validation loader not found. Using the testing loader for validation.")
    # Alias the testing loader as the validation loader.
    pipeline.val = pipeline.test
  # Alias the validation loader when the testing loader is missing.
  if (pipeline.test is None):
    # Report the testing fallback loudly.
    fprint("Warning: Test loader not found. Using the validation loader for testing.")
    # Alias the validation loader as the testing loader.
    pipeline.test = pipeline.val
  # Fail loudly when neither evaluation split resolved.
  if ((pipeline.val is None) or (pipeline.test is None)):
    # Raise the explicit missing-splits error.
    raise FileNotFoundError(
      f"No validation or test split found under {config.get('DataDir', './Data')}; the zoo study needs both.")
  # Collect the available split loaders into the histogram dictionary.
  availableLoaders = {"Train": pipeline.train, "Val": pipeline.val, "Test": pipeline.test}
  # Plot the shared pixel-class histograms once into the study folder.
  PlotMaskClassHistograms(
    dataLoaders=availableLoaders,
    classNames=list(pipeline.classNames),
    classLabels=list(pipeline.classLabels),
    outputDir=studyFolder,
  )
  # Initialize the run report collector of the finished models.
  runReports = []
  # Initialize the failed model collector of the study.
  failedModels = []
  # Record the study start time.
  studyStartTime = datetime.now()
  # Iterate over every zoo model sequentially with a progress bar.
  for modelName in tqdm(modelNames, desc="Zoo models"):
    # Resolve the dedicated experiment folder of the current model.
    modelFolder = Path(studyFolder) / f"UNet-{modelName}"
    # Create the dedicated experiment folder of the current model.
    modelFolder.mkdir(parents=True, exist_ok=True)
    # Wrap the individual experiment in the continuation guard.
    try:
      # Run the complete individual experiment of the current model.
      runReport = RunIndividualModelExperiment(
        config=config,
        protocol=protocol,
        modelName=modelName,
        modelFolder=str(modelFolder),
        zooSeed=zooSeed,
        pipeline=pipeline,
        effectiveDevice=effectiveDevice,
        dpi=figureDpi,
        statisticsConfig=statisticsConfig,
        resourceMonitoringEnabled=resourceMonitoringEnabled,
      )
      # Collect the run report of the finished model.
      runReports.append(runReport)
    # Catch every exception of the individual experiment.
    except Exception as modelError:
      # Import the traceback module for the detailed error report.
      import traceback
      # Print the full traceback of the failure.
      traceback.print_exc()
      # Report the failed experiment and the continuation.
      fprint(f"ERROR in the individual experiment of {modelName}: {modelError}. Continuing with the next model.")
      # Record the failure under FailedModels of the study summary.
      failedModels.append({"Model": modelName, "Error": str(modelError)})
      # Continue to the next zoo model.
      continue
  # Shut down the shared data pipeline workers at the very end of the study.
  pipeline.Shutdown()
  # Fail loudly when no individual experiment finished.
  if (len(runReports) == 0):
    # Raise the explicit empty-study error.
    raise RuntimeError(f"No individual model experiment finished inside {studyFolder}. Inspect the errors above.")
  # Build the ranking records and the TopK selection.
  rankingRecords, topModelNames = BuildZooRanking(runReports, selectionMetric, topK)
  # Write the ranking CSV of the study.
  WriteRankingCsv(rankingRecords, studyFolder)
  # Plot the ranking figure with the confidence whiskers.
  PlotModelZooRanking(rankingRecords, studyFolder, selectionMetric, topK, figureDpi)
  # Resolve the study duration in seconds.
  studySeconds = float((datetime.now() - studyStartTime).total_seconds())
  # Assemble the study summary dictionary.
  summary = {
    "StudyFolder"    : studyFolder,
    "Models"         : list(modelNames),
    "FinishedModels" : [runReport["Model"] for runReport in runReports],
    "FailedModels"   : failedModels,
    "Seed"           : int(zooSeed),
    "SelectionMetric": selectionMetric,
    "TopK"           : int(topK),
    "TopModels"      : topModelNames,
    "Protocol"       : protocol,
    "ClassNames"     : list(pipeline.classNames),
    "TaskMode"       : str(pipeline.taskMode),
    "StudySeconds"   : studySeconds,
    "Ranking"        : rankingRecords,
  }
  # Persist the TopK selection JSON for the fusion study.
  with open(Path(studyFolder) / "TopKSelection.json", "w") as jsonFile:
    # Dump the TopK selection with the numpy-safe encoder.
    json.dump(
      {"SelectionMetric": selectionMetric, "TopK": int(topK), "TopModels": topModelNames, "StudyFolder": studyFolder},
      jsonFile, indent=4, cls=NumpyEncoder)
  # Persist the complete zoo summary JSON.
  with open(Path(studyFolder) / "ZooSummary.json", "w") as jsonFile:
    # Dump the study summary with the numpy-safe encoder.
    json.dump(summary, jsonFile, indent=4, cls=NumpyEncoder)
  # Write the interpretation text of the study.
  WriteZooInterpretation(studyFolder, summary, rankingRecords)
  # Report the ranking summary lines.
  fprint("=" * 60)
  # Report the finished ranking.
  fprint(f"Model-zoo ranking by {selectionMetric}:")
  # Iterate over every ranking record.
  for rankingRecord in rankingRecords:
    # Report the ranking line of the current model.
    marker = " [TOP-K]" if (rankingRecord["ModelName"] in topModelNames) else ""
    # Print the formatted ranking line.
    fprint(
      f"  {rankingRecord['Rank']}. {rankingRecord['ModelName']}: {rankingRecord['SelectionMetricMean']:.4f} [{rankingRecord['BootstrapCiLow']:.4f}, {rankingRecord['BootstrapCiHigh']:.4f}]{marker}")
  # Report the TopK selection.
  fprint(f"Top {topK} for the fusion study: {topModelNames}")
  # Report the study folder.
  fprint(f"Zoo study complete: {studyFolder}")
  # Return the study summary dictionary.
  return summary


# Execute the model-zoo study from the configuration.
if (__name__ == "__main__"):
  # Apply the publication-quality matplotlib defaults.
  UpdateMatplotlibSettings()
  # Initialize the argument parser for the command-line interface.
  parser = argparse.ArgumentParser(
    description="AltPhase1 - U-Net Model-Zoo Individual Experiments: every configured architecture runs as its own complete experiment under the identical shared protocol, followed by the bootstrap ranking and the TopK selection for the fusion study.")
  # Add the configuration file argument of the study.
  parser.add_argument("--config", type=str, default="config.pytorch.yaml",
                      help="Path to the YAML or JSON configuration file")
  # Parse the command-line arguments into the namespace object.
  args = parser.parse_args()
  # Load the configuration from the requested file.
  config = ReadProjectConfig(args.config)
  # Print the phase startup banner.
  fprint("Starting the U-Net model-zoo individual experiments study.")
  # Execute the complete model-zoo study.
  studySummary = RunModelZooStudy(config)
  # Print the final completion line.
  fprint("Model-zoo study complete.")

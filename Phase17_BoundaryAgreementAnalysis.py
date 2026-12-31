# ===============================================================================
# PHASE 17 - BOUNDARY AGREEMENT ANALYSIS.
# ===============================================================================
# Boundary and connected-region agreement of the TargetSplit predictions of every seed run of the reference experiment.
# The reference experiment is resolved exactly like the other analysis phases through RawResults.csv and the StatMetric key.
# Every seed model is rebuilt from its recorded configuration and best checkpoint and streams the TargetSplit once, and the analysis lands inside the per-seed BoundaryAgreement folder.
# The predicted and ground-truth label maps are binarized to the foreground union of the known class labels before every boundary computation.
# For every sample with two non-empty unions the phase computes the boundary F1 at every configured tolerance through the HMB ComputeBoundaryF1Score helper.
# The HMB source converts the dilationRatio parameter into an erosion thickness of round(dilationRatio * sqrt(Height * Width)) pixels, so a tolerance of T pixels maps to dilationRatio = T / sqrt(Height * Width) and the helper erodes exactly T pixels.
# The same non-empty pairs additionally receive the HMB BoundaryMetrics family (Hausdorff95 and the average surface distance), the HMB ComputeSurfaceDice at every tolerance, and the connected-region agreement through the HMB InstanceMetrics at the RegionIoUThreshold.
# Empty unions receive the documented degenerate scores: two empty masks trivially agree on every boundary metric, exactly one empty mask records a complete disagreement with the conservative image-diagonal distance, and the region counts of the non-empty side come from the HMB InstanceMetrics helper applied to the mask against itself.
# A non-empty mask whose boundary is empty (a fully-constant mask) has no defined surface distances, so the failed helper records NaN, the degenerate sample is counted in the summary, and the figures skip the NaN values.
# All knobs come from the optional BoundaryAgreement section of config.pytorch.yaml, and every key defaults to a sensible value so the section can be omitted entirely.

# Import the argparse module for command-line interface.
import argparse  # Command-line parsing for the configuration path.
# Import the gc module for garbage collection between the seed streams.
import gc  # Garbage collection of the rebuilt seed models.
# Import the json module for the summary serialization.
import json  # JSON serialization of the boundary summary.
# Import the matplotlib plotting interface.
import matplotlib.pyplot as plt  # Figure rendering of the boundary artifacts.
# Import the numpy module for the numerical array operations.
import numpy as np  # Array statistics of the boundary sweep.
# Import the pandas module for the tabular outputs.
import pandas  # DataFrame export of the per-sample boundary table.
# Import the torch module for the seed-model inference.
import torch  # Tensor inference of the rebuilt seed models.
# Import the console printing helper of the HMB package.
from HMB.LoggingHelper import fprint  # Console reporting of every phase step.
# Import the boundary and instance metric helpers of the HMB package.
from HMB.ImageSegmentationMetrics import BoundaryMetrics, ComputeBoundaryF1Score, ComputeSurfaceDice, \
  InstanceMetrics  # Guarded boundary and region metrics.
# Import the matplotlib publication style helper of the HMB package.
from HMB.PlotsHelper import UpdateMatplotlibSettings  # Publication-quality figure style.
# Import the configuration reader and the numpy-aware JSON encoder of the HMB package.
from HMB.SerializationHelper import NumpyEncoder, ReadProjectConfig  # Config parsing and JSON encoding.
# Import the checkpoint loading helper of the HMB package.
from HMB.PyTorchHelper import LoadModel  # Best-checkpoint loading into the rebuilt architecture.
# Import the shared model factory of the frozen pipeline engine.
from Phase1_PyTorchUNetSegmentationPipeline import \
  BuildSegmentationModel  # Architecture rebuild from the recorded configuration.
# Import the shared logits-to-probability converter of the frozen pipeline engine.
from Phase1_PyTorchUNetSegmentationPipeline import \
  ComputePredictionFromLogits  # Canonical label maps of the seed predictions.
# Import the shared data pipeline of the frozen pipeline engine.
from Phase1_PyTorchUNetSegmentationPipeline import \
  PyTorchSegmentationDataPipeline  # Alignment of the TargetSplit loader.
# Import the pathlib module for filesystem paths.
from pathlib import Path  # Filesystem path handling of the artifacts.
# Import the tqdm module for the streaming progress bars.
from tqdm import tqdm  # Progress bars of the per-seed inference streams.


# Map the StatMetric configuration key to the RawResults.csv ranking column.
def ResolveStatColumn(statMetric):
  '''
  Resolve the ranking column of RawResults.csv from the StatMetric key.
  '''
  # Define the documented mapping of the friendly metric names to the columns.
  metricColumnMap = {"Dice": "MeanDice", "IoU": "MeanIoU", "F1": "Weighted F1", "PixelAccuracy": "Micro Accuracy"}
  # Return the mapped column and fall back to the canonical mean Dice.
  return metricColumnMap.get(str(statMetric), "MeanDice")


# Resolve the reference experiment of the analysis through the raw results table.
def ResolveReferenceExperiment(baseOutputDir, splitName, statMetric):
  '''
  Resolve the best experiment of the requested split from RawResults.csv.
  '''
  # Resolve the path of the raw results table of the experiment grid.
  rawResultsPath = Path(baseOutputDir) / "RawResults.csv"
  # Raise the explicit missing-table failure.
  if (not rawResultsPath.exists()):
    # Fail loudly because the reference experiment cannot be resolved without the table.
    raise FileNotFoundError(f"RawResults.csv not found at {rawResultsPath}. Cannot determine the reference experiment.")
  # Read the raw results table into a DataFrame.
  records = pandas.read_csv(rawResultsPath)
  # Normalize the split folder name of the requested target split.
  splitFolderName = str(splitName).lower().capitalize()
  # Filter the records of the requested split.
  splitRecords = records[records["SplitName"] == splitFolderName]
  # Raise the explicit empty-split failure.
  if (splitRecords.empty):
    # Fail loudly because no run of the requested split exists.
    raise ValueError(f"No records found for split \"{splitFolderName}\" in RawResults.csv.")
  # Resolve the ranking column from the StatMetric key.
  rankingColumn = ResolveStatColumn(statMetric)
  # Fall back to the canonical mean Dice when the mapped column is absent.
  if (rankingColumn not in splitRecords.columns):
    # Report the fallback to the console.
    fprint(f"StatMetric column \"{rankingColumn}\" is absent from RawResults.csv; falling back to MeanDice.")
    # Use the canonical fallback column.
    rankingColumn = "MeanDice"
  # Resolve the best record of the split by the ranking metric.
  bestRecord = splitRecords.loc[splitRecords[rankingColumn].idxmax()]
  # Resolve the experiment directory of the best record.
  experimentDir = Path(baseOutputDir) / str(bestRecord["ExperimentName"])
  # Report the resolved reference experiment.
  fprint(f"Reference experiment resolved by {rankingColumn}: {bestRecord['ExperimentName']}")
  # Return the experiment directory and the best record.
  return experimentDir, bestRecord


# Collect the usable seed runs of the experiment for the per-seed analysis.
def CollectSeedRuns(experimentDir, splitFolderName):
  '''
  Collect every seed run carrying a configuration, a best checkpoint, and the split metrics.
  '''
  # Initialize the collector of the usable seed runs.
  seedRuns = []
  # Initialize the list of every discovered Seed- folder name.
  candidateNames = []
  # Iterate over every entry of the experiment directory in sorted order.
  for entry in sorted(Path(experimentDir).iterdir()):
    # Skip every entry that is not a directory.
    if (not entry.is_dir()):
      # Continue to the next entry.
      continue
    # Skip every directory that is not a seed-run folder.
    if (not entry.name.startswith("Seed-")):
      # Continue to the next entry.
      continue
    # Record the discovered candidate seed name.
    candidateNames.append(entry.name)
    # Resolve the split evaluation metrics path of the seed run.
    metricsPath = entry / splitFolderName / f"{splitFolderName}EvaluationMetrics.json"
    # Skip the seed run when the split metrics are missing.
    if (not metricsPath.is_file()):
      # Report the skip reason.
      fprint(f"Skipping {entry.name}: the {splitFolderName} evaluation metrics are missing at {metricsPath}.")
      # Continue to the next entry.
      continue
    # Resolve the effective configuration path of the seed run.
    configPath = entry / "ConfigUsed.yaml"
    # Skip the seed run when the effective configuration is missing.
    if (not configPath.is_file()):
      # Report the skip reason.
      fprint(f"Skipping {entry.name}: the effective run configuration is missing at {configPath}.")
      # Continue to the next entry.
      continue
    # Resolve the best checkpoint path of the seed run.
    checkpointPath = entry / "BestModelCheckpoint.pth"
    # Skip the seed run when the best checkpoint is missing.
    if (not checkpointPath.is_file()):
      # Report the skip reason.
      fprint(f"Skipping {entry.name}: the best checkpoint is missing at {checkpointPath}.")
      # Continue to the next entry.
      continue
    # Append the usable seed run bundle.
    seedRuns.append({"Name"          : entry.name, "Dir": entry, "MetricsPath": metricsPath, "ConfigPath": configPath,
                     "CheckpointPath": checkpointPath})
  # Return the usable seed runs and the discovered candidate names.
  return seedRuns, candidateNames


# Read the task metadata of one seed run from its split evaluation metrics.
def ReadTaskMetadata(metricsPath):
  '''
  Read the task mode, class names, class labels, and channel count of the run.
  '''
  # Open the split evaluation metrics of the seed run.
  with open(metricsPath, "r") as metricsFile:
    # Load the metrics dictionary of the split.
    metrics = json.load(metricsFile)
  # Assemble the task metadata bundle of the run.
  taskMetadata = {
    "TaskMode"   : str(metrics.get("TaskMode", "binary")),
    "ClassNames" : list(metrics.get("ClassNames", ["Background", "Class1"])),
    "ClassLabels": [int(label) for label in metrics.get("ClassLabels", [1])],
    "NumClasses" : int(metrics.get("NumClasses", 2)),
  }
  # Return the task metadata bundle.
  return taskMetadata


# Build the analysis data pipeline of the recorded run configuration.
def BuildAnalysisPipeline(runConfig):
  '''
  Instantiate the shared data pipeline without augmentation for the analysis streams.
  '''
  # Resolve the automatic split section of the recorded configuration.
  dataSplitConfig = runConfig.get("DataSplit", {}) if (isinstance(runConfig.get("DataSplit"), dict)) else {}
  # Instantiate the shared data pipeline with the augmentation disabled.
  pipeline = PyTorchSegmentationDataPipeline(
    dataDir=str(runConfig.get("DataDir", "./Data")),
    batchSize=int(runConfig.get("BatchSize", 4)),
    imageSize=int(runConfig.get("ImageSize", 256)),
    inputChannels=int(runConfig.get("InputChannels", 3)),
    numClasses=None,
    useAugmentation=False,
    numWorkers=int(runConfig.get("NumWorkers", 0)),
    splitRatio=tuple(dataSplitConfig.get("Ratio", (0.8, 0.1, 0.1))),
    splitSeed=int(dataSplitConfig.get("Seed", 1337)),
  )
  # Return the instantiated data pipeline.
  return pipeline


# Resolve the order-preserving loader of the requested target split.
def ResolveOrderedSplitLoader(pipeline, splitName):
  '''
  Resolve the TargetSplit loader and force the deterministic sample order.
  '''
  # Resolve the loader attribute name of the requested split.
  loaderKey = str(splitName).lower()
  # Resolve the split loader of the pipeline.
  splitLoader = getattr(pipeline, loaderKey, None)
  # Raise the explicit missing-loader failure.
  if (splitLoader is None):
    # Fail loudly because the requested split carries no loader.
    raise ValueError(
      f"The data pipeline carries no \"{loaderKey}\" loader; check the DataDir and the TargetSplit of the experiment.")
  # Rebuild an order-preserving loader when the split loader shuffles (the train split).
  if (isinstance(splitLoader.sampler, torch.utils.data.RandomSampler)):
    # Report the ordering disclaimer of the shuffled split.
    fprint(
      f"The \"{loaderKey}\" loader shuffles its samples; rebuilding an order-preserving loader over the identical dataset.")
    # Build the sequential loader so the sample order matches the exported tables.
    splitLoader = torch.utils.data.DataLoader(splitLoader.dataset, batch_size=splitLoader.batch_size, shuffle=False,
                                              num_workers=splitLoader.num_workers, pin_memory=False, drop_last=False)
  # Return the order-preserving split loader.
  return splitLoader


# Rebuild one seed model from its recorded configuration and best checkpoint.
def RebuildSeedModel(seedRun, taskMetadata, device):
  '''
  Rebuild the architecture of one seed run and load its best checkpoint.
  '''
  # Read the effective run configuration of the seed.
  runConfig = ReadProjectConfig(str(seedRun["ConfigPath"]))
  # Rebuild the architecture from the recorded configuration.
  model = BuildSegmentationModel(
    modelName=str(runConfig.get("ModelName", "UNet")),
    inputChannels=int(runConfig.get("InputChannels", 3)),
    numClasses=int(taskMetadata["NumClasses"]),
    baseChannels=int(runConfig.get("BaseChannels", 64)),
    depth=int(runConfig.get("Depth", 4)),
    upMode=str(runConfig.get("UpMode", "transpose")),
    norm=str(runConfig.get("Norm", "batch")),
    dropout=float(runConfig.get("Dropout", 0.0)),
  )
  # Load the best checkpoint weights into the rebuilt architecture.
  model = LoadModel(model, filename=str(seedRun["CheckpointPath"]), device=device)
  # Guard the missing-checkpoint failure of the loader helper.
  if (model is None):
    # Fail loudly because the inference stream cannot run without the weights.
    raise FileNotFoundError(
      f"Failed to load the best checkpoint of seed run {seedRun['Name']} from {seedRun['CheckpointPath']}.")
  # Switch the rebuilt model to evaluation mode.
  model.eval()
  # Return the rebuilt and loaded seed model.
  return model


# Format one tolerance value into the column and label suffix.
def FormatToleranceLabel(tolerance):
  '''
  Format a tolerance value into the integer or compact decimal suffix.
  '''
  # Resolve the tolerance as a float for the integrality check.
  toleranceValue = float(tolerance)
  # Return the integer label for whole tolerances and the compact decimal otherwise.
  return str(int(toleranceValue)) if (toleranceValue.is_integer()) else f"{toleranceValue:g}"


# Compute the finite-aware mean of a value collection.
def ComputeFiniteMean(values):
  '''
  Compute the mean of the finite values of a collection with a NaN fallback.
  '''
  # Convert the collection into a double-precision array.
  valueArray = np.asarray(values, dtype=np.float64)
  # Resolve the finite mask of the values.
  finiteMask = np.isfinite(valueArray)
  # Return the mean of the finite values or NaN when nothing is finite.
  return float(np.mean(valueArray[finiteMask])) if (int(finiteMask.sum()) > 0) else float("nan")


# Compute the finite-aware standard deviation of a value collection.
def ComputeFiniteStd(values):
  '''
  Compute the standard deviation of the finite values of a collection with a NaN fallback.
  '''
  # Convert the collection into a double-precision array.
  valueArray = np.asarray(values, dtype=np.float64)
  # Resolve the finite mask of the values.
  finiteMask = np.isfinite(valueArray)
  # Return the standard deviation of the finite values or NaN when nothing is finite.
  return float(np.std(valueArray[finiteMask])) if (int(finiteMask.sum()) > 0) else float("nan")


# Resolve the matched-region ratio of one sample under the documented degenerate convention.
def ResolveMatchedRatio(matchedRegions, predRegions, gtRegions):
  '''
  Resolve the ground-truth region recall with the empty-ground-truth convention.
  '''
  # Compute the plain recall of the ground-truth regions when any exist.
  if (int(gtRegions) > 0):
    # Return the matched regions over the ground-truth regions.
    return float(matchedRegions) / float(gtRegions)
  # A pair without ground-truth regions agrees only when the prediction is also region-free.
  return 1.0 if (int(predRegions) == 0) else 0.0


# Compute the guarded boundary and region agreement of one predicted and ground-truth pair.
def ComputeSampleBoundaryAgreement(predMap, gtMap, classLabels, tolerances, regionIouThreshold):
  '''
  Compute the boundary F1 sweep, the distance family, and the connected-region agreement of one pair.

  The prediction and the ground truth are binarized to the foreground union of
  the known class labels. Two empty unions trivially agree on every boundary
  metric, exactly one empty union records a complete disagreement with the
  conservative image-diagonal distance and the region counts of the non-empty
  side resolved through the HMB InstanceMetrics helper applied to the mask
  against itself, and two non-empty unions receive the full guarded HMB
  boundary family. The HMB ComputeBoundaryF1Score helper converts its
  dilationRatio into an erosion thickness of round(dilationRatio * sqrt(Height
  * Width)) pixels, so the tolerance sweep maps a tolerance of T pixels to
  dilationRatio = T / sqrt(Height * Width). A non-empty mask whose boundary is
  empty (a fully-constant mask) has no defined surface distances, so the
  failed helper records NaN and the caller counts the degenerate sample.
  '''
  # Binarize the prediction to the foreground union of the known class labels.
  predUnion = np.isin(predMap, classLabels).astype(np.uint8)
  # Binarize the ground truth to the same foreground union.
  gtUnion = np.isin(gtMap, classLabels).astype(np.uint8)
  # Initialize the metric record of the sample.
  metricRecord = {}
  # Initialize the degenerate status of the sample.
  degenerateStatus = "None"
  # Resolve the conservative in-image diagonal used by the one-empty degenerate distances.
  imageDiagonal = float(np.hypot(predUnion.shape[0], predUnion.shape[1]))
  # Handle the trivial-agreement case of two empty foreground unions.
  if ((not predUnion.any()) and (not gtUnion.any())):
    # Record the both-empty degenerate status.
    degenerateStatus = "BothEmpty"
    # Score every boundary tolerance as a trivial perfect agreement (two empty boundaries are identical).
    for tolerance in tolerances:
      # Assign the trivial perfect boundary F1.
      metricRecord[f"BoundaryF1@{FormatToleranceLabel(tolerance)}"] = 1.0
      # Assign the trivial perfect surface Dice.
      metricRecord[f"SurfaceDice@{FormatToleranceLabel(tolerance)}"] = 1.0
    # Record the trivial zero distances of the agreeing empty pair.
    metricRecord["Hausdorff95"] = 0.0
    # Record the trivial zero average surface distance.
    metricRecord["AverageSurfaceDistance"] = 0.0
    # Record the trivially agreeing region counts.
    metricRecord["MatchedRegions"] = 0
    # Record the empty prediction region count.
    metricRecord["PredRegions"] = 0
    # Record the empty ground-truth region count.
    metricRecord["GtRegions"] = 0
    # Record the trivial perfect region agreement.
    metricRecord["RegionAP"] = 1.0
    # Return the degenerate record and status.
    return metricRecord, degenerateStatus
  # Handle the complete-disagreement case of exactly one empty foreground union.
  if ((not predUnion.any()) or (not gtUnion.any())):
    # Record the one-empty degenerate status.
    degenerateStatus = "OneEmpty"
    # Score every boundary tolerance as a complete disagreement (an empty boundary never matches a non-empty one).
    for tolerance in tolerances:
      # Assign the zero boundary F1 of the disagreement.
      metricRecord[f"BoundaryF1@{FormatToleranceLabel(tolerance)}"] = 0.0
      # Assign the zero surface Dice of the disagreement.
      metricRecord[f"SurfaceDice@{FormatToleranceLabel(tolerance)}"] = 0.0
    # Record the conservative image-diagonal Hausdorff95 of the fully missed or fully spurious mask.
    metricRecord["Hausdorff95"] = imageDiagonal
    # Record the conservative image-diagonal average surface distance.
    metricRecord["AverageSurfaceDistance"] = imageDiagonal
    # Resolve the non-empty side of the pair.
    nonEmptyMask = predUnion if (predUnion.any()) else gtUnion
    # Initialize the region count of the non-empty side.
    nonEmptyCount = 0
    # Count the regions of the non-empty side through the HMB helper applied to the mask against itself.
    try:
      # Run the HMB instance helper on the non-empty mask paired with itself.
      selfInstanceTable = InstanceMetrics(nonEmptyMask, nonEmptyMask, iouThresholds=(regionIouThreshold,))
      # Read the connected-region count of the non-empty mask.
      nonEmptyCount = int(selfInstanceTable["instances"]["pred"])
    except Exception:
      # Keep the region count at zero when even the self-paired helper fails.
      nonEmptyCount = 0
    # Record the prediction region count of the degenerate pair.
    metricRecord["PredRegions"] = nonEmptyCount if (predUnion.any()) else 0
    # Record the ground-truth region count of the degenerate pair.
    metricRecord["GtRegions"] = nonEmptyCount if (gtUnion.any()) else 0
    # Record the zero matched regions of the disagreement.
    metricRecord["MatchedRegions"] = 0
    # Record the zero region agreement of the disagreement.
    metricRecord["RegionAP"] = 0.0
    # Return the degenerate record and status.
    return metricRecord, degenerateStatus
  # Resolve the geometric mask dimension of the dilation-ratio mapping.
  maskGeometricSpan = float(np.sqrt(predUnion.shape[0] * predUnion.shape[1]))
  # Iterate over every configured tolerance of the boundary sweep.
  for tolerance in tolerances:
    # Resolve the column suffix of the current tolerance.
    toleranceLabel = FormatToleranceLabel(tolerance)
    # Guard the boundary F1 helper of the current tolerance.
    try:
      # Compute the boundary F1 with the tolerance mapped through the dilation-ratio semantics of the HMB source.
      metricRecord[f"BoundaryF1@{toleranceLabel}"] = float(
        ComputeBoundaryF1Score(predUnion, gtUnion, dilationRatio=float(tolerance) / maskGeometricSpan))
    except Exception:
      # Record the undefined boundary F1 as NaN when the helper fails.
      metricRecord[f"BoundaryF1@{toleranceLabel}"] = float("nan")
      # Flag the degenerate boundary status of the sample.
      degenerateStatus = "DegenerateBoundary"
    # Guard the surface Dice helper of the current tolerance.
    try:
      # Compute the surface Dice at the pixel tolerance of the sweep.
      metricRecord[f"SurfaceDice@{toleranceLabel}"] = float(
        ComputeSurfaceDice(predUnion, gtUnion, tolerance=float(tolerance)))
    except Exception:
      # Record the undefined surface Dice as NaN when the helper fails.
      metricRecord[f"SurfaceDice@{toleranceLabel}"] = float("nan")
      # Flag the degenerate boundary status of the sample.
      degenerateStatus = "DegenerateBoundary"
  # Guard the HMB distance family of the non-empty pair.
  try:
    # Compute the Hausdorff distance family through the HMB helper.
    boundaryTable = BoundaryMetrics(predUnion, gtUnion)
    # Record the 95th-percentile Hausdorff distance.
    metricRecord["Hausdorff95"] = float(boundaryTable["hausdorff95"])
    # Record the average surface distance.
    metricRecord["AverageSurfaceDistance"] = float(boundaryTable["averageSurfaceDistance"])
  except Exception:
    # A non-empty mask with an empty boundary (a fully-constant mask) has no defined surface distances.
    metricRecord["Hausdorff95"] = float("nan")
    # Record the undefined average surface distance as NaN.
    metricRecord["AverageSurfaceDistance"] = float("nan")
    # Flag the degenerate boundary status of the sample.
    degenerateStatus = "DegenerateBoundary"
  # Guard the connected-region agreement of the non-empty pair.
  try:
    # Compute the matched-instance table at the region IoU threshold.
    instanceTable = InstanceMetrics(predUnion, gtUnion, iouThresholds=(regionIouThreshold,))
    # Resolve the formatted region threshold key of the HMB table.
    regionKey = f"{regionIouThreshold:g}"
    # Record the matched region count at the threshold.
    metricRecord["MatchedRegions"] = int(instanceTable["matched"][regionKey])
    # Record the connected-region count of the prediction.
    metricRecord["PredRegions"] = int(instanceTable["instances"]["pred"])
    # Record the connected-region count of the ground truth.
    metricRecord["GtRegions"] = int(instanceTable["instances"]["gt"])
    # Record the region agreement score of the helper.
    metricRecord["RegionAP"] = float(instanceTable["ap"][regionKey])
  except Exception:
    # Record the undefined region agreement as NaN when the helper fails.
    metricRecord["MatchedRegions"] = 0
    # Record the undefined prediction region count.
    metricRecord["PredRegions"] = 0
    # Record the undefined ground-truth region count.
    metricRecord["GtRegions"] = 0
    # Record the undefined region agreement score as NaN.
    metricRecord["RegionAP"] = float("nan")
  # Return the metric record and the degenerate status.
  return metricRecord, degenerateStatus


# Plot the boundary F1 tolerance sweep of the split.
def PlotBoundaryF1Sweep(boundaryF1Matrix, tolerances, outputDir, dpi):
  '''
  Render the mean plus-minus standard deviation boundary F1 curve over the tolerance sweep.
  '''
  # Create the tolerance sweep figure.
  figure, axis = plt.subplots(figsize=(7.5, 5.2))
  # Resolve the numeric tolerance positions of the sweep.
  tolerancePositions = np.asarray([float(tolerance) for tolerance in tolerances], dtype=np.float64)
  # Resolve the per-tolerance mean boundary F1 of the finite values.
  sweepMeans = np.asarray(
    [ComputeFiniteMean(boundaryF1Matrix[:, columnIdx]) for columnIdx in range(boundaryF1Matrix.shape[1])],
    dtype=np.float64)
  # Resolve the per-tolerance standard deviation of the finite values.
  sweepStds = np.asarray(
    [ComputeFiniteStd(boundaryF1Matrix[:, columnIdx]) for columnIdx in range(boundaryF1Matrix.shape[1])],
    dtype=np.float64)
  # Resolve the finite columns of the sweep for the plotting mask.
  finiteColumns = np.isfinite(sweepMeans)
  # Draw the sweep curve when any tolerance carries a finite mean.
  if (np.any(finiteColumns)):
    # Draw the mean boundary F1 curve of the sweep.
    axis.plot(tolerancePositions[finiteColumns], sweepMeans[finiteColumns], marker="o", color="#4C72B0", lw=2.0,
              label="Mean boundary F1")
    # Draw the plus-minus standard deviation band of the sweep.
    axis.fill_between(tolerancePositions[finiteColumns],
                      np.clip(sweepMeans[finiteColumns] - sweepStds[finiteColumns], 0.0, 1.0),
                      np.clip(sweepMeans[finiteColumns] + sweepStds[finiteColumns], 0.0, 1.0), color="#4C72B0",
                      alpha=0.25, label="Mean +/- std")
    # Annotate every finite sweep point with its mean value.
    for position, meanValue in zip(tolerancePositions[finiteColumns], sweepMeans[finiteColumns]):
      # Place the mean annotation above the sweep point.
      axis.text(position, min(meanValue + 0.035, 1.04), f"{meanValue:.3f}", ha="center", va="bottom", fontsize=8)
  else:
    # Report the empty sweep disclaimer inside the figure.
    axis.text(0.5, 0.5, "No valid boundary F1 values were produced on this split.", ha="center", va="center",
              transform=axis.transAxes, fontsize=10)
  # Set the axis labels and title of the sweep.
  axis.set_xlabel("Boundary tolerance (pixels)")
  # Set the y-axis label of the sweep.
  axis.set_ylabel("Boundary F1 score")
  # Set the title of the tolerance sweep.
  axis.set_title("Boundary F1 tolerance sweep (mean +/- std)")
  # Clamp the y-axis to the unit interval with a small headroom.
  axis.set_ylim([0.0, 1.08])
  # Configure the x-axis ticks at the configured tolerances.
  axis.set_xticks(tolerancePositions)
  # Assign the numeric tolerance tick labels.
  axis.set_xticklabels([FormatToleranceLabel(tolerance) for tolerance in tolerances])
  # Add the legend of the sweep curve.
  axis.legend(loc="lower right", fontsize=8)
  # Add a light grid for readability.
  axis.grid(True, linestyle="--", alpha=0.6)
  # Tighten the layout of the figure.
  figure.tight_layout()
  # Save the figure to the output directory.
  figure.savefig(Path(outputDir) / "BoundaryF1Sweep.png", dpi=dpi, bbox_inches="tight")
  # Close the figure to free the memory.
  plt.close(figure)
  # Report the completion of the figure.
  fprint(f"Boundary F1 sweep saved to {outputDir}")


# Plot the Hausdorff95 distribution of the split.
def PlotHausdorffDistribution(hausdorffValues, degenerateCount, outputDir, dpi):
  '''
  Render the histogram of the valid Hausdorff95 distances with the degenerate annotation.
  '''
  # Create the Hausdorff distribution figure.
  figure, axis = plt.subplots(figsize=(7.5, 5.2))
  # Draw the histogram of the valid Hausdorff95 values when any exist.
  if (len(hausdorffValues) > 0):
    # Draw the histogram of the finite Hausdorff95 values.
    axis.hist(hausdorffValues, bins=max(10, min(40, int(len(hausdorffValues)))), color="#DD8452", alpha=0.85,
              edgecolor="black", linewidth=0.5)
  else:
    # Report the empty distribution disclaimer inside the figure.
    axis.text(0.5, 0.5, "No valid Hausdorff95 values were produced on this split.", ha="center", va="center",
              transform=axis.transAxes, fontsize=10)
  # Set the axis labels and title of the distribution.
  axis.set_xlabel("Hausdorff95 distance (pixels)")
  # Set the y-axis label of the distribution.
  axis.set_ylabel("Number of samples")
  # Set the title with the valid and degenerate sample counts.
  axis.set_title(f"Hausdorff95 distribution ({len(hausdorffValues)} valid, {degenerateCount} degenerate or undefined)")
  # Add a light grid for readability.
  axis.grid(True, axis="y", linestyle="--", alpha=0.6)
  # Tighten the layout of the figure.
  figure.tight_layout()
  # Save the figure to the output directory.
  figure.savefig(Path(outputDir) / "HausdorffDistribution.png", dpi=dpi, bbox_inches="tight")
  # Close the figure to free the memory.
  plt.close(figure)
  # Report the completion of the figure.
  fprint(f"Hausdorff distribution saved to {outputDir}")


# Plot the region-agreement summary of the split.
def PlotRegionAgreement(meanMatchedRatio, meanRegionAP, meanMatchedRegions, meanPredRegions, meanGtRegions,
                        foregroundNote, outputDir, dpi):
  '''
  Render the region-agreement bar summary with the foreground-union note.
  '''
  # Create the region agreement figure.
  figure, axis = plt.subplots(figsize=(7.0, 5.4))
  # Resolve the bar labels of the two agreement scores.
  barLabels = ["Mean matched ratio", "Mean region AP"]
  # Collect the two agreement scores with a zero fallback for the undefined case.
  barValues = [(meanMatchedRatio if (np.isfinite(meanMatchedRatio)) else 0.0),
               (meanRegionAP if (np.isfinite(meanRegionAP)) else 0.0)]
  # Draw the two agreement bars.
  axis.bar(barLabels, barValues, width=0.45, color=["#55A868", "#4C72B0"], alpha=0.9, edgecolor="black", linewidth=0.6)
  # Annotate every bar with its numeric value.
  for barIdx, barValue in enumerate(barValues):
    # Place the value annotation above the current bar.
    axis.text(barIdx, barValue + 0.02, f"{barValue:.3f}", ha="center", va="bottom", fontsize=9)
  # Set the axis labels and title with the region-count note.
  axis.set_xlabel("Region agreement measure")
  # Set the y-axis label of the figure.
  axis.set_ylabel("Agreement score")
  # Set the title with the mean region counts and the foreground-union note.
  axis.set_title(
    f"Connected-region agreement\nMean matched = {meanMatchedRegions:.2f} | Mean predicted = {meanPredRegions:.2f} | Mean ground truth = {meanGtRegions:.2f}\n{foregroundNote}",
    fontsize=10)
  # Clamp the y-axis to the unit interval with a small headroom.
  axis.set_ylim([0.0, 1.1])
  # Add a light grid for readability.
  axis.grid(True, axis="y", linestyle="--", alpha=0.6)
  # Tighten the layout of the figure.
  figure.tight_layout()
  # Save the figure to the output directory.
  figure.savefig(Path(outputDir) / "RegionAgreement.png", dpi=dpi, bbox_inches="tight")
  # Close the figure to free the memory.
  plt.close(figure)
  # Report the completion of the figure.
  fprint(f"Region agreement figure saved to {outputDir}")


# Analyze one seed run end to end and export its boundary agreement artifacts.
def AnalyzeSeedRun(seedRun, taskMetadata, splitLoader, device, tolerances, regionIouThreshold, figureDpi,
                   experimentName, splitFolderName):
  '''
  Stream one seed run, compute the per-sample boundary agreement, and export every artifact.
  '''
  # Report the seed run being analyzed.
  fprint(f"Analyzing seed run: {seedRun['Name']}")
  # Resolve the output directory of the seed run.
  outputDir = seedRun["Dir"] / "BoundaryAgreement"
  # Create the output directory of the seed run.
  outputDir.mkdir(parents=True, exist_ok=True)
  # Rebuild the seed model from its recorded configuration and best checkpoint.
  model = RebuildSeedModel(seedRun, taskMetadata, device)
  # Resolve the sample names of the split through the dataset file list.
  sampleNames = [Path(imageFile).stem for imageFile in splitLoader.dataset.imageFiles]
  # Initialize the per-sample record collector.
  sampleRecords = []
  # Initialize the degenerate status counter of the split.
  degenerateCounts = {"None": 0, "BothEmpty": 0, "OneEmpty": 0, "DegenerateBoundary": 0}
  # Initialize the running sample index of the stream.
  sampleIndex = 0
  # Disable the gradient computation of the inference stream.
  with torch.no_grad():
    # Iterate over the split batches with a progress bar.
    for inputs, masks in tqdm(splitLoader, desc=f"Streaming seed {seedRun['Name']}", leave=False):
      # Move the input batch to the target device.
      inputs = inputs.to(device)
      # Run the forward pass of the seed model.
      logits = model(inputs)
      # Convert the logits into the canonical label maps of the predictions.
      _, labelMaps = ComputePredictionFromLogits(logits, taskMetadata["TaskMode"])
      # Move the ground-truth masks to the numpy layout.
      maskNumpy = masks.numpy()
      # Iterate over every sample of the current batch.
      for batchIdx in range(labelMaps.shape[0]):
        # Compute the guarded boundary and region agreement of the current pair.
        metricRecord, degenerateStatus = ComputeSampleBoundaryAgreement(labelMaps[batchIdx], maskNumpy[batchIdx],
                                                                        taskMetadata["ClassLabels"], tolerances,
                                                                        regionIouThreshold)
        # Assemble the per-sample table row with the sample name first.
        sampleRecords.append({"SampleName": sampleNames[sampleIndex], **metricRecord})
        # Advance the degenerate status counter of the split.
        degenerateCounts[degenerateStatus] = degenerateCounts.get(degenerateStatus, 0) + 1
        # Advance the running sample index of the stream.
        sampleIndex += 1
  # Guard the empty-split failure of the analysis.
  if (len(sampleRecords) == 0):
    # Fail loudly because a boundary analysis of an empty split is meaningless.
    raise RuntimeError(
      f"The {splitFolderName} split of the data pipeline carries no samples; the boundary agreement analysis cannot run.")
  # Assemble the explicit column order of the boundary table.
  toleranceLabels = [FormatToleranceLabel(tolerance) for tolerance in tolerances]
  # Build the column list with the boundary F1 sweep first and the surface Dice sweep after the distance family.
  columnOrder = ["SampleName"] + [f"BoundaryF1@{label}" for label in toleranceLabels] + ["Hausdorff95",
                                                                                         "AverageSurfaceDistance"] + [
                  f"SurfaceDice@{label}" for label in toleranceLabels] + ["MatchedRegions", "PredRegions", "GtRegions",
                                                                          "RegionAP"]
  # Convert the per-sample records into a DataFrame with the explicit column order.
  sampleFrame = pandas.DataFrame(sampleRecords, columns=columnOrder)
  # Export the per-sample boundary agreement table.
  sampleFrame.to_csv(outputDir / "BoundaryAgreement.csv", index=False)
  # Report the export of the boundary table.
  fprint(f"Per-sample boundary agreement table saved to {outputDir / 'BoundaryAgreement.csv'}")
  # Extract the boundary F1 sweep matrix of the split.
  boundaryF1Matrix = sampleFrame[[f"BoundaryF1@{label}" for label in toleranceLabels]].to_numpy(dtype=np.float64)
  # Extract the surface Dice sweep matrix of the split.
  surfaceDiceMatrix = sampleFrame[[f"SurfaceDice@{label}" for label in toleranceLabels]].to_numpy(dtype=np.float64)
  # Extract the finite Hausdorff95 values of the split.
  hausdorffValues = sampleFrame["Hausdorff95"].to_numpy(dtype=np.float64)
  # Keep only the finite Hausdorff95 values for the distribution figure.
  finiteHausdorff = hausdorffValues[np.isfinite(hausdorffValues)]
  # Resolve the per-sample matched ratios under the documented degenerate convention.
  matchedRatios = [ResolveMatchedRatio(row["MatchedRegions"], row["PredRegions"], row["GtRegions"]) for _, row in
                   sampleFrame.iterrows()]
  # Compute the mean matched ratio of the split.
  meanMatchedRatio = float(np.mean(matchedRatios)) if (len(matchedRatios) > 0) else float("nan")
  # Compute the mean region agreement score of the split.
  meanRegionAP = ComputeFiniteMean(sampleFrame["RegionAP"].to_numpy(dtype=np.float64))
  # Compute the mean matched region count of the split.
  meanMatchedRegions = float(np.mean(sampleFrame["MatchedRegions"].to_numpy(dtype=np.float64))) if (
    len(sampleFrame) > 0) else 0.0
  # Compute the mean predicted region count of the split.
  meanPredRegions = float(np.mean(sampleFrame["PredRegions"].to_numpy(dtype=np.float64))) if (
    len(sampleFrame) > 0) else 0.0
  # Compute the mean ground-truth region count of the split.
  meanGtRegions = float(np.mean(sampleFrame["GtRegions"].to_numpy(dtype=np.float64))) if (len(sampleFrame) > 0) else 0.0
  # Plot the boundary F1 tolerance sweep of the seed run.
  PlotBoundaryF1Sweep(boundaryF1Matrix, tolerances, outputDir, figureDpi)
  # Plot the Hausdorff95 distribution of the seed run with the degenerate annotation.
  PlotHausdorffDistribution(finiteHausdorff, int(len(sampleFrame) - len(finiteHausdorff)), outputDir, figureDpi)
  # Resolve the foreground-union note of the known class labels.
  foregroundNames = [taskMetadata["ClassNames"][labelIdx + 1] for labelIdx in range(len(taskMetadata["ClassLabels"])) if
                     ((labelIdx + 1) < len(taskMetadata["ClassNames"]))]
  # Assemble the foreground-union note of the region agreement.
  foregroundNote = f"Foreground union of the labels {taskMetadata['ClassLabels']} ({', '.join(foregroundNames)}) at the region IoU threshold {regionIouThreshold:g}"
  # Plot the region-agreement summary of the seed run.
  PlotRegionAgreement(meanMatchedRatio, meanRegionAP, meanMatchedRegions, meanPredRegions, meanGtRegions,
                      foregroundNote, outputDir, figureDpi)
  # Assemble the per-tolerance mean dictionaries of the summary.
  meanBoundaryF1 = {f"BoundaryF1@{label}": ComputeFiniteMean(boundaryF1Matrix[:, columnIdx]) for columnIdx, label in
                    enumerate(toleranceLabels)}
  # Assemble the per-tolerance standard deviation dictionary.
  stdBoundaryF1 = {f"BoundaryF1@{label}": ComputeFiniteStd(boundaryF1Matrix[:, columnIdx]) for columnIdx, label in
                   enumerate(toleranceLabels)}
  # Assemble the per-tolerance surface Dice dictionary.
  meanSurfaceDice = {f"SurfaceDice@{label}": ComputeFiniteMean(surfaceDiceMatrix[:, columnIdx]) for columnIdx, label in
                     enumerate(toleranceLabels)}
  # Assemble the summary dictionary with CamelCase keys.
  summaryDictionary = {
    "Experiment"                : str(experimentName),
    "Seed"                      : str(seedRun["Name"]),
    "TargetSplit"               : str(splitFolderName),
    "NumSamples"                : int(len(sampleFrame)),
    "Tolerances"                : [float(tolerance) for tolerance in tolerances],
    "RegionIoUThreshold"        : float(regionIouThreshold),
    "DegenerateCounts"          : {key: int(value) for key, value in degenerateCounts.items()},
    "MeanBoundaryF1"            : meanBoundaryF1,
    "StdBoundaryF1"             : stdBoundaryF1,
    "MeanSurfaceDice"           : meanSurfaceDice,
    "MeanHausdorff95"           : ComputeFiniteMean(hausdorffValues),
    "MedianHausdorff95"         : float(np.median(finiteHausdorff)) if (len(finiteHausdorff) > 0) else float("nan"),
    "MeanAverageSurfaceDistance": ComputeFiniteMean(sampleFrame["AverageSurfaceDistance"].to_numpy(dtype=np.float64)),
    "MeanMatchedRatio"          : meanMatchedRatio,
    "MeanRegionAP"              : meanRegionAP,
    "MeanMatchedRegions"        : meanMatchedRegions,
    "MeanPredRegions"           : meanPredRegions,
    "MeanGtRegions"             : meanGtRegions,
    "ForegroundUnionNote"       : foregroundNote,
  }
  # Write the summary dictionary to the summary JSON file.
  with open(outputDir / "BoundarySummary.json", "w") as jsonFile:
    # Serialize the summary with the numpy-aware encoder.
    json.dump(summaryDictionary, jsonFile, indent=4, cls=NumpyEncoder)
  # Report the aggregated boundary summary of the seed run.
  fprint(
    f"Seed {seedRun['Name']}: mean boundary F1 at the strictest tolerance = {meanBoundaryF1[f'BoundaryF1@{toleranceLabels[0]}']:.4f}, mean Hausdorff95 = {summaryDictionary['MeanHausdorff95']:.4f}, mean matched ratio = {meanMatchedRatio:.4f}.")
  # Assemble the human-readable interpretation text of the seed run.
  interpretationLines = [
    "BOUNDARY AGREEMENT ANALYSIS - INTERPRETATION",
    "",
    f"Experiment: {experimentName} | Seed: {seedRun['Name']} | Split: {splitFolderName} | Samples: {len(sampleFrame)}",
    f"{foregroundNote}.",
    "",
    "The predicted and ground-truth label maps were binarized to the foreground union of the known class",
    "labels before every boundary computation. The boundary F1 was evaluated at every configured tolerance",
    "through the HMB ComputeBoundaryF1Score helper, whose dilationRatio parameter is a fraction of the",
    "geometric mask dimension sqrt(Height * Width): a tolerance of T pixels maps to dilationRatio =",
    "T / sqrt(Height * Width), so the helper erodes exactly T pixels of boundary thickness.",
    "",
    "Degenerate sample counts: " + str(degenerateCounts['BothEmpty']) + " pair(s) with two empty unions (trivial",
    "agreement on every boundary metric), " + str(degenerateCounts['OneEmpty']) + " pair(s) with exactly one empty",
    "union (complete disagreement with the conservative image-diagonal distance), and",
    str(degenerateCounts['DegenerateBoundary']) + " pair(s) where a helper failed on a non-empty mask (for",
    "example a fully-constant mask whose boundary is empty and whose surface distances are undefined).",
    "",
  ]
  # Append the sweep findings of the interpretation.
  interpretationLines.extend([
    "Mean boundary F1 across the tolerance sweep: " + ", ".join(
      f"{label} px = {meanBoundaryF1[f'BoundaryF1@{label}']:.4f}" for label in toleranceLabels) + ".",
    "Mean surface Dice across the tolerance sweep: " + ", ".join(
      f"{label} px = {meanSurfaceDice[f'SurfaceDice@{label}']:.4f}" for label in toleranceLabels) + ".",
    f"Mean Hausdorff95 = {summaryDictionary['MeanHausdorff95']:.4f} pixels and mean average surface distance = {summaryDictionary['MeanAverageSurfaceDistance']:.4f} pixels over the valid pairs.",
    "",
    f"The connected-region agreement at the IoU threshold {regionIouThreshold:g} gives a mean matched ratio of {meanMatchedRatio:.4f}",
    f"and a mean region agreement score of {meanRegionAP:.4f}, with mean region counts of {meanMatchedRegions:.2f} matched versus",
    f"{meanPredRegions:.2f} predicted and {meanGtRegions:.2f} ground-truth regions per sample. A matched ratio far below the",
    "region agreement score points at over-segmentation or under-segmentation of the connected components",
    "rather than boundary displacement; a rising boundary F1 tolerance sweep marks boundary placement",
    "errors, while a flat low sweep marks systematically misplaced or missing boundaries.",
  ])
  # Write the interpretation text next to the figures.
  with open(outputDir / "Interpretation.txt", "w") as textFile:
    # Write the assembled interpretation lines into the text file.
    textFile.write("\n".join(interpretationLines))
  # Free the rebuilt model before the next seed stream.
  del model
  # Collect the unreachable garbage of the freed model.
  gc.collect()
  # Print the completion message of the seed run.
  fprint(f"Boundary agreement analysis of {seedRun['Name']} complete. Results saved to {outputDir}")


# Define the main entry point of the phase.
def Main():
  # Initialize the argument parser of the phase.
  parser = argparse.ArgumentParser(description="Boundary Agreement Analysis")
  # Add the configuration file argument.
  parser.add_argument("--config", type=str, default="config.pytorch.yaml",
                      help="Path to the YAML or JSON configuration file")
  # Parse the command-line arguments.
  args = parser.parse_args()
  # Read the configuration file of the phase.
  config = ReadProjectConfig(args.config)
  # Apply the publication matplotlib style of the HMB package.
  UpdateMatplotlibSettings()
  # Resolve the base output directory of the experiment grid.
  baseOutputDir = str(Path(str(config.get("OutputDir", "Results"))).parent)
  # Report the results root being used.
  fprint(f"Getting the results from: {baseOutputDir}")
  # Resolve the target split of the boundary analysis.
  splitName = str(config.get("TargetSplit", "test"))
  # Normalize the split folder name of the target split.
  splitFolderName = splitName.lower().capitalize()
  # Report the split being analyzed.
  fprint(f"Using split \"{splitFolderName}\" for the boundary agreement analysis.")
  # Resolve the ranking metric of the reference experiment.
  statMetric = str(config.get("StatMetric", "Dice"))
  # Report the ranking metric being used.
  fprint(f"Using StatMetric \"{statMetric}\" for the reference experiment ranking.")
  # Extract the boundary agreement configuration section.
  boundaryConfig = config.get("BoundaryAgreement", {}) if (isinstance(config.get("BoundaryAgreement"), dict)) else {}
  # Read the tolerance sweep of the boundary F1 in pixels.
  tolerances = [float(tolerance) for tolerance in boundaryConfig.get("Tolerances", [1, 2, 3, 5])]
  # Read the IoU threshold of the connected-region matching.
  regionIouThreshold = float(boundaryConfig.get("RegionIoUThreshold", 0.5))
  # Read the figure resolution of the exported figures.
  figureDpi = int(boundaryConfig.get("Dpi", 720))
  # Resolve the computation device preference of the analysis.
  devicePreference = str(config.get("Device", "auto"))
  # Resolve the effective computation device (CUDA when available and requested automatically).
  device = ("cuda" if (torch.cuda.is_available()) else "cpu") if (devicePreference == "auto") else devicePreference
  # Report the resolved computation device.
  fprint(f"Using device: {device}")
  # Resolve the reference experiment of the analysis.
  experimentDir, bestRecord = ResolveReferenceExperiment(baseOutputDir, splitFolderName, statMetric)
  # Collect the usable seed runs of the reference experiment.
  seedRuns, candidateNames = CollectSeedRuns(experimentDir, splitFolderName)
  # Guard the absolute minimum of one usable seed run.
  if (len(seedRuns) == 0):
    # Fail loudly because the per-seed boundary analysis cannot run without a seed run.
    raise RuntimeError(
      f"No seed run of \"{experimentDir}\" carries ConfigUsed.yaml, BestModelCheckpoint.pth, and the {splitFolderName} evaluation metrics; discovered seed folders: {candidateNames if (len(candidateNames) > 0) else 'none'}.")
  # Report the usable seed runs of the analysis.
  fprint(f"Usable seed runs of the analysis: {[run['Name'] for run in seedRuns]}")
  # Read the task metadata of the first seed run.
  firstTaskMetadata = ReadTaskMetadata(seedRuns[0]["MetricsPath"])
  # Read the effective run configuration of the first seed run.
  firstRunConfig = ReadProjectConfig(str(seedRuns[0]["ConfigPath"]))
  # Build the analysis data pipeline of the recorded configuration without augmentation.
  pipeline = BuildAnalysisPipeline(firstRunConfig)
  # Resolve the order-preserving loader of the target split.
  splitLoader = ResolveOrderedSplitLoader(pipeline, splitName)
  # Guard the mismatch between the pipeline class labels and the recorded task metadata.
  if (sorted(pipeline.classLabels) != sorted(firstTaskMetadata["ClassLabels"])):
    # Report the class-label mismatch disclaimer.
    fprint(
      f"WARNING: The data pipeline resolved the class labels {pipeline.classLabels} while the recorded run used {firstTaskMetadata['ClassLabels']}; the recorded labels are used for the analysis.")
  # Iterate over every usable seed run of the experiment.
  for seedRun in seedRuns:
    # Read the task metadata of the current seed run.
    taskMetadata = ReadTaskMetadata(seedRun["MetricsPath"])
    # Analyze the current seed run end to end.
    AnalyzeSeedRun(seedRun, taskMetadata, splitLoader, device, tolerances, regionIouThreshold, figureDpi,
                   bestRecord["ExperimentName"], splitFolderName)
  # Shut down the loader workers of the analysis pipeline.
  pipeline.Shutdown()
  # Print the completion message of the phase.
  fprint(f"Boundary agreement analysis complete. Analyzed {[run['Name'] for run in seedRuns]} under {experimentDir}")


# Execute the main entry point when run as a script.
if (__name__ == "__main__"):
  # Print the phase startup banner.
  fprint("Starting the boundary agreement analysis script.")
  # Execute the phase.
  Main()

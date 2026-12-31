# ===============================================================================
# PHASE 13 - UNCERTAINTY DECOMPOSITION ANALYSIS.
# ===============================================================================
# Pixel-level aleatoric-versus-epistemic uncertainty decomposition of the seed ensemble of the reference experiment.
# The reference experiment is resolved exactly like the other analysis phases through RawResults.csv and the StatMetric key.
# Every seed model of the experiment is rebuilt from its recorded configuration and best checkpoint and streams the TargetSplit once.
# The per-pixel class probabilities of every seed form a deep ensemble over the identical aligned split.
# The canonical probability layout of the shared ComputePredictionFromLogits engine helper is (N, 2, H, W) for the binary task and (N, C, H, W) for the multi-class task.
# The decomposition splits the total predictive uncertainty of every pixel into its two components.
# The ALEATORIC component is the mean entropy of the individual seed distributions, the irreducible data noise the ensemble members agree on.
# It is computed as A(x) = (1 / S) * sum_s H[p_s(x)] with S the number of seed models.
# The EPISTEMIC component is the mutual information between the seed members and the label, the reducible model uncertainty that disappears when the members agree.
# It is computed as E(x) = H[(1 / S) * sum_s p_s(x)] - A(x).
# The total predictive uncertainty is the entropy of the ensemble-mean distribution T(x) = H[(1 / S) * sum_s p_s(x)], so the decomposition satisfies T(x) = A(x) + E(x).
# The non-negativity of the mutual information guarantees E(x) >= 0, and tiny negative values from the floating-point error are clipped to zero.
# The phase reports the per-sample decomposition table, the aleatoric-versus-epistemic landscape colored by the ensemble Dice, and the separation quality of the epistemic component against the ensemble errors.
# The separation uses a locally implemented Mann-Whitney U test through the normal approximation, documented at the helper.
# The most epistemically uncertain samples are exported together with their image, ground truth, ensemble prediction, and epistemic heatmap.
# All knobs come from the optional UncertaintyDecomposition section of config.pytorch.yaml, and every key defaults to a sensible value so the section can be omitted entirely.

# Import the argparse module for command-line interface.
import argparse  # Command-line parsing for the configuration path.
# Import the gc module for garbage collection between the seed streams.
import gc  # Garbage collection of the rebuilt seed models.
# Import the json module for the summary serialization.
import json  # JSON serialization of the uncertainty summary.
# Import the math module for the normal-approximation error function.
import math  # Complementary error function of the Mann-Whitney p-value.
# Import the sys module for the documented non-zero exit contract.
import sys  # Exit with a non-zero status when the ensemble is too small.
# Import the matplotlib plotting interface.
import matplotlib.pyplot as plt  # Figure rendering of the uncertainty artifacts.
# Import the numpy module for the numerical array operations.
import numpy as np  # Array storage and the entropy computations.
# Import the pandas module for the tabular outputs.
import pandas  # DataFrame export of the per-sample tables.
# Import the torch module for the seed-model inference.
import torch  # Tensor inference of the rebuilt seed models.
# Import the console printing helper of the HMB package.
from HMB.LoggingHelper import fprint  # Console reporting of every phase step.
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
from Phase1_PyTorchUNetSegmentationPipeline import ComputePredictionFromLogits  # Canonical probability and label maps.
# Import the shared per-sample metric block of the frozen pipeline engine.
from Phase1_PyTorchUNetSegmentationPipeline import \
  ComputeSampleMetrics  # Per-sample Dice of the seed and ensemble predictions.
# Import the shared image and mask loader of the frozen pipeline engine.
from Phase1_PyTorchUNetSegmentationPipeline import \
  LoadSegmentationPair  # Display image loading of the exported samples.
# Import the shared data pipeline of the frozen pipeline engine.
from Phase1_PyTorchUNetSegmentationPipeline import \
  PyTorchSegmentationDataPipeline  # Alignment of the TargetSplit loader.
# Import the shared overlay renderer of the frozen pipeline engine.
from Phase1_PyTorchUNetSegmentationPipeline import \
  RenderSegmentationOverlay  # Class-palette rendering of the label maps.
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


# Collect the usable seed runs of the experiment for the ensemble analysis.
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


# Stream the TargetSplit once through one seed model and collect its predictions.
def StreamSeedPredictions(model, splitLoader, taskMetadata, device, seedName):
  '''
  Stream the split once and collect the per-pixel probabilities, per-sample Dice, and ground truth.
  '''
  # Initialize the collector of the per-batch probability arrays.
  probabilityBatches = []
  # Initialize the collector of the per-sample Dice values of the seed.
  diceValues = []
  # Initialize the collector of the per-sample ground-truth label maps.
  groundTruthMaps = []
  # Initialize the running sample index of the stream.
  sampleIndex = 0
  # Disable the gradient computation of the inference stream.
  with torch.no_grad():
    # Iterate over the split batches with a progress bar.
    for inputs, masks in tqdm(splitLoader, desc=f"Streaming seed {seedName}", leave=False):
      # Move the input batch to the target device.
      inputs = inputs.to(device)
      # Run the forward pass of the seed model.
      logits = model(inputs)
      # Convert the logits into the canonical probability and label maps.
      probabilities, labelMaps = ComputePredictionFromLogits(logits, taskMetadata["TaskMode"])
      # Move the ground-truth masks to the numpy layout.
      maskNumpy = masks.numpy()
      # Iterate over every sample of the current batch.
      for batchIdx in range(labelMaps.shape[0]):
        # Resolve the predicted label map of the current sample.
        predMap = labelMaps[batchIdx]
        # Resolve the ground-truth label map of the current sample.
        gtMap = maskNumpy[batchIdx]
        # Compute the per-sample metric block of the pair through the engine helper.
        sampleMetrics = ComputeSampleMetrics(predMap, gtMap, taskMetadata["ClassLabels"], taskMetadata["TaskMode"])
        # Collect the per-sample Dice of the current seed.
        diceValues.append(float(sampleMetrics["Dice"]))
        # Collect the ground-truth label map of the current sample.
        groundTruthMaps.append(gtMap.astype(np.int64))
        # Advance the running sample index of the stream.
        sampleIndex += 1
      # Collect the probability batch of the stream.
      probabilityBatches.append(probabilities)
  # Concatenate the probability batches into the seed tensor.
  seedProbabilities = np.concatenate(probabilityBatches, axis=0).astype(np.float32)
  # Stack the ground-truth label maps of the stream.
  groundTruthStack = np.stack(groundTruthMaps, axis=0)
  # Convert the per-sample Dice values into an array.
  seedDice = np.asarray(diceValues, dtype=np.float64)
  # Report the completion of the stream.
  fprint(f"Seed {seedName}: streamed {sampleIndex} sample(s) with probability layout {seedProbabilities.shape}.")
  # Return the seed probabilities, the per-sample Dice, and the ground-truth stack.
  return seedProbabilities, seedDice, groundTruthStack


# Compute the per-pixel Shannon entropy of a class-probability tensor.
def ComputePixelEntropy(classProbabilities):
  '''
  Compute the natural-logarithm entropy over the class axis of every pixel.
  '''
  # Convert the probabilities to the double-precision layout for the entropy stability.
  probabilities = np.asarray(classProbabilities, dtype=np.float64)
  # Resolve the positivity mask of the logarithm guard.
  positiveMask = (probabilities > 0.0)
  # Compute the per-pixel entropy with the zero-times-log-zero convention of zero contribution.
  entropyMaps = -np.sum(np.where(positiveMask, probabilities * np.log(np.where(positiveMask, probabilities, 1.0)), 0.0),
                        axis=1)
  # Return the per-pixel entropy maps of the tensor.
  return entropyMaps


# Compute the Mann-Whitney U statistic through the normal approximation.
def ComputeMannWhitneyU(sampleA, sampleB):
  '''
  Compute the two-sided Mann-Whitney U test without any external dependency.

  The implementation follows the classical normal approximation with the tie
  correction: the pooled samples are ranked with average ranks for ties, the U
  statistic of the first sample is U1 = R1 - n1 * (n1 + 1) / 2 with R1 the rank
  sum of the first sample, and the standardized statistic is
  z = (U1 - n1 * n2 / 2) / sqrt((n1 * n2 / 12) * ((n + 1) - sum(t^3 - t) / (n * (n - 1))))
  with t running over the sizes of the tie groups. The two-sided p-value is
  the complementary error function erfc(|z| / sqrt(2)), the exact normal
  approximation of two times the upper tail.
  '''
  # Convert the first sample into a double-precision array.
  valuesA = np.asarray(sampleA, dtype=np.float64)
  # Convert the second sample into a double-precision array.
  valuesB = np.asarray(sampleB, dtype=np.float64)
  # Resolve the sample sizes of the two groups.
  numA = int(valuesA.size)
  # Resolve the second group size.
  numB = int(valuesB.size)
  # Return None when either group is empty so the caller reports the test as not estimable.
  if ((numA == 0) or (numB == 0)):
    # Signal the not-estimable case to the caller.
    return None
  # Pool the two samples into the joint ranking vector.
  pooled = np.concatenate([valuesA, valuesB])
  # Resolve the total pooled size.
  numTotal = int(pooled.size)
  # Sort the pooled values and keep the permutation for the rank assignment.
  order = np.argsort(pooled, kind="mergesort")
  # Resolve the sorted pooled values.
  sortedValues = pooled[order]
  # Initialize the average-rank vector of the pooled samples.
  ranks = np.zeros(numTotal, dtype=np.float64)
  # Initialize the running position of the tie-group scan.
  position = 0
  # Scan every tie group of the sorted pooled values.
  while (position < numTotal):
    # Resolve the end position of the current tie group.
    groupEnd = position
    # Extend the tie group while the next value equals the current value.
    while ((groupEnd + 1 < numTotal) and (sortedValues[groupEnd + 1] == sortedValues[position])):
      # Advance the end position of the tie group.
      groupEnd += 1
    # Compute the one-based average rank of the tie group.
    averageRank = 0.5 * (position + groupEnd) + 1.0
    # Assign the average rank to every member of the tie group.
    ranks[order[position:groupEnd + 1]] = averageRank
    # Advance the running position behind the tie group.
    position = groupEnd + 1
  # Compute the rank sum of the first sample.
  rankSumA = float(np.sum(ranks[:numA]))
  # Compute the U statistic of the first sample.
  uStatistic = rankSumA - numA * (numA + 1.0) / 2.0
  # Resolve the sizes of the tie groups of the pooled values.
  _, tieCounts = np.unique(sortedValues, return_counts=True)
  # Compute the tie-correction term of the variance.
  tieTerm = float(np.sum(tieCounts.astype(np.float64) ** 3 - tieCounts.astype(np.float64))) / (
    numTotal * (numTotal - 1.0)) if (numTotal > 1) else 0.0
  # Compute the tie-corrected variance of the U statistic.
  variance = (numA * numB / 12.0) * ((numTotal + 1.0) - tieTerm)
  # Guard the fully degenerate case of identical values in both groups.
  if (variance <= 0.0):
    # Assemble the degenerate result without a standardized statistic.
    return {"U": float(uStatistic), "Z": None, "P": None, "NumA": numA, "NumB": numB}
  # Compute the standardized normal-approximation statistic.
  zStatistic = (uStatistic - numA * numB / 2.0) / math.sqrt(variance)
  # Compute the two-sided p-value through the complementary error function.
  pValue = math.erfc(abs(zStatistic) / math.sqrt(2.0))
  # Assemble the test result bundle.
  return {"U": float(uStatistic), "Z": float(zStatistic), "P": float(pValue), "NumA": numA, "NumB": numB}


# Plot the aleatoric-versus-epistemic landscape colored by the ensemble Dice.
def PlotUncertaintyLandscape(aleatoricValues, epistemicValues, ensembleDiceValues, outputDir, dpi):
  '''
  Render the per-sample aleatoric-versus-epistemic scatter colored by the ensemble Dice.
  '''
  # Create the landscape figure.
  figure, axis = plt.subplots(figsize=(8.0, 6.0))
  # Draw the per-sample scatter colored by the ensemble Dice.
  scatterHandle = axis.scatter(aleatoricValues, epistemicValues, c=ensembleDiceValues, cmap="viridis", s=30, alpha=0.85,
                               edgecolor="black", linewidth=0.3)
  # Attach the colorbar of the ensemble Dice encoding.
  colorBar = figure.colorbar(scatterHandle, ax=axis)
  # Label the colorbar of the landscape.
  colorBar.set_label("Ensemble Dice")
  # Set the axis labels and title of the landscape.
  axis.set_xlabel("Mean aleatoric uncertainty (nats per pixel)")
  # Set the y-axis label of the landscape.
  axis.set_ylabel("Mean epistemic uncertainty (nats per pixel)")
  # Set the title of the landscape.
  axis.set_title("Aleatoric vs epistemic uncertainty per sample")
  # Add a light grid for readability.
  axis.grid(True, linestyle="--", alpha=0.6)
  # Tighten the layout of the figure.
  figure.tight_layout()
  # Save the figure to the output directory.
  figure.savefig(Path(outputDir) / "UncertaintyLandscape.png", dpi=dpi, bbox_inches="tight")
  # Close the figure to free the memory.
  plt.close(figure)
  # Report the completion of the figure.
  fprint(f"Uncertainty landscape saved to {outputDir}")


# Plot the epistemic separation between the correctly and incorrectly segmented samples.
def PlotEpistemicSeparation(correctEpistemic, incorrectEpistemic, separationStats, outputDir, dpi):
  '''
  Render the mean epistemic uncertainty of the correct and incorrect sample groups.
  '''
  # Create the separation figure with the extra width the two-line tick labels need.
  figure, axis = plt.subplots(figsize=(9.2, 5.6))
  # Resolve the group labels of the two bars wrapped onto two lines so they never collide.
  groupLabels = ["Correct\n(EnsembleDice >= 0.5)", "Incorrect\n(EnsembleDice < 0.5)"]
  # Collect the mean epistemic uncertainty of every group.
  groupMeans = [float(np.mean(correctEpistemic)) if (len(correctEpistemic) > 0) else 0.0,
                float(np.mean(incorrectEpistemic)) if (len(incorrectEpistemic) > 0) else 0.0]
  # Collect the standard deviation of the epistemic uncertainty of every group.
  groupStds = [float(np.std(correctEpistemic)) if (len(correctEpistemic) > 0) else 0.0,
               float(np.std(incorrectEpistemic)) if (len(incorrectEpistemic) > 0) else 0.0]
  # Draw the grouped bars of the two sample groups.
  axis.bar(groupLabels, groupMeans, yerr=groupStds, width=0.5, color=["#55A868", "#C44E52"], alpha=0.9, capsize=6,
           edgecolor="black", linewidth=0.6)
  # Resolve the tallest bar-plus-whisker extent of the two groups.
  topExtent = max([groupMeans[groupIdx] + groupStds[groupIdx] for groupIdx in range(len(groupLabels))] + [1e-6])
  # Reserve explicit headroom above the tallest bar so the count annotations never collide with the title block.
  axis.set_ylim(0.0, topExtent * 1.22 + 0.002)
  # Annotate every bar with its sample count.
  for groupIdx, groupLabel in enumerate(groupLabels):
    # Resolve the sample count of the current group.
    groupCount = len(correctEpistemic) if (groupIdx == 0) else len(incorrectEpistemic)
    # Place the sample-count annotation above the current bar whisker.
    axis.text(groupIdx, groupMeans[groupIdx] + groupStds[groupIdx] + topExtent * 0.03, f"n={groupCount}", ha="center",
              va="bottom", fontsize=9)
  # Resolve the annotation text of the statistical comparison.
  if (separationStats is not None):
    # Format the Mann-Whitney result of the two populated groups.
    annotationText = f"Mann-Whitney U = {separationStats['U']:.2f} | Z = {separationStats['Z']:.3f} | p = {separationStats['P']:.4f}"
  else:
    # Report the not-estimable case of an empty group.
    annotationText = "Separation not estimable (one group is empty or degenerate)"
  # Add the statistical annotation to the figure with the padding the two-line title block needs.
  axis.set_title(f"Epistemic uncertainty of correct vs incorrect samples\n{annotationText}", fontsize=11, pad=14.0)
  # Set the axis labels of the separation figure.
  axis.set_ylabel("Mean epistemic uncertainty (nats per pixel)")
  # Add a light grid for readability.
  axis.grid(True, axis="y", linestyle="--", alpha=0.6)
  # Keep the two-line tick labels clear of the axes edge.
  axis.tick_params(axis="x", pad=4)
  # Tighten the layout of the figure.
  figure.tight_layout()
  # Save the figure to the output directory.
  figure.savefig(Path(outputDir) / "EpistemicSeparation.png", dpi=dpi, bbox_inches="tight")
  # Close the figure to free the memory.
  plt.close(figure)
  # Report the completion of the figure.
  fprint(f"Epistemic separation figure saved to {outputDir}")


# Plot the four-panel uncertainty figure of one exported sample.
def PlotUncertainSampleFigure(sampleName, displayImage, gtMap, ensemblePredMap, epistemicMap, epistemicVmax,
                              classLabels, outputDir, dpi):
  '''
  Render the image, ground truth, ensemble prediction, and epistemic heatmap of one sample.
  '''
  # Create the four-panel figure of the sample.
  figure, axes = plt.subplots(1, 4, figsize=(16.0, 4.4))
  # Draw the source image of the sample in the first panel.
  axes[0].imshow(np.clip(displayImage, 0.0, 1.0))
  # Title the source image panel.
  axes[0].set_title(f"Image: {sampleName}")
  # Render the ground-truth overlay through the engine palette.
  gtOverlay = RenderSegmentationOverlay(displayImage, gtMap, classLabels, alpha=0.45)
  # Draw the ground-truth overlay in the second panel.
  axes[1].imshow(np.clip(gtOverlay, 0.0, 1.0))
  # Title the ground-truth panel.
  axes[1].set_title("Ground truth")
  # Render the ensemble-prediction overlay through the engine palette.
  predOverlay = RenderSegmentationOverlay(displayImage, ensemblePredMap, classLabels, alpha=0.45)
  # Draw the ensemble-prediction overlay in the third panel.
  axes[2].imshow(np.clip(predOverlay, 0.0, 1.0))
  # Title the ensemble-prediction panel.
  axes[2].set_title("Ensemble prediction")
  # Draw the epistemic heatmap in the fourth panel with the split-wide value range.
  heatHandle = axes[3].imshow(epistemicMap, cmap="magma", vmin=0.0, vmax=max(epistemicVmax, 1e-8))
  # Title the epistemic-heatmap panel.
  axes[3].set_title("Epistemic uncertainty")
  # Attach the colorbar of the epistemic encoding.
  colorBar = figure.colorbar(heatHandle, ax=axes[3], fraction=0.046, pad=0.03)
  # Label the colorbar of the heatmap.
  colorBar.set_label("Mutual information (nats)")
  # Remove the axis ticks of every panel for a clean image display.
  for panelAxis in axes:
    # Turn off the axis frame of the current panel.
    panelAxis.set_axis_off()
  # Tighten the layout of the figure.
  figure.tight_layout()
  # Save the figure into the UncertainSamples subfolder.
  figure.savefig(Path(outputDir) / f"{sampleName}_UncertaintyPanel.png", dpi=dpi, bbox_inches="tight")
  # Close the figure to free the memory.
  plt.close(figure)
  # Report the completion of the sample figure.
  fprint(f"Uncertainty panel of {sampleName} saved to {outputDir}")


# Define the main entry point of the phase.
def Main():
  # Initialize the argument parser of the phase.
  parser = argparse.ArgumentParser(description="Uncertainty Decomposition Analysis")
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
  # Resolve the target split of the uncertainty analysis.
  splitName = str(config.get("TargetSplit", "test"))
  # Normalize the split folder name of the target split.
  splitFolderName = splitName.lower().capitalize()
  # Report the split being analyzed.
  fprint(f"Using split \"{splitFolderName}\" for the uncertainty decomposition analysis.")
  # Resolve the ranking metric of the reference experiment.
  statMetric = str(config.get("StatMetric", "Dice"))
  # Report the ranking metric being used.
  fprint(f"Using StatMetric \"{statMetric}\" for the reference experiment ranking.")
  # Extract the uncertainty decomposition configuration section.
  uncertaintyConfig = config.get("UncertaintyDecomposition", {}) if (
    isinstance(config.get("UncertaintyDecomposition"), dict)) else {}
  # Read the number of exported most-uncertain samples.
  topUncertainSamples = int(uncertaintyConfig.get("TopUncertainSamples", 20))
  # Read the figure resolution of the exported figures.
  figureDpi = int(uncertaintyConfig.get("Dpi", 720))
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
  # Guard the deep-ensemble requirement of the phase.
  if (len(seedRuns) < 2):
    # Report the insufficient-ensemble failure with every discovered seed folder.
    fprint(
      f"ERROR: The uncertainty decomposition requires at least two seed runs carrying ConfigUsed.yaml, BestModelCheckpoint.pth, and the {splitFolderName} evaluation metrics under \"{experimentDir}\".")
    # List the discovered seed folders of the experiment.
    fprint(f"Discovered seed folders: {candidateNames if (len(candidateNames) > 0) else 'none'}")
    # List the seed folders that satisfied every requirement.
    fprint(f"Usable seed runs: {[run['Name'] for run in seedRuns]}")
    # Exit with the documented non-zero status code of the contract.
    sys.exit(1)
  # Report the usable seed runs of the ensemble.
  fprint(f"Usable seed runs of the ensemble: {[run['Name'] for run in seedRuns]}")
  # Read the task metadata of the first seed run.
  taskMetadata = ReadTaskMetadata(seedRuns[0]["MetricsPath"])
  # Report the resolved task metadata of the ensemble.
  fprint(
    f"Task mode: {taskMetadata['TaskMode']} | Classes: {taskMetadata['ClassNames']} | Labels: {taskMetadata['ClassLabels']} | Channels: {taskMetadata['NumClasses']}")
  # Read the effective run configuration of the first seed run.
  firstRunConfig = ReadProjectConfig(str(seedRuns[0]["ConfigPath"]))
  # Build the analysis data pipeline of the recorded configuration without augmentation.
  pipeline = BuildAnalysisPipeline(firstRunConfig)
  # Resolve the order-preserving loader of the target split.
  splitLoader = ResolveOrderedSplitLoader(pipeline, splitName)
  # Resolve the sample names of the target split through the dataset file list.
  sampleNames = [Path(imageFile).stem for imageFile in splitLoader.dataset.imageFiles]
  # Report the aligned sample names of the analysis.
  fprint(f"Aligned samples of the {splitFolderName} split: {sampleNames}")
  # Guard the mismatch between the pipeline class labels and the recorded task metadata.
  if (sorted(pipeline.classLabels) != sorted(taskMetadata["ClassLabels"])):
    # Report the class-label mismatch disclaimer.
    fprint(
      f"WARNING: The data pipeline resolved the class labels {pipeline.classLabels} while the recorded run used {taskMetadata['ClassLabels']}; the recorded labels are used for the analysis.")
  # Initialize the collector of the per-seed probability tensors.
  seedProbabilities = []
  # Initialize the collector of the per-seed Dice arrays.
  seedDiceValues = []
  # Initialize the ground-truth stack slot of the aligned split.
  groundTruthStack = None
  # Iterate over every usable seed run of the ensemble.
  for seedRun in seedRuns:
    # Report the seed run being processed.
    fprint(f"Processing seed run: {seedRun['Name']}")
    # Rebuild the seed model from its recorded configuration and best checkpoint.
    model = RebuildSeedModel(seedRun, taskMetadata, device)
    # Stream the target split once through the rebuilt seed model.
    probabilities, seedDice, currentGroundTruth = StreamSeedPredictions(model, splitLoader, taskMetadata, device,
                                                                        seedRun["Name"])
    # Validate the identical ground truth of the streamed split.
    if (groundTruthStack is None):
      # Adopt the ground-truth stack of the first seed run.
      groundTruthStack = currentGroundTruth
    else:
      # Guard the misaligned ground truth across the seed runs.
      if (not np.array_equal(groundTruthStack, currentGroundTruth)):
        # Fail loudly because the ensemble requires the identical aligned split.
        raise RuntimeError(
          "The seed runs do not share the identical ground truth of the aligned split; the ensemble decomposition is undefined.")
    # Collect the per-seed probability tensor of the ensemble.
    seedProbabilities.append(probabilities)
    # Collect the per-seed Dice array of the ensemble.
    seedDiceValues.append(seedDice)
    # Free the rebuilt model before the next seed stream.
    del model
    # Collect the unreachable garbage of the freed model.
    gc.collect()
  # Stack the per-seed probability tensors into the ensemble tensor.
  ensembleProbabilities = np.stack(seedProbabilities, axis=0)
  # Stack the per-seed Dice arrays into the ensemble Dice matrix.
  seedDiceMatrix = np.stack(seedDiceValues, axis=0)
  # Compute the ensemble-mean distribution of every pixel.
  meanProbabilities = np.mean(ensembleProbabilities, axis=0)
  # Compute the total predictive uncertainty of every pixel (the entropy of the ensemble-mean distribution).
  totalEntropyMaps = ComputePixelEntropy(meanProbabilities)
  # Compute the per-seed entropy maps of the ensemble tensor.
  seedEntropyMaps = np.stack([ComputePixelEntropy(seedTensor) for seedTensor in seedProbabilities], axis=0)
  # Compute the aleatoric component of every pixel (the mean seed entropy).
  aleatoricMaps = np.mean(seedEntropyMaps, axis=0)
  # Compute the epistemic component of every pixel (the mutual information, clipped at zero against the floating-point error).
  epistemicMaps = np.clip(totalEntropyMaps - aleatoricMaps, 0.0, None)
  # Compute the per-sample means of the three uncertainty components.
  meanTotalUncertainty = np.mean(totalEntropyMaps, axis=(1, 2))
  # Compute the per-sample mean aleatoric uncertainty.
  meanAleatoric = np.mean(aleatoricMaps, axis=(1, 2))
  # Compute the per-sample mean epistemic uncertainty.
  meanEpistemic = np.mean(epistemicMaps, axis=(1, 2))
  # Compute the per-sample mean Dice across the seed models.
  meanDice = np.mean(seedDiceMatrix, axis=0)
  # Compute the ensemble label maps as the per-pixel argmax of the ensemble-mean distribution.
  ensembleLabelMaps = np.argmax(meanProbabilities, axis=1).astype(np.int64)
  # Initialize the collector of the per-sample ensemble Dice values.
  ensembleDiceValues = []
  # Iterate over every aligned sample of the split.
  for sampleIdx in range(ensembleLabelMaps.shape[0]):
    # Compute the per-sample metric block of the ensemble prediction.
    ensembleMetrics = ComputeSampleMetrics(ensembleLabelMaps[sampleIdx], groundTruthStack[sampleIdx],
                                           taskMetadata["ClassLabels"], taskMetadata["TaskMode"])
    # Collect the ensemble Dice of the current sample.
    ensembleDiceValues.append(float(ensembleMetrics["Dice"]))
  # Convert the ensemble Dice values into an array.
  ensembleDice = np.asarray(ensembleDiceValues, dtype=np.float64)
  # Assemble the per-sample decomposition rows.
  sampleRows = []
  # Iterate over every aligned sample of the split.
  for sampleIdx in range(len(sampleNames)):
    # Append the per-sample decomposition row.
    sampleRows.append(
      {"SampleName"   : sampleNames[sampleIdx], "MeanTotalUncertainty": float(meanTotalUncertainty[sampleIdx]),
       "MeanAleatoric": float(meanAleatoric[sampleIdx]), "MeanEpistemic": float(meanEpistemic[sampleIdx]),
       "MeanDice"     : float(meanDice[sampleIdx]), "EnsembleDice": float(ensembleDice[sampleIdx])})
  # Convert the per-sample rows into a DataFrame.
  sampleFrame = pandas.DataFrame(sampleRows)
  # Resolve the output directory of the phase.
  outputDir = Path(experimentDir) / "UncertaintyDecomposition"
  # Create the output directory of the phase.
  outputDir.mkdir(parents=True, exist_ok=True)
  # Export the per-sample decomposition table.
  sampleFrame.to_csv(outputDir / "UncertaintyDecomposition.csv", index=False)
  # Report the export of the decomposition table.
  fprint(f"Per-sample decomposition table saved to {outputDir / 'UncertaintyDecomposition.csv'}")
  # Plot the aleatoric-versus-epistemic landscape of the samples.
  PlotUncertaintyLandscape(meanAleatoric, meanEpistemic, ensembleDice, outputDir, figureDpi)
  # Resolve the correct-sample mask through the documented ensemble Dice threshold.
  correctMask = (ensembleDice >= 0.5)
  # Collect the epistemic values of the correctly segmented samples.
  correctEpistemic = meanEpistemic[correctMask]
  # Collect the epistemic values of the incorrectly segmented samples.
  incorrectEpistemic = meanEpistemic[~correctMask]
  # Compute the Mann-Whitney comparison of the two groups when both are populated.
  separationStats = ComputeMannWhitneyU(incorrectEpistemic, correctEpistemic) if (
    (len(correctEpistemic) > 0) and (len(incorrectEpistemic) > 0)) else None
  # Plot the epistemic separation figure of the two groups.
  PlotEpistemicSeparation(correctEpistemic, incorrectEpistemic, separationStats, outputDir, figureDpi)
  # Report the separation comparison to the console.
  if (separationStats is not None):
    # Report the computed Mann-Whitney comparison of the groups.
    fprint(
      f"Epistemic separation: incorrect mean = {np.mean(incorrectEpistemic):.6f} nats, correct mean = {np.mean(correctEpistemic):.6f} nats, U = {separationStats['U']:.2f}, p = {separationStats['P']:.4f}.")
  else:
    # Report the not-estimable separation disclaimer.
    fprint("Epistemic separation not estimable: one of the two ensemble-Dice groups is empty.")
  # Resolve the most epistemically uncertain samples in descending order.
  topOrder = np.argsort(-meanEpistemic)[:topUncertainSamples]
  # Assemble the rows of the exported most-uncertain sample list.
  topRows = [sampleRows[sampleIdx] for sampleIdx in topOrder]
  # Convert the most-uncertain rows into a DataFrame.
  topFrame = pandas.DataFrame(topRows)
  # Export the most-uncertain sample list.
  topFrame.to_csv(outputDir / "UncertainSamples.csv", index=False)
  # Report the export of the most-uncertain list.
  fprint(f"Top {len(topRows)} most epistemically uncertain samples exported to {outputDir / 'UncertainSamples.csv'}")
  # Resolve the export subfolder of the per-sample uncertainty panels.
  samplesDir = outputDir / "UncertainSamples"
  # Create the export subfolder of the sample panels.
  samplesDir.mkdir(parents=True, exist_ok=True)
  # Resolve the split-wide maximum of the epistemic maps for a comparable heatmap range.
  epistemicVmax = float(np.max(epistemicMaps)) if (epistemicMaps.size > 0) else 0.0
  # Iterate over the first five most epistemically uncertain samples.
  for sampleIdx in topOrder[:5]:
    # Resolve the source image path of the current sample.
    imagePath = splitLoader.dataset.imageFiles[sampleIdx]
    # Resolve the source mask path of the current sample.
    maskPath = splitLoader.dataset.maskFiles[sampleIdx]
    # Load the display image of the current sample at the analysis resolution.
    displayImage, _ = LoadSegmentationPair(imagePath, maskPath, int(firstRunConfig.get("ImageSize", 256)), 3)
    # Render the four-panel uncertainty figure of the current sample.
    PlotUncertainSampleFigure(sampleNames[sampleIdx], displayImage, groundTruthStack[sampleIdx],
                              ensembleLabelMaps[sampleIdx], epistemicMaps[sampleIdx], epistemicVmax,
                              taskMetadata["ClassLabels"], samplesDir, figureDpi)
  # Assemble the summary dictionary with CamelCase keys.
  summaryDictionary = {
    "Experiment"          : str(bestRecord["ExperimentName"]),
    "TargetSplit"         : splitFolderName,
    "Seeds"               : [run["Name"] for run in seedRuns],
    "NumSamples"          : int(len(sampleNames)),
    "TaskMode"            : taskMetadata["TaskMode"],
    "ClassNames"          : taskMetadata["ClassNames"],
    "ClassLabels"         : taskMetadata["ClassLabels"],
    "MeanTotalUncertainty": float(np.mean(meanTotalUncertainty)) if (len(meanTotalUncertainty) > 0) else 0.0,
    "MeanAleatoric"       : float(np.mean(meanAleatoric)) if (len(meanAleatoric) > 0) else 0.0,
    "MeanEpistemic"       : float(np.mean(meanEpistemic)) if (len(meanEpistemic) > 0) else 0.0,
    "MeanSeedDice"        : float(np.mean(meanDice)) if (len(meanDice) > 0) else 0.0,
    "MeanEnsembleDice"    : float(np.mean(ensembleDice)) if (len(ensembleDice) > 0) else 0.0,
    "EpistemicSeparation" : {
      "CorrectGroupSize"      : int(len(correctEpistemic)),
      "IncorrectGroupSize"    : int(len(incorrectEpistemic)),
      "CorrectMeanEpistemic"  : float(np.mean(correctEpistemic)) if (len(correctEpistemic) > 0) else None,
      "IncorrectMeanEpistemic": float(np.mean(incorrectEpistemic)) if (len(incorrectEpistemic) > 0) else None,
      "MannWhitneyU"          : (separationStats["U"] if (separationStats is not None) else None),
      "ZStatistic"            : (separationStats["Z"] if (separationStats is not None) else None),
      "PValue"                : (separationStats["P"] if (separationStats is not None) else None),
    },
    "TopEpistemicSamples" : topRows,
  }
  # Write the summary dictionary to the summary JSON file.
  with open(outputDir / "UncertaintySummary.json", "w") as jsonFile:
    # Serialize the summary with the numpy-aware encoder.
    json.dump(summaryDictionary, jsonFile, indent=4, cls=NumpyEncoder)
  # Report the aggregated decomposition summary.
  fprint(
    f"Aggregated uncertainty across {len(seedRuns)} seed run(s): mean total = {np.mean(meanTotalUncertainty):.6f} nats, aleatoric = {np.mean(meanAleatoric):.6f} nats, epistemic = {np.mean(meanEpistemic):.6f} nats.")
  # Assemble the human-readable interpretation text of the phase.
  interpretationLines = [
    "UNCERTAINTY DECOMPOSITION ANALYSIS - INTERPRETATION",
    "",
    f"Experiment: {bestRecord['ExperimentName']} | Split: {splitFolderName} | Seeds: {[run['Name'] for run in seedRuns]}",
    f"Task mode: {taskMetadata['TaskMode']} with classes {taskMetadata['ClassNames']} (labels {taskMetadata['ClassLabels']}).",
    "",
    "The seed ensemble of the reference experiment was streamed over the aligned target split and the",
    "per-pixel class probabilities of every seed model were decomposed into the aleatoric component",
    "(the mean entropy of the individual seed distributions, the irreducible data noise) and the",
    "epistemic component (the mutual information between the seed members and the label, the reducible",
    "model uncertainty). The total predictive uncertainty is the entropy of the ensemble-mean",
    "distribution and equals the sum of the two components at every pixel.",
    "",
    f"Across {len(sampleNames)} sample(s) the mean total uncertainty is {np.mean(meanTotalUncertainty):.6f} nats per pixel,",
    f"split into {np.mean(meanAleatoric):.6f} nats of aleatoric uncertainty and {np.mean(meanEpistemic):.6f} nats of epistemic uncertainty.",
    f"The mean per-seed Dice is {np.mean(meanDice):.4f} and the mean ensemble Dice (the argmax of the ensemble-mean",
    f"distribution) is {np.mean(ensembleDice):.4f}.",
    "",
  ]
  # Append the separation finding of the epistemic component.
  if (separationStats is not None):
    # Describe the computed separation comparison.
    interpretationLines.append(
      f"The epistemic component separates the ensemble errors: the {len(incorrectEpistemic)} incorrectly segmented")
    # Continue the separation description with the group statistics.
    interpretationLines.append(
      f"sample(s) carry a mean epistemic uncertainty of {np.mean(incorrectEpistemic):.6f} nats versus {np.mean(correctEpistemic):.6f} nats for the {len(correctEpistemic)} correct")
    # Close the separation description with the test result.
    interpretationLines.append(
      f"sample(s); the Mann-Whitney U test through the normal approximation gives U = {separationStats['U']:.2f}, p = {separationStats['P']:.4f}.")
  else:
    # Describe the not-estimable separation case.
    interpretationLines.append(
      "The epistemic separation was not estimable because one of the two ensemble-Dice groups is empty;")
    # Explain the meaning of the degenerate case.
    interpretationLines.append(
      "when every sample sits on one side of the EnsembleDice >= 0.5 threshold the ranking comparison has no contrast.")
  # Append the top-sample paragraph of the interpretation.
  interpretationLines.extend([
    "",
    f"The {len(topRows)} most epistemically uncertain sample(s) (capped at the configured TopUncertainSamples = {topUncertainSamples}) are listed in",
    "UncertainSamples.csv, and the five most uncertain among them carry a four-panel figure (image, ground",
    "truth, ensemble prediction, and the epistemic heatmap under a shared color range) in the",
    "UncertainSamples subfolder. Samples with a high epistemic component are the ones where the seed",
    "models disagree the most; they are the first candidates for additional labels, longer training, or",
    "manual annotation review, while a dominant aleatoric component points at irreducible image noise.",
  ])
  # Write the interpretation text next to the figures.
  with open(outputDir / "Interpretation.txt", "w") as textFile:
    # Write the assembled interpretation lines into the text file.
    textFile.write("\n".join(interpretationLines))
  # Shut down the loader workers of the analysis pipeline.
  pipeline.Shutdown()
  # Print the completion message of the phase.
  fprint(f"Uncertainty decomposition analysis complete. Results saved to {outputDir}")


# Execute the main entry point when run as a script.
if (__name__ == "__main__"):
  # Print the phase startup banner.
  fprint("Starting the uncertainty decomposition analysis script.")
  # Execute the phase.
  Main()

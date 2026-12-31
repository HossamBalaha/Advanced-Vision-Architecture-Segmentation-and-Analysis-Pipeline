# ===============================================================================
# PHASE 16 - ACCURACY-EFFICIENCY PARETO FRONT ANALYSIS.
# ===============================================================================
# Cross-model trade-off analysis continuing from the inference-efficiency profiling of Phase 9.
# The phase merges two inputs for every model of the grid.
# The accuracy input is the cross-seed distribution of RawResults.csv on the TargetSplit.
# It aggregates the mean and the standard deviation of the StatMetric objective mapped to its raw column.
# The mapping is Dice to MeanDice, IoU to MeanIoU, F1 to Weighted F1, and PixelAccuracy to Micro Accuracy, with MeanDice as the fallback column.
# The efficiency input is the Phase 9 table EfficiencyProfiling.csv.
# When that table is missing, or a model of the grid is absent from it, the SAME profiling protocol runs inline through the self-contained helpers of this file instead of failing.
# The merged table powers three analyses.
# First analysis: the Pareto front of the accuracy against every configured efficiency dimension.
# A model is dominated when another model reaches at least the same accuracy while consuming at most the same cost with at least one strict improvement.
# Second analysis: the efficiency-ratio rankings of the models (the metric per millisecond, per GFLOP, per million parameters, and per memory megabyte).
# Third analysis: the trade-off figures with the front members highlighted and connected and the cross-seed accuracy error bars.
# All knobs come from the optional EfficiencyPareto section of the configuration and every key defaults to a sensible value.
# Outputs: ParetoTable.csv, ParetoFront_<Dimension>.png, EfficiencyRatios.csv, EfficiencyRatios.png, ParetoSummary.json, Interpretation.txt.
# ===============================================================================

# Import the argparse module for command-line interface.
import argparse
# Import the json module for the summary serialization.
import json
# Import the math module for the finite-value validation.
import math
# Import the pandas module for the tabular outputs.
import pandas
# Import PyTorch for the device resolution and the dummy inputs.
import torch
# Import NumPy under the alias used by the HMB helpers.
import numpy as np
# Import the HMB console printing helper.
from HMB.LoggingHelper import fprint

# Attempt to import the HMB efficiency profiling example of the package.
try:
  # Import the HMB efficiency profiling example.
  from HMB.Examples.ModelsInferenceEfficiencyProfiling import ProfileModelEfficiency
# Catch the missing optional dependencies of the example module.
except Exception:
  # Print the fallback disclaimer of the efficiency profiling helper.
  fprint(
    "The HMB efficiency profiling example could not be imported (its module pulls optional dependencies such as clip and pennylane) - using the equivalent entry point of the HMB PyTorchModelMemoryProfiler.")
  # Import the HMB memory profiler that powers the efficiency example.
  from HMB.PyTorchModelMemoryProfiler import PyTorchModelMemoryProfiler


  # Define the local equivalent of the HMB efficiency profiling helper.
  def ProfileModelEfficiency(model, inputTensor, device, optimizerType="Adam", isTransformer=False, checkpointing=False,
                             deviceFLOPSGFLOPS=None, datasetSize=None, trainingMultiplier=3.0, runMicroBenchmark=True):
    '''
    Run the HMB memory-and-compute profile and collect the efficiency metrics dictionary.

    The body mirrors the HMB.Examples.ModelsInferenceEfficiencyProfiling helper exactly and serves as the fallback for minimal environments where the optional dependencies of the example module are not installed.
    '''
    # Extract the input shape from the tensor excluding the batch dimension.
    inputShape = tuple(inputTensor.shape[1:])
    # Create the HMB profiler instance with FP32 precision.
    profiler = PyTorchModelMemoryProfiler(model=model, inputShape=inputShape, batchSize=inputTensor.shape[0],
                                          precision="FP32", device=device)
    # Run the comprehensive memory and performance profiling of the model.
    memoryProfile = profiler.ProfileModelMemory(optimizerType=optimizerType, isTransformer=isTransformer,
                                                checkpointing=checkpointing, deviceFLOPSGFLOPS=deviceFLOPSGFLOPS,
                                                datasetSize=datasetSize, trainingMultiplier=trainingMultiplier,
                                                runMicroBenchmark=runMicroBenchmark)
    # Extract the performance estimates from the profile.
    performanceEstimates = memoryProfile["PerformanceEstimates"]
    # Extract the memory breakdown in megabytes from the profile.
    memoryBreakdownMB = memoryProfile["MemoryBreakdownMB"]
    # Extract the FLOPs estimate from the profile.
    flopsEstimate = memoryProfile["FLOPsEstimate"]
    # Assemble the efficiency metrics dictionary with the HMB fields.
    efficiencyMetrics = {
      "ParameterCount"        : memoryProfile["ModelInfo"]["TotalParameters"],
      "TrainableParameters"   : memoryProfile["ModelInfo"]["TrainableParameters"],
      "AverageLatencyMs"      : (performanceEstimates.get("TimePerInferenceSampleSec", 0) or 0) * 1000,
      "PeakMemoryMb"          : memoryBreakdownMB["TotalInferenceMemory"],
      "TrainingMemoryMb"      : memoryBreakdownMB["TotalTrainingMemory"],
      "TotalGFLOPs"           : flopsEstimate.get("TotalGFLOPs", 0),
      "InferenceSamplesPerSec": performanceEstimates.get("InferenceSamplesPerSecond", 0),
      "MemoryProfile"         : memoryProfile,
    }
    # Return the comprehensive efficiency metrics dictionary.
    return efficiencyMetrics
# Import the HMB matplotlib publication style helper.
from HMB.PlotsHelper import UpdateMatplotlibSettings
# Import the HMB thop-based flop counter fallback.
from HMB.PyTorchHelper import ComputeProfileFLOPs
# Import the HMB parameter counter helper.
from HMB.PyTorchHelper import GetParamCount
# Import the HMB forward latency harness.
from HMB.PyTorchHelper import MeasureLatency
# Import the HMB serialization helpers.
from HMB.SerializationHelper import NumpyEncoder, ReadProjectConfig
# Import the matplotlib pyplot interface.
from matplotlib import pyplot as plt
# Import the Path module for filesystem paths.
from pathlib import Path
# Import the tqdm module for progress bars.
from tqdm import tqdm
# Import the shared architecture factory of the frozen pipeline.
from Phase1_PyTorchUNetSegmentationPipeline import BuildSegmentationModel
# Import the registry listing helper of the frozen pipeline.
from Phase1_PyTorchUNetSegmentationPipeline import ListAvailableModels
# Import the frozen architecture registry of the pipeline.
from Phase1_PyTorchUNetSegmentationPipeline import MODEL_REGISTRY
# Import the model name validator of the frozen pipeline.
from Phase1_PyTorchUNetSegmentationPipeline import ResolveModelName

# Define the documented column contract of the Phase 9 efficiency table.
EFFICIENCY_COLUMNS = [
  "ModelName",
  "ParameterCount",
  "TotalGFLOPs",
  "AverageLatencyMs",
  "InferenceSamplesPerSec",
  "PeakMemoryMb",
  "TrainingMemoryMb",
  "LatencySource",
]

# Define the mapping of the StatMetric objectives to the RawResults columns.
STAT_METRIC_COLUMNS = {
  "dice"         : "MeanDice",
  "iou"          : "MeanIoU",
  "f1"           : "Weighted F1",
  "pixelaccuracy": "Micro Accuracy",
}

# Define the fallback accuracy column of the objective mapping.
FALLBACK_METRIC_COLUMN = "MeanDice"

# Define the fallback output-channel count of the class resolution.
FALLBACK_CLASS_COUNT = 2


# Resolve the profiling device from the configuration preference.
def ResolveProfileDevice(devicePref):
  '''
  Resolve the configured device preference into a torch device object.
  '''
  # Normalize the configured device preference string.
  cleanedPref = str(devicePref).strip().lower()
  # Resolve the automatic preference to CUDA when the runtime exposes it.
  if (cleanedPref == "auto"):
    # Use CUDA when it is available and fall back to the CPU otherwise.
    resolvedDevice = torch.device("cuda" if (torch.cuda.is_available()) else "cpu")
  else:
    # Use the configured device preference verbatim.
    resolvedDevice = torch.device(cleanedPref)
  # Return the resolved torch device object.
  return resolvedDevice


# Resolve the segmentation class count from the recorded evaluation metrics.
def ResolveProfilingClassCount(baseOutputDir):
  '''
  Resolve the model channel count from the first recorded evaluation metrics file.

  The function searches every Seed-*/<Split>EvaluationMetrics.json file of the
  experiment grid in sorted order and adopts the NumClasses field of the first
  readable file; when no metrics file is found it returns the documented
  fallback of 2 output channels.
  '''
  # Convert the base output directory into a Path object.
  basePath = Path(baseOutputDir)
  # Collect every evaluation metrics file of the seed runs in sorted order.
  metricsPaths = sorted(basePath.glob("Seg-*/Seed-*/*/*EvaluationMetrics.json"))
  # Iterate over every discovered metrics file.
  for metricsPath in metricsPaths:
    # Skip the candidate when the file vanished or is not a regular file.
    if (not metricsPath.is_file()):
      # Continue to the next candidate file.
      continue
    # Attempt to read the recorded class count of the metrics file.
    try:
      # Open the metrics JSON file for reading.
      with open(metricsPath, "r") as metricsFile:
        # Load the parsed metrics dictionary of the recorded run.
        metricsData = json.load(metricsFile)
      # Resolve the recorded class count of the run.
      recordedCount = metricsData.get("NumClasses")
      # Validate the recorded class count before adopting it.
      if ((recordedCount is not None) and (int(recordedCount) > 0)):
        # Return the adopted class count with its source description.
        return int(recordedCount), str(metricsPath.relative_to(basePath))
    # Catch the unreadable or corrupted metrics files of the grid.
    except Exception:
      # Continue to the next candidate file.
      continue
  # Return the documented fallback class count when nothing was found.
  return FALLBACK_CLASS_COUNT, "Fallback"


# Measure the mean forward latency with the HMB latency harness.
def MeasureLatencyWithHmb(model, device, dummyInput, warmupIterations, measureIterations):
  '''
  Measure the mean forward latency of the model through the HMB latency harness.

  The harness warms the model up outside the timed region and times the forward
  passes with CUDA events on the GPU or with the high-resolution performance
  counter on the CPU, so the measurement is valid on every device type.
  '''
  # Run the warmup-plus-timed forward passes through the HMB helper.
  meanLatencyMs, _, _ = MeasureLatency(model, device, [dummyInput], runs=int(measureIterations),
                                       warmup=int(warmupIterations), useCudaEvents=True)
  # Return the mean forward latency in milliseconds.
  return float(meanLatencyMs)


# Profile one fresh architecture of the model grid.
def ProfileOneArchitecture(modelName, numClasses, device, config, latencyWarmupIterations, latencyMeasureIterations):
  '''
  Build one fresh architecture and collect its complete efficiency profile.
  '''
  # Resolve the registry name of the requested architecture.
  resolvedName = ResolveModelName(modelName)
  # Resolve the dummy input geometry from the configuration.
  imageSize = int(config.get("ImageSize", 256))
  # Resolve the input channel count from the configuration.
  inputChannels = int(config.get("InputChannels", 3))
  # Build the fresh architecture through the frozen Phase1 factory.
  model = BuildSegmentationModel(
    modelName=resolvedName,
    inputChannels=inputChannels,
    numClasses=int(numClasses),
    baseChannels=int(config.get("BaseChannels", 64)),
    depth=int(config.get("Depth", 4)),
    upMode=str(config.get("UpMode", "transpose")),
    norm=str(config.get("Norm", "batch")),
    dropout=float(config.get("Dropout", 0.0)),
  )
  # Create the dummy input batch of the profiling protocol.
  dummyInput = torch.randn(1, inputChannels, imageSize, imageSize)
  # Run the full HMB efficiency profile of the fresh architecture.
  efficiencyMetrics = ProfileModelEfficiency(
    model,
    dummyInput,
    device,
    optimizerType="Adam",
    isTransformer=False,
    checkpointing=False,
    deviceFLOPSGFLOPS=None,
    datasetSize=None,
    trainingMultiplier=3.0,
    runMicroBenchmark=True,
  )
  # Preserve the raw latency reported by the HMB micro-benchmark.
  hmbLatencyMs = float(efficiencyMetrics.get("AverageLatencyMs") or 0.0)
  # Initialize the latency source stamp of the architecture.
  latencySource = "HmbMicroBenchmark"
  # Validate the latency reported by the HMB micro-benchmark.
  if ((math.isfinite(hmbLatencyMs)) and (hmbLatencyMs > 0.0)):
    # Keep the valid HMB latency of the architecture.
    resolvedLatencyMs = hmbLatencyMs
  else:
    # Print the invalid-latency warning of the current architecture.
    fprint(
      "The HMB micro-benchmark returned an invalid latency ({:.6f} ms) for {} - re-measuring locally with {} warmup and {} timed forward passes.".format(
        hmbLatencyMs, resolvedName, latencyWarmupIterations, latencyMeasureIterations))
    # Re-measure the latency with the HMB latency harness.
    resolvedLatencyMs = MeasureLatencyWithHmb(model, device, dummyInput, latencyWarmupIterations,
                                              latencyMeasureIterations)
    # Validate the locally re-measured latency before adopting it.
    if ((not math.isfinite(resolvedLatencyMs)) or (resolvedLatencyMs <= 0.0)):
      # Raise the loud re-measurement failure instead of writing a silent zero.
      raise RuntimeError(
        "The local latency re-measurement of {} returned {} ms - the efficiency profiling cannot continue with an invalid latency.".format(
          resolvedName, resolvedLatencyMs))
    # Stamp the local re-measurement source of the latency.
    latencySource = "LocalMeasureLatency"
  # Resolve the parameter count through the HMB parameter counter.
  parameterCount = int(GetParamCount(model, restrictGrad=False, formatMillions=False))
  # Initialize the resolved inference cost with the HMB profile value.
  totalGflops = float(efficiencyMetrics.get("TotalGFLOPs") or 0.0)
  # Initialize the inference-cost accounting stamp of the architecture.
  gflopsSource = "HmbProfiler"
  # Validate the inference cost reported by the HMB profiler.
  if ((not math.isfinite(totalGflops)) or (totalGflops <= 0.0)):
    # Print the invalid-cost warning of the current architecture.
    fprint(
      "The HMB profiler returned an unusable inference cost ({:.6f} GFLOPs) for {} - recounting with the thop-based fallback.".format(
        totalGflops, resolvedName))
    # Recount the inference cost with the thop-based HMB helper.
    fallbackGflops = ComputeProfileFLOPs(model, [dummyInput], doCPU=True, formatGigas=True)
    # Adopt the recounted cost when the fallback resolved a usable value.
    if ((fallbackGflops is not None) and (float(fallbackGflops) > 0.0)):
      # Adopt the recounted inference cost of the architecture.
      totalGflops = float(fallbackGflops)
      # Stamp the thop fallback accounting method of the cost.
      gflopsSource = "ThopFallback"
    else:
      # Stamp the unavailable accounting method of the cost.
      gflopsSource = "Unavailable"
      # Print the recount-unavailable disclaimer of the current architecture.
      fprint(
        "The thop-based flop counter is unavailable for {} - keeping the HMB profile cost of {:.6f} GFLOPs.".format(
          resolvedName, totalGflops))
  # Resolve the peak inference memory footprint of the architecture.
  peakMemoryMb = float(efficiencyMetrics.get("PeakMemoryMb") or 0.0)
  # Resolve the estimated training memory footprint of the architecture.
  trainingMemoryMb = float(efficiencyMetrics.get("TrainingMemoryMb") or 0.0)
  # Resolve the inference throughput reported by the HMB profiler.
  throughputPerSecond = float(efficiencyMetrics.get("InferenceSamplesPerSec") or 0.0)
  # Fill a missing throughput from the resolved mean latency.
  if ((throughputPerSecond <= 0.0) and (resolvedLatencyMs > 0.0)):
    # Derive the throughput from the resolved mean latency.
    throughputPerSecond = 1000.0 / resolvedLatencyMs
  # Assemble the complete efficiency record of the architecture.
  profileRecord = {
    "ModelName"             : resolvedName,
    "ParameterCount"        : parameterCount,
    "TotalGFLOPs"           : totalGflops,
    "AverageLatencyMs"      : float(resolvedLatencyMs),
    "InferenceSamplesPerSec": throughputPerSecond,
    "PeakMemoryMb"          : peakMemoryMb,
    "TrainingMemoryMb"      : trainingMemoryMb,
    "LatencySource"         : latencySource,
    "GflopsSource"          : gflopsSource,
  }
  # Return the assembled efficiency record of the architecture.
  return profileRecord


# Resolve the RawResults column of the configured statistic objective.
def ResolveRawMetricColumn(statMetric):
  '''
  Map the configured StatMetric objective to its RawResults.csv column name.
  '''
  # Normalize the configured objective key for the lookup.
  cleanedKey = str(statMetric).strip().lower().replace(" ", "").replace("_", "")
  # Resolve the raw results column through the objective mapping.
  metricColumn = STAT_METRIC_COLUMNS.get(cleanedKey, FALLBACK_METRIC_COLUMN)
  # Return the resolved raw results column name.
  return metricColumn


# Resolve the Pareto front of one efficiency dimension.
def ResolveParetoFront(tableFrame, dimensionKey, accuracyKey):
  '''
  Resolve the non-dominated models of the accuracy-versus-dimension front.

  A model is dominated when another model reaches at least the same accuracy
  while consuming at most the same amount of the efficiency dimension with at
  least one strict improvement; the remaining models form the front.
  '''
  # Resolve the accuracy values of the models.
  accuracyValues = tableFrame[accuracyKey].to_numpy(dtype=float)
  # Resolve the efficiency dimension values of the models.
  dimensionValues = tableFrame[dimensionKey].to_numpy(dtype=float)
  # Resolve the number of compared models.
  numModels = len(tableFrame)
  # Preallocate the domination flags of the models.
  isOnFront = np.ones(numModels, dtype=bool)
  # Iterate over every model of the comparison.
  for modelIndex in range(numModels):
    # Skip the models already resolved as dominated.
    if (not isOnFront[modelIndex]):
      # Continue to the next model.
      continue
    # Iterate over every competing model.
    for competitorIndex in range(numModels):
      # Skip the self comparison.
      if (competitorIndex == modelIndex):
        # Continue to the next competitor.
        continue
      # Check whether the competitor dominates the current model.
      dominated = ((accuracyValues[competitorIndex] >= accuracyValues[modelIndex]) and (
        dimensionValues[competitorIndex] <= dimensionValues[modelIndex]) and (
                     (accuracyValues[competitorIndex] > accuracyValues[modelIndex]) or (
                     dimensionValues[competitorIndex] < dimensionValues[modelIndex])))
      # Flag the current model as off the front when dominated.
      if (dominated):
        # Mark the current model as dominated.
        isOnFront[modelIndex] = False
        # Break out of the competitor loop.
        break
  # Return the domination flags of the models.
  return isOnFront


# Plot the accuracy-versus-dimension Pareto panel of one efficiency dimension.
def PlotParetoFrontDimension(tableFrame, dimensionKey, frontFlags, metricColumn, outputDirectory, figureDpi):
  '''
  Render one accuracy-versus-dimension scatter with the front members highlighted and connected.
  '''
  # Create the figure of the dimension panel.
  figure, axis = plt.subplots(figsize=(7.2, 5.4))
  # Draw the dominated architectures as light scatter points.
  axis.scatter(tableFrame.loc[~frontFlags, dimensionKey], tableFrame.loc[~frontFlags, "MeanMetric"], s=48, alpha=0.55,
               color="#4C72B0", edgecolors="black", linewidths=0.6, label="Dominated", zorder=3)
  # Draw the Pareto members as bold scatter points.
  axis.scatter(tableFrame.loc[frontFlags, dimensionKey], tableFrame.loc[frontFlags, "MeanMetric"], s=78, alpha=0.95,
               color="#C44E52", edgecolors="black", linewidths=0.8, label="Pareto front", zorder=4)
  # Attach the cross-seed error bars of every architecture.
  axis.errorbar(tableFrame[dimensionKey], tableFrame["MeanMetric"], yerr=tableFrame["MetricStd"], fmt="none",
                ecolor="black", elinewidth=1.0, capsize=3, alpha=0.7, zorder=5)
  # Sort the front members along the efficiency dimension for the connector.
  frontFrame = tableFrame.loc[frontFlags].sort_values(dimensionKey)
  # Draw the connecting line only when at least two members share the front.
  if (len(frontFrame) >= 2):
    # Draw the dashed connecting line through the front members.
    axis.plot(frontFrame[dimensionKey], frontFrame["MeanMetric"], color="#C44E52", alpha=0.7, linewidth=1.4,
              linestyle="--", zorder=2)
  # Annotate every architecture with its registry name.
  for _, row in tableFrame.iterrows():
    # Place the model name annotation next to its point.
    axis.annotate(str(row["ModelName"]), (float(row[dimensionKey]), float(row["MeanMetric"])),
                  textcoords="offset points", xytext=(6, 5), fontsize=9)
  # Set the horizontal axis label of the panel.
  axis.set_xlabel(dimensionKey)
  # Set the vertical axis label of the panel.
  axis.set_ylabel(metricColumn + " (mean across seeds)")
  # Set the title of the panel.
  axis.set_title("Pareto front of " + metricColumn + " versus " + dimensionKey)
  # Add the Pareto legend of the panel.
  axis.legend(loc="best", fontsize=9)
  # Add a light grid for readability.
  axis.grid(True, linestyle="--", alpha=0.6)
  # Resolve the output path of the dimension figure.
  figurePath = Path(outputDirectory) / ("ParetoFront_" + dimensionKey + ".png")
  # Save the figure with the configured resolution.
  plt.savefig(figurePath, dpi=figureDpi, bbox_inches="tight")
  # Close the figure to free memory.
  plt.close(figure)
  # Print the completion message of the figure.
  fprint("Pareto front figure of {} saved to {}.".format(dimensionKey, figurePath))


# Plot the efficiency-ratio rankings of the merged table.
def PlotEfficiencyRatios(tableFrame, ratioKeys, outputDirectory, figureDpi):
  '''
  Render the efficiency-ratio rankings of the models as horizontal bars.
  '''
  # Guard against empty ratio lists.
  if (len(ratioKeys) == 0):
    # Print the empty-ratios disclaimer of the phase.
    fprint("No efficiency ratio was resolved - skipping the ratio figure.")
    # Return without plotting.
    return
  # Create one subplot per efficiency ratio.
  figure, axes = plt.subplots(1, len(ratioKeys), figsize=(4.0 * len(ratioKeys), 5.2))
  # Normalize the axes into an iterable of single axes.
  axesIterable = np.atleast_1d(axes)
  # Iterate over every ratio with its subplot.
  for axis, ratioKey in zip(axesIterable, ratioKeys):
    # Sort the models by the current ratio in descending order.
    sortedFrame = tableFrame.sort_values(ratioKey, ascending=False, na_position="last")
    # Resolve the bar positions of the sorted models.
    positions = np.arange(len(sortedFrame))
    # Draw the horizontal ratio bars of the models.
    axis.barh(positions, sortedFrame[ratioKey].to_numpy(dtype=float), color="#4C72B0", alpha=0.85)
    # Configure the tick positions of the models.
    axis.set_yticks(positions)
    # Assign the real model tick labels of the sorted models.
    axis.set_yticklabels(sortedFrame["ModelName"].astype(str), fontsize=8)
    # Set the horizontal axis label of the subplot.
    axis.set_xlabel(ratioKey)
    # Set the title of the subplot.
    axis.set_title(ratioKey)
    # Invert the y-axis so the best model sits on top.
    axis.invert_yaxis()
    # Add a light grid for readability.
    axis.grid(True, axis="x", linestyle="--", alpha=0.6)
  # Tighten the layout of the figure.
  figure.tight_layout()
  # Resolve the output path of the figure.
  figurePath = Path(outputDirectory) / "EfficiencyRatios.png"
  # Save the figure with the configured resolution.
  plt.savefig(figurePath, dpi=figureDpi, bbox_inches="tight")
  # Close the figure to free memory.
  plt.close(figure)
  # Print the completion message of the figure.
  fprint("Efficiency ratio figure saved to " + str(figurePath))


# Write the human-readable interpretation of the Pareto analysis.
def WriteParetoInterpretation(tableFrame, dimensions, frontFlagsByDimension, ratioKeys, metricColumn, splitName,
                              efficiencySource, outputPath):
  '''
  Write the plain-text findings of the Pareto analysis next to its outputs.
  '''
  # Initialize the list of the interpretation paragraphs.
  paragraphs = []
  # Open the purpose paragraph with the merged-input description.
  paragraphs.append(
    "This phase merges the cross-seed accuracy distribution of RawResults.csv on the {} split (objective column {}) with the inference efficiency measurements of the Phase 9 protocol (efficiency source: {}). A model is dominated when another model reaches at least the same accuracy while consuming at most the same amount of an efficiency dimension with at least one strict improvement, and the remaining models form the Pareto front of that dimension.".format(
      splitName, metricColumn, efficiencySource))
  # Build the per-dimension front findings lines.
  frontLines = []
  # Iterate over every dimension with resolved front flags.
  for dimensionKey in dimensions:
    # Skip the dimensions that were missing from the merged table.
    if (dimensionKey not in frontFlagsByDimension):
      # Continue to the next dimension.
      continue
    # Resolve the front flags of the current dimension.
    dimensionFlags = frontFlagsByDimension[dimensionKey]
    # Format one findings line of the current dimension.
    frontLines.append("  - {}: front = {}, dominated = {}.".format(dimensionKey, ", ".join(
      tableFrame.loc[dimensionFlags, "ModelName"].astype(str).tolist()) or "none", ", ".join(
      tableFrame.loc[~dimensionFlags, "ModelName"].astype(str).tolist()) or "none"))
  # Append the per-dimension front findings paragraph.
  paragraphs.append("Pareto fronts per efficiency dimension:\n" + "\n".join(frontLines))
  # Build the efficiency-ratio leader findings lines.
  ratioLines = []
  # Iterate over every efficiency ratio of the ranking table.
  for ratioKey in ratioKeys:
    # Resolve the usable ratio values of the current ratio.
    validRatios = tableFrame[ratioKey].dropna()
    # Skip the ratios without any usable value.
    if (validRatios.empty):
      # Continue to the next ratio.
      continue
    # Resolve the leader row of the current ratio.
    leaderRow = tableFrame.loc[validRatios.idxmax()]
    # Format one findings line of the current ratio leader.
    ratioLines.append(
      "  - {}: leader {} with {:.6f}.".format(ratioKey, leaderRow["ModelName"], float(leaderRow[ratioKey])))
  # Append the efficiency-ratio leader findings paragraph.
  paragraphs.append("Efficiency-ratio leaders (the metric earned per unit of cost):\n" + "\n".join(ratioLines))
  # Append the caveats paragraph of the analysis.
  paragraphs.append(
    "Caveats: the accuracy error bars show the standard deviation of the objective across the seed runs of every model, so models trained with a single seed carry no visible uncertainty. The efficiency columns inherit the measurement provenance of the profiling protocol, and absolute latencies depend on the profiling device and its load, so the fronts should be read as relative rankings of the configured grid rather than as deployment numbers. When the efficiency table came from the inline fallback, re-running Phase 9 regenerates the persisted EfficiencyProfiling.csv for the rest of the analysis phases.")
  # Write the assembled interpretation to the output path.
  Path(outputPath).write_text("\n\n".join(paragraphs) + "\n", encoding="utf-8")
  # Print the completion message of the interpretation file.
  fprint("Interpretation text saved to " + str(outputPath))


# Define the main execution block of the Pareto analysis phase.
if (__name__ == "__main__"):
  # Print the startup banner of the phase.
  fprint("Starting the accuracy-efficiency Pareto front analysis phase (Phase 16).")
  # Apply the HMB publication style to matplotlib.
  UpdateMatplotlibSettings()

  # Initialize the argument parser for command-line interface.
  parser = argparse.ArgumentParser(description="Accuracy-Efficiency Pareto Front Analysis (Phase 16)")
  # Add the command-line argument for the configuration file.
  parser.add_argument(
    "--config",
    type=str,
    default="config.pytorch.yaml",
    help="Path to the YAML or JSON configuration file",
  )
  # Parse the command-line arguments into a namespace object.
  args = parser.parse_args()
  # Load the configuration from the file.
  config = ReadProjectConfig(args.config)

  # Extract the base output directory of the experiment grid.
  baseOutputDir = str(Path(str(config.get("OutputDir", "Results"))).parent)
  # Print the resolved results directory of the grid.
  fprint("Getting the results from:", baseOutputDir)
  # Print the number of architectures carried by the frozen registry.
  fprint(
    "The frozen registry carries {} architectures: {}".format(len(MODEL_REGISTRY), ", ".join(ListAvailableModels())))
  # Extract the target split used for the accuracy aggregation.
  splitName = str(config.get("TargetSplit", "test")).strip().capitalize()
  # Print the target split used for the accuracy aggregation.
  fprint("Using split \"{}\" for the accuracy aggregation.".format(splitName))
  # Resolve the configured statistic objective of the analysis.
  statMetricKey = str(config.get("StatMetric", "Dice"))
  # Resolve the RawResults column of the configured objective.
  metricColumn = ResolveRawMetricColumn(statMetricKey)
  # Print the objective resolution of the analysis.
  fprint("Objective \"{}\" maps to the RawResults column \"{}\".".format(statMetricKey, metricColumn))

  # Extract the efficiency Pareto configuration section.
  paretoConfig = config.get("EfficiencyPareto", {}) or {}
  # Read the efficiency dimensions of the Pareto fronts.
  dimensions = [str(dimension) for dimension in (
    paretoConfig.get("Dimensions") or ["AverageLatencyMs", "TotalGFLOPs", "ParameterCount", "PeakMemoryMb"])]
  # Read the warmup iterations of the latency re-measurement.
  latencyWarmupIterations = int(paretoConfig.get("LatencyWarmupIterations", 10))
  # Read the timed iterations of the latency re-measurement.
  latencyMeasureIterations = int(paretoConfig.get("LatencyMeasureIterations", 100))
  # Read the figure resolution of the exported figures.
  figureDpi = int(paretoConfig.get("Dpi", 720))

  # Define the path to the raw results CSV file.
  csvRawPath = Path(baseOutputDir) / "RawResults.csv"
  # Check whether the raw results CSV file exists.
  if (not csvRawPath.exists()):
    # Raise the informative missing-results error of the phase.
    raise FileNotFoundError(
      "RawResults.csv not found at {} - run the main pipeline and the Phase 2 collectors first.".format(csvRawPath))
  # Read the raw results CSV file.
  records = pandas.read_csv(csvRawPath)
  # Check that the resolved metric column exists in the records.
  if (metricColumn not in records.columns):
    # Raise the informative missing-column error of the phase.
    raise ValueError(
      "Metric column \"{}\" not found in RawResults.csv columns: {}".format(metricColumn, records.columns.tolist()))
  # Filter the records for the target split.
  splitRecords = records[records["SplitName"] == splitName]
  # Check whether any record was found for the target split.
  if (splitRecords.empty):
    # Raise the informative empty-split error of the phase.
    raise ValueError("No records found for split \"{}\" in RawResults.csv.".format(splitName))
  # Print the number of records found for the target split.
  fprint("Found {} record(s) for split \"{}\" in RawResults.csv.".format(len(splitRecords), splitName))

  # Initialize the dictionary of the cross-seed accuracy distributions.
  modelAccuracies = {}
  # Iterate over every unique model of the target split in sorted order.
  for rawModelName in tqdm(sorted(splitRecords["ModelName"].astype(str).unique().tolist()), desc="Aggregating accuracy",
                           leave=False):
    # Resolve the registry name of the raw model entry.
    resolvedModelName = ResolveModelName(rawModelName)
    # Filter the records of the current model.
    modelRecords = splitRecords[splitRecords["ModelName"] == rawModelName]
    # Resolve the metric values of the model across its seed runs.
    metricValues = pandas.to_numeric(modelRecords[metricColumn], errors="coerce").dropna().to_numpy()
    # Skip the models without any usable accuracy value.
    if (metricValues.size == 0):
      # Print the empty-model disclaimer of the phase.
      fprint("Model {} has no usable {} value on split {} - skipping it from the Pareto analysis.".format(rawModelName,
                                                                                                          metricColumn,
                                                                                                          splitName))
      # Continue to the next model.
      continue
    # Store the cross-seed accuracy distribution of the model.
    modelAccuracies[resolvedModelName] = {
      "MeanMetric": float(np.mean(metricValues)),
      "MetricStd" : float(np.std(metricValues, ddof=1)) if (metricValues.size > 1) else 0.0,
      "NumSeeds"  : int(metricValues.size),
    }
    # Print the cross-seed accuracy of the current model.
    fprint("Model {}: {} = {:.6f} +- {:.6f} across {} seed run(s).".format(resolvedModelName, metricColumn,
                                                                           modelAccuracies[resolvedModelName][
                                                                             "MeanMetric"],
                                                                           modelAccuracies[resolvedModelName][
                                                                             "MetricStd"],
                                                                           modelAccuracies[resolvedModelName][
                                                                             "NumSeeds"]))
  # Raise an informative error when no model carried a usable accuracy value.
  if (not modelAccuracies):
    # Raise the empty-accuracy failure of the phase.
    raise RuntimeError(
      "No model of RawResults.csv carried a usable {} value on split {}.".format(metricColumn, splitName))

  # Define the output directory of the Pareto analysis phase.
  outputDirectory = Path(baseOutputDir) / "EfficiencyParetoAnalysis"
  # Create the output directory when it does not exist.
  outputDirectory.mkdir(parents=True, exist_ok=True)

  # Define the path of the Phase 9 efficiency table.
  efficiencyCsvPath = Path(baseOutputDir) / "EfficiencyProfiling" / "EfficiencyProfiling.csv"
  # Initialize the efficiency record dictionary keyed by the model name.
  efficiencyRecords = {}
  # Initialize the source stamp of the efficiency measurements.
  efficiencySource = "InlineProfiling"
  # Check whether the Phase 9 efficiency table exists.
  if (efficiencyCsvPath.exists()):
    # Load the Phase 9 efficiency table into a dataframe.
    efficiencyFrame = pandas.read_csv(efficiencyCsvPath)
    # Check the documented column contract of the loaded table.
    if (all(column in efficiencyFrame.columns for column in EFFICIENCY_COLUMNS)):
      # Adopt the Phase 9 table as the efficiency source.
      efficiencySource = "Phase9Table"
      # Print the adoption message of the Phase 9 table.
      fprint("Using the Phase 9 efficiency table: {}".format(efficiencyCsvPath))
      # Store every row of the Phase 9 table under its model name.
      for _, efficiencyRow in efficiencyFrame.iterrows():
        # Store the row record under its normalized model name.
        efficiencyRecords[ResolveModelName(efficiencyRow["ModelName"])] = efficiencyRow.to_dict()
    else:
      # Print the malformed-table disclaimer of the phase.
      fprint(
        "The Phase 9 efficiency table at {} is missing the documented columns - falling back to the inline profiling of every model.".format(
          efficiencyCsvPath))
  else:
    # Print the missing-table disclaimer of the phase.
    fprint(
      "The Phase 9 efficiency table was not found at {} - running the same profiling protocol inline for every model.".format(
        efficiencyCsvPath))

  # Resolve the list of models missing from the efficiency source.
  missingModels = [modelKey for modelKey in sorted(modelAccuracies.keys()) if (modelKey not in efficiencyRecords)]
  # Check whether any model needs the inline profiling fallback.
  if (len(missingModels) > 0):
    # Print the inline-profiling disclaimer of the missing models.
    fprint("Profiling {} model(s) inline through the Phase 9 protocol: {}".format(len(missingModels),
                                                                                  ", ".join(missingModels)))
    # Resolve the profiling device from the configuration.
    device = ResolveProfileDevice(config.get("Device", "auto"))
    # Print the resolved profiling device.
    fprint("Profiling on device: {}.".format(device))
    # Resolve the segmentation class count for the profiling heads.
    numClasses, classSource = ResolveProfilingClassCount(baseOutputDir)
    # Print the resolved class count and its source.
    fprint("Resolved class count for the profiling heads: {} (source: {}).".format(numClasses, classSource))
    # Stamp the mixed efficiency source when the Phase 9 table was partial.
    if (efficiencySource == "Phase9Table"):
      # Update the efficiency source stamp of the partial table.
      efficiencySource = "Phase9TableWithInlineFill"
    # Iterate over every model missing from the efficiency source.
    for missingModelName in tqdm(missingModels, desc="Inline profiling", leave=False):
      # Profile the missing architecture through the inline protocol.
      missingRecord = ProfileOneArchitecture(missingModelName, numClasses, device, config, latencyWarmupIterations,
                                             latencyMeasureIterations)
      # Store the inline profile under its model name.
      efficiencyRecords[missingModelName] = missingRecord
      # Print the profiling status of the inline-measured architecture.
      fprint("Profiled {} inline: parameters={:,.0f}, GFLOPs={:.4f} ({}), latency={:.4f} ms ({}).".format(
        missingRecord["ModelName"], missingRecord["ParameterCount"], missingRecord["TotalGFLOPs"],
        missingRecord["GflopsSource"], missingRecord["AverageLatencyMs"], missingRecord["LatencySource"]))

  # Initialize the list of the merged accuracy-efficiency records.
  mergedRecords = []
  # Iterate over every model of the accuracy table in sorted order.
  for modelName in sorted(modelAccuracies.keys()):
    # Skip the models without a matching efficiency record.
    if (modelName not in efficiencyRecords):
      # Print the missing-efficiency disclaimer of the phase.
      fprint("Model {} has no efficiency record - skipping it from the Pareto analysis.".format(modelName))
      # Continue to the next model.
      continue
    # Resolve the efficiency record of the current model.
    efficiencyRecord = efficiencyRecords[modelName]
    # Assemble the merged record of the current model.
    mergedRecord = {
      "ModelName" : modelName,
      "MeanMetric": modelAccuracies[modelName]["MeanMetric"],
      "MetricStd" : modelAccuracies[modelName]["MetricStd"],
      "NumSeeds"  : modelAccuracies[modelName]["NumSeeds"],
    }
    # Append every configured efficiency dimension of the Pareto fronts.
    for dimensionKey in dimensions:
      # Resolve the dimension value of the current model.
      mergedRecord[dimensionKey] = float(efficiencyRecord.get(dimensionKey, 0.0) or 0.0)
    # Append the remaining efficiency columns after the configured dimensions.
    for extraKey in EFFICIENCY_COLUMNS:
      # Skip the model name column and the columns already appended.
      if ((extraKey == "ModelName") or (extraKey in mergedRecord)):
        # Continue to the next extra column.
        continue
      # Resolve the raw value of the extra column.
      rawValue = efficiencyRecord.get(extraKey)
      # Store the string columns verbatim and the numeric columns as floats.
      if (isinstance(rawValue, str)):
        # Store the string value verbatim.
        mergedRecord[extraKey] = str(rawValue)
      else:
        # Store the numeric value as a float.
        mergedRecord[extraKey] = float(rawValue or 0.0)
    # Append the merged record of the current model.
    mergedRecords.append(mergedRecord)
  # Raise an informative error when no model survived the merge.
  if (not mergedRecords):
    # Raise the empty-merge failure of the phase.
    raise RuntimeError("No model of RawResults.csv could be merged with an efficiency record.")
  # Assemble the merged accuracy-efficiency table.
  tableFrame = pandas.DataFrame(mergedRecords)
  # Export the merged table to the Pareto table CSV file.
  tableFrame.to_csv(outputDirectory / "ParetoTable.csv", index=False)
  # Print the completion message of the Pareto table.
  fprint("Pareto table saved to " + str(outputDirectory / "ParetoTable.csv"))

  # Initialize the dictionary of the front flags per dimension.
  frontFlagsByDimension = {}
  # Iterate over every configured efficiency dimension.
  for dimensionKey in dimensions:
    # Validate the dimension column of the merged table.
    if (dimensionKey not in tableFrame.columns):
      # Print the missing-dimension disclaimer of the phase.
      fprint("Efficiency dimension \"{}\" not found in the merged table - skipping it.".format(dimensionKey))
      # Continue to the next dimension.
      continue
    # Resolve the Pareto front flags of the current dimension.
    dimensionFlags = ResolveParetoFront(tableFrame, dimensionKey, "MeanMetric")
    # Store the front flags of the current dimension.
    frontFlagsByDimension[dimensionKey] = dimensionFlags
    # Print the Pareto members of the current dimension.
    fprint("Pareto front of {}: {}.".format(dimensionKey, ", ".join(
      tableFrame.loc[dimensionFlags, "ModelName"].astype(str).tolist()) or "none"))

  # Resolve the guarded latency denominators of the efficiency ratios.
  latencyDenominator = tableFrame["AverageLatencyMs"].where(tableFrame["AverageLatencyMs"] > 0.0)
  # Compute the latency-normalized efficiency ratio of every model.
  tableFrame["MetricPerMs"] = tableFrame["MeanMetric"] / latencyDenominator
  # Resolve the guarded compute denominators of the efficiency ratios.
  gflopsDenominator = tableFrame["TotalGFLOPs"].where(tableFrame["TotalGFLOPs"] > 0.0)
  # Compute the compute-normalized efficiency ratio of every model.
  tableFrame["MetricPerGFLOP"] = tableFrame["MeanMetric"] / gflopsDenominator
  # Resolve the guarded parameter denominators of the efficiency ratios.
  parameterDenominator = (tableFrame["ParameterCount"] / 1e6).where(tableFrame["ParameterCount"] > 0.0)
  # Compute the parameter-normalized efficiency ratio of every model.
  tableFrame["MetricPerMillionParameters"] = tableFrame["MeanMetric"] / parameterDenominator
  # Resolve the guarded memory denominators of the efficiency ratios.
  memoryDenominator = tableFrame["PeakMemoryMb"].where(tableFrame["PeakMemoryMb"] > 0.0)
  # Compute the memory-normalized efficiency ratio of every model.
  tableFrame["MetricPerMemoryMb"] = tableFrame["MeanMetric"] / memoryDenominator
  # Define the ratio column contract of the ranking table.
  ratioKeys = ["MetricPerMs", "MetricPerGFLOP", "MetricPerMillionParameters", "MetricPerMemoryMb"]
  # Assemble the efficiency-ratio ranking table sorted by the latency ratio.
  ratioFrame = tableFrame[["ModelName", "MeanMetric"] + ratioKeys].sort_values("MetricPerMs", ascending=False,
                                                                               na_position="last")
  # Export the efficiency-ratio ranking table to the CSV file.
  ratioFrame.to_csv(outputDirectory / "EfficiencyRatios.csv", index=False)
  # Print the completion message of the ranking table.
  fprint("Efficiency-ratio ranking table saved to " + str(outputDirectory / "EfficiencyRatios.csv"))

  # Iterate over every dimension with resolved front flags.
  for dimensionKey in dimensions:
    # Skip the dimensions that were missing from the merged table.
    if (dimensionKey not in frontFlagsByDimension):
      # Continue to the next dimension.
      continue
    # Plot the Pareto front panel of the current dimension.
    PlotParetoFrontDimension(tableFrame, dimensionKey, frontFlagsByDimension[dimensionKey], metricColumn,
                             outputDirectory, figureDpi)
  # Plot the efficiency-ratio rankings of the merged table.
  PlotEfficiencyRatios(tableFrame, ratioKeys, outputDirectory, figureDpi)

  # Assemble the front summary of every resolved dimension.
  paretoFronts = {}
  # Iterate over every dimension with resolved front flags.
  for dimensionKey, dimensionFlags in frontFlagsByDimension.items():
    # Store the front and dominated members of the current dimension.
    paretoFronts[dimensionKey] = {
      "Front"    : tableFrame.loc[dimensionFlags, "ModelName"].astype(str).tolist(),
      "Dominated": tableFrame.loc[~dimensionFlags, "ModelName"].astype(str).tolist(),
    }
  # Assemble the summary dictionary with CamelCase keys.
  summaryDictionary = {
    "TargetSplit"             : splitName,
    "Objective"               : statMetricKey,
    "MetricColumn"            : metricColumn,
    "Dimensions"              : dimensions,
    "LatencyWarmupIterations" : latencyWarmupIterations,
    "LatencyMeasureIterations": latencyMeasureIterations,
    "Dpi"                     : figureDpi,
    "EfficiencySource"        : efficiencySource,
    "NumModels"               : int(len(mergedRecords)),
    "ParetoFronts"            : paretoFronts,
    "Models"                  : tableFrame.to_dict(orient="records"),
  }
  # Write the summary dictionary to the summary JSON file.
  with open(outputDirectory / "ParetoSummary.json", "w") as jsonFile:
    # Serialize the summary with indentation and the numpy encoder.
    json.dump(summaryDictionary, jsonFile, indent=4, cls=NumpyEncoder)
  # Print the completion message of the summary file.
  fprint("Pareto summary saved to " + str(outputDirectory / "ParetoSummary.json"))

  # Write the human-readable interpretation of the Pareto analysis.
  WriteParetoInterpretation(tableFrame, dimensions, frontFlagsByDimension, ratioKeys, metricColumn, splitName,
                            efficiencySource, outputDirectory / "Interpretation.txt")
  # Print the final completion message of the phase.
  fprint("Accuracy-efficiency Pareto front analysis complete. Results saved to " + str(outputDirectory))

# ===============================================================================
# PHASE 9 - INFERENCE EFFICIENCY PROFILING.
# ===============================================================================
# Per-architecture inference efficiency profiles of the configured model grid.
# The phase builds one FRESH architecture per configured ModelName entry through the frozen Phase1 factory.
# The trained checkpoints are deliberately ignored because the efficiency of an architecture does not depend on its trained weights.
# Every architecture is profiled on the configured device with a dummy input batch of shape (1, InputChannels, ImageSize, ImageSize).
# The recorded dimensions are the parameter count, the inference cost, the latency, the throughput, and the memory footprint.
# Two validation guards protect the table against silent profiler failures.
# First guard: a zero or non-finite HMB latency is re-measured locally with the HMB MeasureLatency harness (10 warmup and 100 timed passes by default).
# Rows re-measured this way are stamped with the LocalMeasureLatency source and the raw HMB value stays in HmbAverageLatencyMs.
# Second guard: an unusable HMB inference cost is recounted with the thop-based ComputeProfileFLOPs helper and stamped ThopFallback.
# The segmentation class count of the profiling heads is resolved from the first Seed-*/<Split>EvaluationMetrics.json file of the grid.
# When no metrics file exists the phase falls back to 2 output channels and prints the fallback explicitly.
# The profiling knobs come from the shared EfficiencyPareto section of the configuration and every key defaults to a sensible value.
# Outputs: EfficiencyProfiling.csv, LatencyVsGFLOPs.png, ParameterCountComparison.png, EfficiencySummary.json, Interpretation.txt.
# ===============================================================================

# Import the argparse module for command-line interface.
import argparse
# Import the json module for the metrics and summary serialization.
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

# Define the documented column contract of the efficiency profiling table.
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


# Profile one fresh architecture of the configured model grid.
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
  # Resolve the trainable parameter count reported by the HMB profiler.
  trainableParameters = int(efficiencyMetrics.get("TrainableParameters") or 0)
  # Resolve the total parameter count reported by the HMB profiler.
  profilerParameterCount = int(efficiencyMetrics.get("ParameterCount") or 0)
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
    "TrainableParameters"   : trainableParameters,
    "ProfilerParameterCount": profilerParameterCount,
    "HmbAverageLatencyMs"   : hmbLatencyMs,
    "GflopsSource"          : gflopsSource,
  }
  # Return the assembled efficiency record of the architecture.
  return profileRecord


# Plot the latency-versus-GFLOPs scatter of the profiled architectures.
def PlotLatencyVsGFLOPs(profileRecords, outputDirectory, figureDpi):
  '''
  Render the inference latency against the inference cost with model labels.
  '''
  # Create the figure of the latency-versus-cost panel.
  figure, axis = plt.subplots(figsize=(7.2, 5.4))
  # Collect the inference costs of the profiled architectures.
  gflopsValues = [float(record["TotalGFLOPs"]) for record in profileRecords]
  # Collect the average latencies of the profiled architectures.
  latencyValues = [float(record["AverageLatencyMs"]) for record in profileRecords]
  # Draw the architecture points of the profile grid.
  axis.scatter(gflopsValues, latencyValues, s=70, alpha=0.9, color="#4C72B0", edgecolors="black", linewidths=0.8,
               zorder=3)
  # Annotate every architecture with its registry name.
  for record in profileRecords:
    # Place the model name annotation next to its point.
    axis.annotate(str(record["ModelName"]), (float(record["TotalGFLOPs"]), float(record["AverageLatencyMs"])),
                  textcoords="offset points", xytext=(7, 5), fontsize=9)
  # Set the horizontal axis label of the panel.
  axis.set_xlabel("Total GFLOPs per forward pass")
  # Set the vertical axis label of the panel.
  axis.set_ylabel("Average latency (ms)")
  # Set the title of the panel.
  axis.set_title("Inference latency versus compute cost")
  # Add a light grid for readability.
  axis.grid(True, linestyle="--", alpha=0.6)
  # Resolve the output path of the figure.
  figurePath = Path(outputDirectory) / "LatencyVsGFLOPs.png"
  # Save the figure with the configured resolution.
  plt.savefig(figurePath, dpi=figureDpi, bbox_inches="tight")
  # Close the figure to free memory.
  plt.close(figure)
  # Print the completion message of the figure.
  fprint("Latency-versus-GFLOPs figure saved to " + str(figurePath))


# Plot the parameter-count comparison bars of the profiled architectures.
def PlotParameterCountBars(profileRecords, outputDirectory, figureDpi):
  '''
  Render the parameter counts of the profiled architectures as bars.
  '''
  # Create the figure of the parameter-count panel.
  figure, axis = plt.subplots(figsize=(7.2, 5.4))
  # Collect the registry names of the profiled architectures.
  modelNames = [str(record["ModelName"]) for record in profileRecords]
  # Collect the parameter counts of the profiled architectures.
  parameterCounts = [float(record["ParameterCount"]) for record in profileRecords]
  # Resolve the bar positions of the architectures.
  positions = np.arange(len(modelNames))
  # Draw the parameter-count bars of the architectures.
  axis.bar(positions, parameterCounts, color="#4C72B0", alpha=0.85, edgecolor="black", linewidth=0.8)
  # Configure the tick positions of the architectures.
  axis.set_xticks(positions)
  # Assign the architecture names to the ticks.
  axis.set_xticklabels(modelNames, rotation=20, ha="right", fontsize=9)
  # Annotate every bar with its exact parameter count.
  for position, parameterCount in zip(positions, parameterCounts):
    # Place the formatted count annotation above the bar.
    axis.annotate("{:,.0f}".format(parameterCount), (position, parameterCount), textcoords="offset points",
                  xytext=(0, 4), ha="center", fontsize=8)
  # Set the horizontal axis label of the panel.
  axis.set_xlabel("Architecture")
  # Set the vertical axis label of the panel.
  axis.set_ylabel("Parameter count")
  # Set the title of the panel.
  axis.set_title("Parameter count comparison")
  # Add a light grid for readability.
  axis.grid(True, axis="y", linestyle="--", alpha=0.6)
  # Resolve the output path of the figure.
  figurePath = Path(outputDirectory) / "ParameterCountComparison.png"
  # Save the figure with the configured resolution.
  plt.savefig(figurePath, dpi=figureDpi, bbox_inches="tight")
  # Close the figure to free memory.
  plt.close(figure)
  # Print the completion message of the figure.
  fprint("Parameter-count figure saved to " + str(figurePath))


# Write the human-readable interpretation of the efficiency profiles.
def WriteEfficiencyInterpretation(profileRecords, summaryDictionary, outputPath):
  '''
  Write the plain-text findings of the profiling phase next to its outputs.
  '''
  # Initialize the list of the interpretation paragraphs.
  paragraphs = []
  # Open the purpose paragraph with the profiling protocol description.
  paragraphs.append(
    "This phase profiles the inference efficiency of every architecture of the configured ModelName grid. Each architecture was rebuilt fresh through the frozen Phase1 factory with the configured BaseChannels, Depth, UpMode, Norm, Dropout, and InputChannels values, so the numbers below measure the cost of the architecture itself and not of any trained checkpoint. The segmentation heads use {} output channels (source: {}) and the profiling ran on device {} with a dummy input batch of shape (1, {}, {}, {}).".format(
      summaryDictionary["NumClasses"], summaryDictionary["NumClassesSource"], summaryDictionary["Device"],
      summaryDictionary["InputChannels"], summaryDictionary["ImageSize"], summaryDictionary["ImageSize"]))
  # Note the documented fallback of the class resolution when it was used.
  if (summaryDictionary["NumClassesSource"] == "Fallback"):
    # Explain that no metrics file was found and the fallback channel count was used.
    paragraphs.append(
      "No Seed-*/<Split>EvaluationMetrics.json file was found under the base output directory, so the profiling heads fell back to the documented fallback of {} output channels. Re-run the main pipeline (or point OutputDir at a completed grid) to profile the architectures with the recorded class count.".format(
        summaryDictionary["NumClasses"]))
  # Build the per-architecture findings paragraph.
  findingLines = []
  # Iterate over every profiled architecture of the grid.
  for record in profileRecords:
    # Format one findings line of the current architecture.
    findingLines.append(
      "  - {}: {:,.0f} parameters, {:.4f} GFLOPs, {:.4f} ms average latency ({}), {:.2f} samples/s, {:.2f} MB inference memory, {:.2f} MB training memory.".format(
        record["ModelName"], record["ParameterCount"], record["TotalGFLOPs"], record["AverageLatencyMs"],
        record["LatencySource"], record["InferenceSamplesPerSec"], record["PeakMemoryMb"], record["TrainingMemoryMb"]))
  # Append the per-architecture findings paragraph.
  paragraphs.append("Per-architecture findings:\n" + "\n".join(findingLines))
  # Resolve the fastest architecture of the grid by the average latency.
  fastestRecord = min(profileRecords, key=lambda record: record["AverageLatencyMs"])
  # Resolve the heaviest architecture of the grid by the parameter count.
  heaviestRecord = max(profileRecords, key=lambda record: record["ParameterCount"])
  # Resolve the hungriest architecture of the grid by the inference memory.
  hungriestRecord = max(profileRecords, key=lambda record: record["PeakMemoryMb"])
  # Append the comparative findings paragraph.
  paragraphs.append(
    "Comparative findings: {} is the fastest architecture at {:.4f} ms per sample, {} carries the most parameters with {:,.0f}, and {} needs the most inference memory at {:.2f} MB. The latency column mixes the two measurement paths of the validation guard: rows stamped HmbMicroBenchmark derive their per-sample time from the profiled GFLOPs and an empirical GEMM measurement of the device, while rows stamped LocalMeasureLatency were re-measured with the synchronized warmup-plus-timed forward harness after the profiler returned an invalid value.".format(
      fastestRecord["ModelName"], fastestRecord["AverageLatencyMs"], heaviestRecord["ModelName"],
      heaviestRecord["ParameterCount"], hungriestRecord["ModelName"], hungriestRecord["PeakMemoryMb"]))
  # Append the caveats and downstream paragraph.
  paragraphs.append(
    "Caveats: the absolute latencies and throughputs depend on the profiling device and its instantaneous load, so they should be compared across architectures rather than taken as deployment numbers. The memory columns are analytical estimates of the parameter, activation, and optimizer-state footprint at FP32 precision rather than allocator readings. Phase 16 consumes EfficiencyProfiling.csv to build the accuracy-efficiency Pareto fronts of the experiment grid; when this table is missing, that phase re-runs the same profiling protocol inline.")
  # Write the assembled interpretation to the output path.
  Path(outputPath).write_text("\n\n".join(paragraphs) + "\n", encoding="utf-8")
  # Print the completion message of the interpretation file.
  fprint("Interpretation text saved to " + str(outputPath))


# Define the main execution block of the profiling phase.
if (__name__ == "__main__"):
  # Print the startup banner of the phase.
  fprint("Starting the inference efficiency profiling phase (Phase 9).")
  # Apply the HMB publication style to matplotlib.
  UpdateMatplotlibSettings()

  # Initialize the argument parser for command-line interface.
  parser = argparse.ArgumentParser(description="Inference Efficiency Profiling (Phase 9)")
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
  # Resolve the profiling device from the configuration.
  device = ResolveProfileDevice(config.get("Device", "auto"))
  # Print the resolved profiling device.
  fprint("Profiling on device: {}.".format(device))
  # Resolve the segmentation class count for the profiling heads.
  numClasses, classSource = ResolveProfilingClassCount(baseOutputDir)
  # Print the resolved class count and its source.
  fprint("Resolved class count for the profiling heads: {} (source: {}).".format(numClasses, classSource))
  # Explain the documented fallback when no metrics file was found.
  if (classSource == "Fallback"):
    # Print the explicit fallback disclaimer of the class resolution.
    fprint(
      "No Seed-*/<Split>EvaluationMetrics.json file was found - falling back to {} output channels for the profiling heads.".format(
        FALLBACK_CLASS_COUNT))

  # Extract the efficiency profiling knobs of the shared section.
  paretoConfig = config.get("EfficiencyPareto", {}) or {}
  # Read the warmup iterations of the latency re-measurement.
  latencyWarmupIterations = int(paretoConfig.get("LatencyWarmupIterations", 10))
  # Read the timed iterations of the latency re-measurement.
  latencyMeasureIterations = int(paretoConfig.get("LatencyMeasureIterations", 100))
  # Read the figure resolution of the exported figures.
  figureDpi = int(paretoConfig.get("Dpi", 720))

  # Resolve the configured model grid of the profiling phase.
  configuredModels = config.get("ModelName", ["UNet"]) or ["UNet"]
  # Normalize a single model name string into a one-entry list.
  if (isinstance(configuredModels, str)):
    # Wrap the single configured name into a list.
    configuredModels = [configuredModels]
  # Initialize the validated architecture grid of the phase.
  modelNames = []
  # Iterate over every configured model entry.
  for modelEntry in configuredModels:
    # Validate the entry against the frozen architecture registry.
    resolvedEntry = ResolveModelName(modelEntry)
    # Append the resolved name when it is new to the grid.
    if (resolvedEntry not in modelNames):
      # Append the resolved architecture name to the grid.
      modelNames.append(resolvedEntry)
  # Print the profiled architecture grid of the phase.
  fprint("Profiling the configured architecture grid: {}".format(", ".join(modelNames)))

  # Define the output directory of the profiling phase.
  outputDirectory = Path(baseOutputDir) / "EfficiencyProfiling"
  # Create the output directory when it does not exist.
  outputDirectory.mkdir(parents=True, exist_ok=True)

  # Initialize the list of the per-architecture profiling records.
  profileRecords = []
  # Iterate over every architecture of the configured grid.
  for modelName in tqdm(modelNames, desc="Profiling architectures", leave=False):
    # Profile the current fresh architecture of the grid.
    profileRecord = ProfileOneArchitecture(modelName, numClasses, device, config, latencyWarmupIterations,
                                           latencyMeasureIterations)
    # Append the profiling record to the list.
    profileRecords.append(profileRecord)
    # Print the profiling status of the current architecture.
    fprint(
      "Profiled {}: parameters={:,.0f}, GFLOPs={:.4f} ({}), latency={:.4f} ms ({}), throughput={:.2f} samples/s, inference memory={:.2f} MB, training memory={:.2f} MB.".format(
        profileRecord["ModelName"], profileRecord["ParameterCount"], profileRecord["TotalGFLOPs"],
        profileRecord["GflopsSource"], profileRecord["AverageLatencyMs"], profileRecord["LatencySource"],
        profileRecord["InferenceSamplesPerSec"], profileRecord["PeakMemoryMb"], profileRecord["TrainingMemoryMb"]))

  # Raise an informative error when no architecture completed the profiling.
  if (not profileRecords):
    # Raise the empty-grid failure of the phase.
    raise RuntimeError("No architecture of the configured grid completed the efficiency profiling.")

  # Assemble the profiling table with the documented column contract.
  csvFrame = pandas.DataFrame(profileRecords)[EFFICIENCY_COLUMNS]
  # Export the profiling table to the CSV file.
  csvFrame.to_csv(outputDirectory / "EfficiencyProfiling.csv", index=False)
  # Print the completion message of the profiling table.
  fprint("Efficiency profiling table saved to " + str(outputDirectory / "EfficiencyProfiling.csv"))

  # Plot the latency-versus-cost scatter of the profiled architectures.
  PlotLatencyVsGFLOPs(profileRecords, outputDirectory, figureDpi)
  # Plot the parameter-count comparison bars of the profiled architectures.
  PlotParameterCountBars(profileRecords, outputDirectory, figureDpi)

  # Assemble the summary dictionary with CamelCase keys.
  summaryDictionary = {
    "Device"                  : str(device),
    "ImageSize"               : int(config.get("ImageSize", 256)),
    "InputChannels"           : int(config.get("InputChannels", 3)),
    "BaseChannels"            : int(config.get("BaseChannels", 64)),
    "Depth"                   : int(config.get("Depth", 4)),
    "UpMode"                  : str(config.get("UpMode", "transpose")),
    "Norm"                    : str(config.get("Norm", "batch")),
    "Dropout"                 : float(config.get("Dropout", 0.0)),
    "NumClasses"              : int(numClasses),
    "NumClassesSource"        : classSource,
    "LatencyWarmupIterations" : latencyWarmupIterations,
    "LatencyMeasureIterations": latencyMeasureIterations,
    "Dpi"                     : figureDpi,
    "NumModels"               : len(profileRecords),
    "Models"                  : profileRecords,
  }
  # Write the summary dictionary to the summary JSON file.
  with open(outputDirectory / "EfficiencySummary.json", "w") as jsonFile:
    # Serialize the summary with indentation and the numpy encoder.
    json.dump(summaryDictionary, jsonFile, indent=4, cls=NumpyEncoder)
  # Print the completion message of the summary file.
  fprint("Efficiency summary saved to " + str(outputDirectory / "EfficiencySummary.json"))

  # Write the human-readable interpretation of the profiling results.
  WriteEfficiencyInterpretation(profileRecords, summaryDictionary, outputDirectory / "Interpretation.txt")
  # Print the final completion message of the phase.
  fprint("Inference efficiency profiling complete. Results saved to " + str(outputDirectory))

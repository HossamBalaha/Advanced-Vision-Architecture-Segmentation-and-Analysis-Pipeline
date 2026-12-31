# ===============================================================================
# PHASE 5 - ROBUSTNESS AND PERTURBATION ANALYSIS.
# ===============================================================================
# This module resolves the reference experiment of the segmentation grid, rebuilds its best checkpoint per seed, and measures the segmentation robustness under the HMB image perturbation families across the configured severity levels.

# Import the argparse module for command-line interface.
import argparse
# Import the csv module for writing the robustness table.
import csv
# Import the json module for data serialization.
import json
# Import the traceback module for detailed error reports.
import traceback
# Import the numpy module under the alias used by the HMB helpers.
import numpy as np
# Import the torch module for tensor computations.
import torch
# Import the HMB image perturbation helpers.
from HMB.ImagesHelper import AddGaussianNoise, AddSpeckleNoise, ApplyJPEGCompression, ChangeBrightness, ChangeContrast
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
# Import the Path module for filesystem paths.
from pathlib import Path
# Import the Image module from PIL.
from PIL import Image
# Import the tqdm module for progress bars.
from tqdm import tqdm

# Import the frozen engine helpers of the training pipeline.
from Phase1_PyTorchUNetSegmentationPipeline import BuildSegmentationModel, ComputePredictionFromLogits, \
  ComputeSampleMetrics, LoadSegmentationPair, PyTorchSegmentationDataPipeline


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


# Build the registry of the supported perturbation families with their level semantics.
def BuildPerturbationRegistry():
  '''
  Map every supported perturbation name to its HMB helper call.

  The severity level is a dimensionless fraction of the configured grid and
  maps to the native helper parameters as follows: the gaussian family passes
  the level as the noise sigma of the HMB helper, whose sigma is measured in
  the zero to two hundred fifty-five intensity units of the HMB
  implementation; the brightness and contrast families scale the image by a
  factor of one plus the level; the jpeg family degrades the compression
  quality to the integer part of ninety-five times one minus the level; and
  the speckle family passes the level as the multiplicative noise variance.
  '''

  # Initialize the perturbation registry.
  registry = {}
  # Register the additive gaussian noise family with the level as the noise sigma.
  registry["gaussian"] = lambda image, level, seed: AddGaussianNoise(image, sigma=float(level), seed=seed)
  # Register the brightness family with the one-plus-level scaling factor.
  registry["brightness"] = lambda image, level, seed: ChangeBrightness(image, factor=1.0 + float(level))
  # Register the jpeg compression family with the degrading quality mapping.
  registry["jpeg"] = lambda image, level, seed: ApplyJPEGCompression(image,
                                                                     quality=int(max(1, 95.0 * (1.0 - float(level)))))
  # Register the multiplicative speckle noise family with the level as the variance.
  registry["speckle"] = lambda image, level, seed: AddSpeckleNoise(image, var=float(level), seed=seed)
  # Register the contrast family with the one-plus-level scaling factor.
  registry["contrast"] = lambda image, level, seed: ChangeContrast(image, factor=1.0 + float(level))
  # Return the perturbation registry.
  return registry


# Preprocess one perturbed PIL image with the LoadSegmentationPair semantics.
def PreprocessPerturbedImage(pilImage, imageSize, inputChannels):
  '''
  Resize and normalize one PIL image exactly like the training preprocessing.

  The helper mirrors the Phase1 LoadSegmentationPair image path in memory: the
  image is converted to RGB, resized with bilinear interpolation to the target
  size, scaled to the zero to one range, and collapsed to luminance when a
  single input channel is configured.
  '''

  # Convert the image to the RGB convention of the training preprocessing.
  rgbImage = pilImage.convert("RGB")
  # Resize the image with the bilinear interpolation of the training preprocessing.
  resizedImage = rgbImage.resize((imageSize, imageSize), Image.BILINEAR)
  # Convert the resized image to the floating-point array of the zero to one range.
  imageArray = np.asarray(resizedImage, dtype=np.float32) / 255.0
  # Collapse the RGB image to luminance when a single input channel is configured.
  if (inputChannels == 1):
    # Compute the luminance of the resized image.
    imageArray = (imageArray[:, :, 0] * 0.299 + imageArray[:, :, 1] * 0.587 + imageArray[:, :, 2] * 0.114).astype(
      np.float32)
    # Add the channel axis back after the luminance collapse.
    imageArray = imageArray[:, :, np.newaxis]
  # Return the preprocessed image array.
  return imageArray


# Run one batched forward pass and return the predicted label maps.
def PredictLabelMaps(model, imageArrays, device, taskMode):
  '''
  Convert a list of preprocessed image arrays into predicted label maps.
  '''

  # Stack the image arrays into the batch-first tensor layout.
  inputTensor = torch.from_numpy(np.ascontiguousarray(np.stack(imageArrays, axis=0).transpose(0, 3, 1, 2))).float()
  # Move the input batch to the target device.
  inputTensor = inputTensor.to(device)
  # Disable the gradient computation of the inference pass.
  with torch.no_grad():
    # Run the forward pass of the segmentation model.
    logits = model(inputTensor)
    # Convert the logits into the probability and label maps.
    _, labelMaps = ComputePredictionFromLogits(logits, taskMode)
  # Return the predicted label maps of the batch.
  return labelMaps


# Plot the per-family degradation curves of the robustness grid.
def PlotDegradationCurves(baselineRecord, combinationRecords, activePerturbations, outputDir, dpi):
  '''
  Draw the mean Dice of every perturbation family across the severity levels.
  '''

  # Create the degradation curve figure.
  figure, axis = plt.subplots(figsize=(9, 6))
  # Draw the clean baseline reference line.
  axis.axhline(baselineRecord["MeanDice"], linestyle="--", color="grey", linewidth=1.4,
               label=f"Clean baseline ({baselineRecord['MeanDice']:.4f})")
  # Iterate over every active perturbation family.
  for familyIdx, familyName in enumerate(activePerturbations):
    # Collect the severity levels of the family in the grid order.
    familySeverities = [record["Severity"] for record in combinationRecords if (record["Perturbation"] == familyName)]
    # Collect the mean Dice values of the family in the grid order.
    familyDices = [record["MeanDice"] for record in combinationRecords if (record["Perturbation"] == familyName)]
    # Draw the degradation line of the current family.
    axis.plot(familySeverities, familyDices, marker="o", linewidth=2.0, color=plt.cm.tab10(familyIdx % 10),
              label=familyName)
  # Set the x-axis label of the degradation curves.
  axis.set_xlabel("Severity level", fontsize=12, fontweight="bold")
  # Set the y-axis label of the degradation curves.
  axis.set_ylabel("Mean Dice", fontsize=12, fontweight="bold")
  # Set the title of the degradation curves.
  axis.set_title("Segmentation Robustness Under Perturbations", fontsize=14, fontweight="bold")
  # Add the grid lines of the degradation curves.
  axis.grid(True, linestyle="--", alpha=0.6)
  # Add the family legend to the figure.
  axis.legend(loc="best", fontsize=10)
  # Adjust the figure layout.
  figure.tight_layout()
  # Resolve the figure file path.
  figurePath = str(Path(outputDir) / "RobustnessDegradationCurves.png")
  # Save the degradation curve figure.
  figure.savefig(figurePath, dpi=dpi, bbox_inches="tight")
  # Close the degradation curve figure.
  plt.close(figure)
  # Report the saved figure path.
  fprint(f"Robustness degradation curves saved to {figurePath}")


# Plot the severity-by-perturbation heatmap of the relative Dice degradation.
def PlotDegradationHeatmap(combinationRecords, activePerturbations, severityLevels, outputDir, dpi):
  '''
  Draw the relative Dice degradation matrix of the robustness grid.
  '''

  # Assemble the relative degradation matrix with one row per family.
  degradationMatrix = np.zeros((len(activePerturbations), len(severityLevels)), dtype=np.float64)
  # Build the lookup of every combination record by its family and severity.
  cellLookup = {(record["Perturbation"], record["Severity"]): record for record in combinationRecords}
  # Iterate over every active perturbation family.
  for familyIdx, familyName in enumerate(activePerturbations):
    # Iterate over every severity column of the grid.
    for levelIdx, levelValue in enumerate(severityLevels):
      # Resolve the combination record of the current cell.
      cellRecord = cellLookup.get((familyName, float(levelValue)))
      # Store the relative degradation of the current cell guarded against missing records.
      degradationMatrix[familyIdx, levelIdx] = float(cellRecord["RelativeDegradation"]) if (
        cellRecord is not None) else 0.0
  # Convert the relative degradation fractions to percentages for the display.
  degradationPercent = 100.0 * degradationMatrix
  # Create the heatmap figure.
  figure, axis = plt.subplots(figsize=(max(6.0, 1.6 * len(severityLevels)), max(4.0, 1.1 * len(activePerturbations))))
  # Draw the heatmap image of the relative degradation percentages.
  heatImage = axis.imshow(degradationPercent, cmap="OrRd", aspect="auto", vmin=0.0)
  # Set the row tick labels of the perturbation families.
  axis.set_yticks(range(len(activePerturbations)))
  # Label the row ticks with the perturbation family names.
  axis.set_yticklabels(activePerturbations, fontsize=11)
  # Set the column tick labels of the severity levels.
  axis.set_xticks(range(len(severityLevels)))
  # Label the column ticks with the compact severity strings.
  axis.set_xticklabels([f"{float(v):g}" for v in severityLevels], fontsize=11)
  # Set the x-axis label of the heatmap.
  axis.set_xlabel("Severity level", fontsize=12, fontweight="bold")
  # Set the y-axis label of the heatmap.
  axis.set_ylabel("Perturbation family", fontsize=12, fontweight="bold")
  # Set the title of the heatmap.
  axis.set_title("Relative Dice Degradation vs Clean Baseline", fontsize=14, fontweight="bold")
  # Iterate over every heatmap cell for the annotations.
  for familyIdx in range(len(activePerturbations)):
    # Iterate over every severity column of the cell annotations.
    for levelIdx in range(len(severityLevels)):
      # Annotate the cell with its relative degradation percentage.
      axis.text(levelIdx, familyIdx, f"{degradationPercent[familyIdx, levelIdx]:.1f}%", ha="center", va="center",
                fontsize=10, color="black")
  # Add the colorbar of the relative degradation scale.
  colorBar = figure.colorbar(heatImage, ax=axis)
  # Label the colorbar of the heatmap.
  colorBar.set_label("Relative Dice degradation (%)", fontsize=11)
  # Adjust the figure layout.
  figure.tight_layout()
  # Resolve the figure file path.
  figurePath = str(Path(outputDir) / "RobustnessHeatmap.png")
  # Save the heatmap figure.
  figure.savefig(figurePath, dpi=dpi, bbox_inches="tight")
  # Close the heatmap figure.
  plt.close(figure)
  # Report the saved figure path.
  fprint(f"Robustness heatmap saved to {figurePath}")


# Write the plain-text interpretation of the robustness analysis.
def WriteRobustnessInterpretation(outputDir, summary):
  '''
  Write the human-readable findings next to the robustness artifacts.
  '''

  # Initialize the interpretation line collector.
  lines = []
  # Append the title banner of the interpretation.
  lines.append("ROBUSTNESS AND PERTURBATION ANALYSIS - INTERPRETATION")
  # Append the separator line of the banner.
  lines.append("=" * 52)
  # Append the empty spacing line.
  lines.append("")
  # Append the provenance line of the analysis.
  lines.append(
    f"Reference experiment: {summary['ExperimentName']} | Seed folder: {summary['Seed']} | Split: {summary['Split']} | Samples: {summary['NumSamples']} (capped at the first {summary['SampleCap']} samples of the split file order).")
  # Append the methodology note of the deterministic sample cap.
  lines.append(
    "The evaluation uses the first samples of the split in the sorted dataset file order, which equals the loader order of the unshuffled validation and testing splits, so the subset choice is fully deterministic and reproducible.")
  # Append the methodology note of the perturbation protocol.
  lines.append(
    "Every source image is opened as a PIL RGB image, perturbed by the HMB helper of its family, and then reloaded through the Phase1 LoadSegmentationPair semantics (bilinear resize to the model image size and zero-to-one normalization) before inference.")
  # Append the methodology note of the level semantics.
  lines.append(
    "Level semantics: gaussian uses the level as the noise sigma of the HMB helper in zero-to-two-hundred-fifty-five intensity units; brightness and contrast scale the image by a factor of one plus the level; jpeg uses the quality int(max(1, 95 * (1 - level))); speckle uses the level as the multiplicative noise variance.")
  # Append the methodology note of the seeded perturbation draws.
  lines.append(
    f"The stochastic families are seeded deterministically with the sampling seed {summary['SamplingSeed']} plus the sample index, so every run reproduces the exact same perturbation draws.")
  # Append the methodology note of the metric convention.
  lines.append(
    "Per-sample Dice and IoU are computed with the Phase1 per-sample metric block against the clean ground-truth masks, the same convention as the exported prediction tables.")
  # Append the empty spacing line.
  lines.append("")
  # Append the baseline section banner.
  lines.append("CLEAN BASELINE")
  # Append the baseline statistics line.
  lines.append(
    f"Clean baseline: MeanDice={summary['Baseline']['MeanDice']:.4f} | MeanIoU={summary['Baseline']['MeanIoU']:.4f} | StdDice={summary['Baseline']['StdDice']:.4f} over {summary['Baseline']['NumSamples']} samples.")
  # Append the empty spacing line.
  lines.append("")
  # Append the per-family section banner.
  lines.append("PER-FAMILY DEGRADATION AT THE MAXIMUM SEVERITY")
  # Iterate over every family score at the maximum severity.
  for familyName, familyScore in summary["FamilyScoresAtMaxSeverity"].items():
    # Resolve the full record of the family at the maximum severity.
    familyRecord = next((record for record in summary["Rows"] if
                         ((record["Perturbation"] == familyName) and (record["Severity"] == summary["MaxSeverity"]))),
                        None)
    # Append the family statistics line when the record exists.
    if (familyRecord is not None):
      # Append the degradation line of the family.
      lines.append(
        f"- {familyName} at severity {summary['MaxSeverity']:g}: MeanDice={familyRecord['MeanDice']:.4f} | DiceDelta={familyRecord['DiceDelta']:+.4f} | RelativeDegradation={100.0 * familyRecord['RelativeDegradation']:.1f}%.")
  # Append the empty spacing line.
  lines.append("")
  # Append the ranking section banner.
  lines.append("RANKING AND RECOMMENDATION")
  # Append the most robust family conclusion.
  lines.append(
    f"The most robust family at the maximum severity is \"{summary['MostRobustFamily']}\" and the most fragile family is \"{summary['LeastRobustFamily']}\".")
  # Append the recommendation line.
  lines.append(
    "Families whose curves stay close to the clean baseline across the severity grid are safe under that acquisition or compression corruption; families with a steep monotone decline deserve targeted augmentation or post-processing before deployment.")
  # Append the flat-curve caveat of insensitive models.
  lines.append(
    "A curve that exactly hugs the clean baseline at every severity means the perturbation never flipped a predicted label on the evaluated subset, which is expected for undertrained or strongly biased models whose argmax barely reacts to the input; compare the perturbed mean Dice with the clean standard deviation before concluding genuine robustness.")
  # Append the guard note of the relative degradation.
  lines.append(
    "Negative relative degradation values mean the perturbed Dice exceeded the clean baseline, which can happen when the model is undertrained or the perturbation accidentally regularizes the images; the clean Dice is near zero in that case, so read those cells with care.")
  # Resolve the interpretation file path.
  interpretationPath = Path(outputDir) / "Interpretation.txt"
  # Write the interpretation text next to the figures.
  with open(interpretationPath, "w", encoding="utf-8") as textFile:
    # Write every interpretation line with a trailing newline.
    textFile.write("\n".join(lines) + "\n")
  # Report the saved interpretation path.
  fprint(f"Interpretation saved to {interpretationPath}")


# Run the complete robustness analysis of one seed folder.
def RunRobustnessAnalysisForSeed(seedDir, config, splitName, device, dataDir, batchSize, numWorkers, splitRatio,
                                 splitSeed, perturbations, severityLevels, maxSamples, samplingSeed, dpi):
  '''
  Rebuild one seed run, sweep the perturbation grid, and export every artifact.
  '''

  # Report the start of the per-seed robustness analysis.
  fprint(f"Starting the robustness analysis of {seedDir} on the {splitName} split.")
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
  # Resolve the loader of the evaluated split.
  splitLoader = getattr(pipeline, splitName.lower(), None)
  # Raise a clear error when the evaluated split carries no loader.
  if (splitLoader is None):
    # Shut down the pipeline workers before failing.
    pipeline.Shutdown()
    # Fail loudly because the analysis needs the split samples.
    raise ValueError(f"Split \"{splitName}\" carries no data loader in the data pipeline.")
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
  # Move the model to the target device.
  model = model.to(device)
  # Switch the model to evaluation mode.
  model.eval()
  # Resolve the dataset of the evaluated split.
  splitDataset = splitLoader.dataset
  # Resolve the deterministic sample cap of the evaluation.
  sampleCap = int(maxSamples) if (maxSamples is not None) else int(len(splitDataset))
  # Resolve the evaluated sample count after the deterministic cap.
  sampleCount = max(0, min(sampleCap, len(splitDataset)))
  # Raise a clear error when the capped subset is empty.
  if (sampleCount == 0):
    # Shut down the pipeline workers before failing.
    pipeline.Shutdown()
    # Fail loudly because the robustness sweep needs samples.
    raise ValueError(f"Split \"{splitName}\" carries no samples for the robustness analysis.")
  # Report the capped subset size of the evaluation.
  fprint(f"Evaluating the first {sampleCount} sample(s) of the {splitName} split (cap: {sampleCap}).")
  # Resolve the capped image file list of the evaluation.
  imageFiles = list(splitDataset.imageFiles[:sampleCount])
  # Resolve the capped mask file list of the evaluation.
  maskFiles = list(splitDataset.maskFiles[:sampleCount])
  # Initialize the clean ground-truth label map collector.
  gtMaps = []
  # Load the clean ground-truth label maps of the capped samples.
  for sampleIdx in range(sampleCount):
    # Load the aligned image and mask arrays through the Phase1 loader.
    _, gtMap = LoadSegmentationPair(imageFiles[sampleIdx], maskFiles[sampleIdx], imageSize, inputChannels)
    # Collect the ground-truth label map of the sample.
    gtMaps.append(gtMap)
  # Resolve the chunk start indices of the batched inference.
  chunkStarts = list(range(0, sampleCount, batchSize))
  # Initialize the clean per-sample Dice collector.
  cleanDiceValues, cleanIouValues = [], []
  # Iterate over the inference chunks of the clean baseline with a progress bar.
  for chunkStart in tqdm(chunkStarts, desc="Clean baseline", leave=False):
    # Resolve the chunk end index.
    chunkEnd = min(chunkStart + batchSize, sampleCount)
    # Initialize the clean image array collector of the chunk.
    chunkImages = []
    # Iterate over every sample of the chunk.
    for sampleIdx in range(chunkStart, chunkEnd):
      # Open the source image of the sample.
      with Image.open(imageFiles[sampleIdx]) as openedImage:
        # Convert the source image to the RGB convention.
        sourceImage = openedImage.convert("RGB")
      # Preprocess the clean source image with the training semantics.
      chunkImages.append(PreprocessPerturbedImage(sourceImage, imageSize, inputChannels))
    # Run the batched forward pass of the clean chunk.
    labelMaps = PredictLabelMaps(model, chunkImages, device, taskMode)
    # Iterate over every sample of the chunk.
    for offsetIdx in range(chunkEnd - chunkStart):
      # Resolve the predicted label map of the sample.
      predMap = labelMaps[offsetIdx]
      # Compute the per-sample metric block against the clean ground truth.
      sampleMetrics = ComputeSampleMetrics(predMap, gtMaps[chunkStart + offsetIdx], classLabels, taskMode)
      # Collect the clean Dice of the sample.
      cleanDiceValues.append(float(sampleMetrics.get("Dice", 0.0)))
      # Collect the clean IoU of the sample.
      cleanIouValues.append(float(sampleMetrics.get("IoU", 0.0)))
  # Assemble the clean baseline record of the table.
  baselineRecord = {
    "Perturbation": "Clean",
    "Severity"    : 0.0,
    "MeanDice"    : float(np.mean(cleanDiceValues)) if (len(cleanDiceValues) > 0) else 0.0,
    "MeanIoU"     : float(np.mean(cleanIouValues)) if (len(cleanIouValues) > 0) else 0.0,
    "StdDice"     : float(np.std(cleanDiceValues)) if (len(cleanDiceValues) > 0) else 0.0,
    "NumSamples"  : int(len(cleanDiceValues)),
  }
  # Attach the zero Dice delta of the clean baseline row.
  baselineRecord["DiceDelta"] = 0.0
  # Attach the zero relative degradation of the clean baseline row.
  baselineRecord["RelativeDegradation"] = 0.0
  # Build the perturbation registry of the supported HMB families.
  registry = BuildPerturbationRegistry()
  # Initialize the active perturbation family collector.
  activePerturbations = []
  # Initialize the skipped perturbation name collector.
  skippedPerturbations = []
  # Iterate over every configured perturbation name.
  for perturbationName in perturbations:
    # Normalize the perturbation name to the registry convention.
    normalizedName = str(perturbationName).strip().lower()
    # Warn and skip the families unknown to the HMB helpers.
    if (normalizedName not in registry):
      # Print the explicit warning of the unsupported family.
      fprint(
        f"Warning: perturbation \"{perturbationName}\" is unknown to the supported HMB helper families {sorted(registry.keys())}; skipping it.")
      # Record the skipped family name.
      skippedPerturbations.append(str(perturbationName))
      # Continue to the next configured family.
      continue
    # Keep the supported perturbation family.
    activePerturbations.append(normalizedName)
  # Raise an explicit error when no configured family remains.
  if (len(activePerturbations) == 0):
    # Shut down the pipeline workers before failing.
    pipeline.Shutdown()
    # Fail loudly because the sweep needs at least one family.
    raise ValueError(
      f"No supported perturbation family remains after the configuration check (supported: {sorted(registry.keys())}).")
  # Raise an explicit error when the severity grid is empty.
  if (len(severityLevels) == 0):
    # Shut down the pipeline workers before failing.
    pipeline.Shutdown()
    # Fail loudly because the sweep needs at least one severity level.
    raise ValueError("The configured Robustness.SeverityLevels list is empty; at least one severity level is required.")
  # Report the resolved evaluation grid.
  fprint(
    f"Robustness grid: {len(activePerturbations)} family(ies) x {len(severityLevels)} severity level(s) over {sampleCount} sample(s).")
  # Build the work list of the perturbation grid in the configuration order.
  workItems = [(familyName, float(levelValue)) for familyName in activePerturbations for levelValue in severityLevels]
  # Initialize the combination record collector.
  combinationRecords = []
  # Iterate over the perturbation grid with a progress bar.
  for familyName, levelValue in tqdm(workItems, desc="Evaluating perturbations", leave=False):
    # Initialize the per-sample Dice collector of the combination.
    comboDiceValues, comboIouValues = [], []
    # Iterate over the inference chunks of the capped samples.
    for chunkStart in chunkStarts:
      # Resolve the chunk end index.
      chunkEnd = min(chunkStart + batchSize, sampleCount)
      # Initialize the perturbed image array collector of the chunk.
      chunkImages = []
      # Iterate over every sample of the chunk.
      for sampleIdx in range(chunkStart, chunkEnd):
        # Open the source image of the sample.
        with Image.open(imageFiles[sampleIdx]) as openedImage:
          # Convert the source image to the RGB convention.
          sourceImage = openedImage.convert("RGB")
        # Apply the perturbation of the current family and severity with the per-sample deterministic seed.
        perturbedImage = registry[familyName](sourceImage, levelValue, int(samplingSeed) + sampleIdx)
        # Preprocess the perturbed image with the training semantics.
        chunkImages.append(PreprocessPerturbedImage(perturbedImage, imageSize, inputChannels))
      # Run the batched forward pass of the perturbed chunk.
      labelMaps = PredictLabelMaps(model, chunkImages, device, taskMode)
      # Iterate over every sample of the chunk.
      for offsetIdx in range(chunkEnd - chunkStart):
        # Resolve the predicted label map of the sample.
        predMap = labelMaps[offsetIdx]
        # Compute the per-sample metric block against the clean ground truth.
        sampleMetrics = ComputeSampleMetrics(predMap, gtMaps[chunkStart + offsetIdx], classLabels, taskMode)
        # Collect the Dice of the sample.
        comboDiceValues.append(float(sampleMetrics.get("Dice", 0.0)))
        # Collect the IoU of the sample.
        comboIouValues.append(float(sampleMetrics.get("IoU", 0.0)))
    # Assemble the aggregate record of the combination.
    combinationRecords.append({
      "Perturbation": familyName,
      "Severity"    : float(levelValue),
      "MeanDice"    : float(np.mean(comboDiceValues)) if (len(comboDiceValues) > 0) else 0.0,
      "MeanIoU"     : float(np.mean(comboIouValues)) if (len(comboIouValues) > 0) else 0.0,
      "StdDice"     : float(np.std(comboDiceValues)) if (len(comboDiceValues) > 0) else 0.0,
      "NumSamples"  : int(len(comboDiceValues)),
    })
  # Attach the Dice delta and the relative degradation of every combination.
  for record in combinationRecords:
    # Compute the absolute Dice delta against the clean baseline.
    record["DiceDelta"] = float(record["MeanDice"] - baselineRecord["MeanDice"])
    # Resolve the relative degradation guarded against a zero baseline.
    record["RelativeDegradation"] = float(
      (baselineRecord["MeanDice"] - record["MeanDice"]) / baselineRecord["MeanDice"]) if (
      abs(baselineRecord["MeanDice"]) > 1e-12) else 0.0
  # Resolve the maximum severity level of the grid.
  maxSeverity = max(float(v) for v in severityLevels)
  # Collect the family mean Dice values at the maximum severity.
  familyScoresAtMaxSeverity = {record["Perturbation"]: record["MeanDice"] for record in combinationRecords if
                               (record["Severity"] == maxSeverity)}
  # Resolve the most robust family at the maximum severity.
  mostRobustFamily = max(familyScoresAtMaxSeverity, key=familyScoresAtMaxSeverity.get) if (
    len(familyScoresAtMaxSeverity) > 0) else "None"
  # Resolve the most fragile family at the maximum severity.
  leastRobustFamily = min(familyScoresAtMaxSeverity, key=familyScoresAtMaxSeverity.get) if (
    len(familyScoresAtMaxSeverity) > 0) else "None"
  # Resolve the analysis output directory of the seed folder.
  outputDir = seedDir / "RobustnessAnalysis"
  # Create the analysis output directory.
  outputDir.mkdir(parents=True, exist_ok=True)
  # Plot the per-family degradation curves of the grid.
  PlotDegradationCurves(baselineRecord, combinationRecords, activePerturbations, outputDir, dpi)
  # Plot the severity-by-perturbation heatmap of the relative degradation.
  PlotDegradationHeatmap(combinationRecords, activePerturbations, severityLevels, outputDir, dpi)
  # Resolve the robustness table path.
  resultsCsvPath = outputDir / "RobustnessResults.csv"
  # Open the robustness table for writing.
  with open(resultsCsvPath, "w", newline="") as csvFile:
    # Create the CSV writer of the robustness table.
    csvWriter = csv.writer(csvFile)
    # Write the header row of the robustness table.
    csvWriter.writerow(["Perturbation", "Severity", "MeanDice", "MeanIoU", "DiceDelta", "StdDice", "NumSamples"])
    # Write the clean baseline row of the table.
    csvWriter.writerow([baselineRecord["Perturbation"], baselineRecord["Severity"], baselineRecord["MeanDice"],
                        baselineRecord["MeanIoU"], baselineRecord["DiceDelta"], baselineRecord["StdDice"],
                        baselineRecord["NumSamples"]])
    # Iterate over every combination record of the grid.
    for record in combinationRecords:
      # Write the aggregate row of the current combination.
      csvWriter.writerow(
        [record["Perturbation"], record["Severity"], record["MeanDice"], record["MeanIoU"], record["DiceDelta"],
         record["StdDice"], record["NumSamples"]])
  # Report the saved robustness table.
  fprint(f"Robustness results saved to {resultsCsvPath}")
  # Assemble the robustness summary dictionary.
  summary = {
    "ExperimentName"           : seedDir.parent.name,
    "Seed"                     : seedDir.name,
    "Split"                    : splitName,
    "TaskMode"                 : taskMode,
    "ModelName"                : modelName,
    "ImageSize"                : int(imageSize),
    "BatchSize"                : int(batchSize),
    "NumSamples"               : int(sampleCount),
    "SampleCap"                : int(sampleCap),
    "Perturbations"            : list(activePerturbations),
    "SkippedPerturbations"     : list(skippedPerturbations),
    "SeverityLevels"           : [float(v) for v in severityLevels],
    "MaxSeverity"              : float(maxSeverity),
    "SamplingSeed"             : int(samplingSeed),
    "Baseline"                 : baselineRecord,
    "Rows"                     : combinationRecords,
    "FamilyScoresAtMaxSeverity": familyScoresAtMaxSeverity,
    "MostRobustFamily"         : mostRobustFamily,
    "LeastRobustFamily"        : leastRobustFamily,
    "LevelSemantics"           : {
      "gaussian"  : "AddGaussianNoise with sigma=level, the sigma being measured in the zero-to-two-hundred-fifty-five intensity units of the HMB helper.",
      "brightness": "ChangeBrightness with factor=1+level.",
      "jpeg"      : "ApplyJPEGCompression with quality=int(max(1, 95*(1-level))).",
      "speckle"   : "AddSpeckleNoise with var=level.",
      "contrast"  : "ChangeContrast with factor=1+level.",
    },
  }
  # Resolve the robustness summary path.
  summaryJsonPath = outputDir / "RobustnessSummary.json"
  # Save the robustness summary with the numpy-safe encoder.
  with open(summaryJsonPath, "w") as jsonFile:
    # Dump the summary dictionary into the JSON file.
    json.dump(summary, jsonFile, indent=4, cls=NumpyEncoder)
  # Report the saved robustness summary.
  fprint(f"Robustness summary saved to {summaryJsonPath}")
  # Write the plain-text interpretation of the robustness analysis.
  WriteRobustnessInterpretation(outputDir, summary)
  # Shut down the data pipeline workers.
  pipeline.Shutdown()
  # Report the completed seed analysis.
  fprint(f"Robustness analysis of {seedDir.name} complete. Artifacts saved to {outputDir}")


# Execute the robustness analysis from the configuration.
if (__name__ == "__main__"):
  # Apply the publication-quality matplotlib defaults.
  UpdateMatplotlibSettings()

  # Initialize the argument parser for the command-line interface.
  parser = argparse.ArgumentParser(description="Robustness and Perturbation Analysis of the Segmentation Pipeline")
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
  targetSplitName = str(config.get("TargetSplit", "test")).strip().capitalize()
  # Report the selected reference split name.
  fprint(f"Using reference split \"{targetSplitName}\".")
  # Resolve the configured statistic used to rank the experiments.
  statMetricName = str(config.get("StatMetric", "Dice"))
  # Resolve the reference experiment of the analysis.
  experimentName, experimentDir = ResolveReferenceExperiment(baseOutputDir, targetSplitName, statMetricName)
  # Resolve the optional robustness section of the configuration.
  robustnessConfig = config.get("Robustness", {}) or {}
  # Resolve the perturbation families defaulting to the five HMB families.
  perturbations = list(robustnessConfig.get("Perturbations", ["gaussian", "brightness", "jpeg", "speckle", "contrast"]))
  # Resolve the severity levels of the evaluation grid.
  severityLevels = [float(v) for v in robustnessConfig.get("SeverityLevels", [0.1, 0.2, 0.3, 0.4, 0.5])]
  # Resolve the maximum number of evaluated samples per combination.
  maxSamples = robustnessConfig.get("MaxSamples", 100)
  # Resolve the evaluated split defaulting to the target split.
  subsetName = str(robustnessConfig.get("Subset", config.get("TargetSplit", "test")))
  # Resolve the random seed of the perturbation draws.
  samplingSeed = int(robustnessConfig.get("SamplingSeed", 42))
  # Resolve the figure resolution of the robustness figures.
  dpi = int(robustnessConfig.get("Dpi", 720))
  # Resolve the evaluated split name in the capitalized table convention.
  splitName = subsetName.strip().capitalize()
  # Report the evaluated split of the robustness sweep.
  fprint(f"Evaluating the robustness grid on split \"{splitName}\".")
  # Extract the dataset root from the configuration.
  dataDir = config.get("DataDir", "./Data")
  # Extract the batch size of the inference chunks.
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
    fprint(f"Robustness analysis | {experimentName} | {seedDir.name}")
    # Print the closing separator line of the banner.
    fprint(f"{'=' * 60}\n")
    # Wrap the per-seed analysis in the continuation guard.
    try:
      # Run the complete robustness analysis of the current seed folder.
      RunRobustnessAnalysisForSeed(
        seedDir=seedDir,
        config=config,
        splitName=splitName,
        device=device,
        dataDir=dataDir,
        batchSize=batchSize,
        numWorkers=numWorkers,
        splitRatio=splitRatio,
        splitSeed=splitSeed,
        perturbations=perturbations,
        severityLevels=severityLevels,
        maxSamples=maxSamples,
        samplingSeed=samplingSeed,
        dpi=dpi,
      )
    # Catch every exception of the per-seed analysis.
    except Exception as seedError:
      # Report the failed seed analysis.
      fprint(f"ERROR in the robustness analysis of {seedDir.name}: {seedError}")
      # Print the full traceback of the failure.
      traceback.print_exc()
      # Report the continuation to the next seed folder.
      fprint("Continuing to the next seed folder...")
      # Continue to the next seed folder.
      continue
  # Report the completion of every seed analysis.
  fprint("Robustness analysis of every seed folder completed.")

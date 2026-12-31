# ===============================================================================
# PHASE 6 - REPRESENTATION LEARNING EMBEDDINGS OF THE SEGMENTATION ENCODER.
# ===============================================================================
# Latent-space analysis of the trained U-Net family segmentation encoder.
# The phase resolves the reference experiment from the collected RawResults.csv table.
# The reference is the best run by the configured StatMetric on the configured TargetSplit.
# The phase then iterates every Seed-* folder of the reference experiment.
# Each seed model is rebuilt from ConfigUsed.yaml plus BestModelCheckpoint.pth.
# The shared data pipeline streams the target split once per seed.
# A forward hook captures the bottleneck feature map of the encoder.
# The bottleneck is the deepest convolutional output before the decoder.
# It is located by a probe pass that records the spatial size of every module output.
# The captured map is global-average-pooled into one embedding vector per sample.
# Every embedding is paired with the per-sample Dice and the dominant ground-truth class.
# The Dice comes from the Phase1 per-sample metric block against the loader ground truth.
# The embeddings are projected with t-SNE at a fixed perplexity and a fixed random state.
# Two publication figures are rendered: dominant-class colored and Dice colored.
# An optional UMAP panel is attempted behind a guarded optional dependency import.
# The UMAP panel is skipped with one clear console note when the package is missing.
# Cluster quality indices summarize the t-SNE space per dominant class.
# The indices are the silhouette score plus the intra- versus inter-class distance table.
# Every artifact lands inside the seed folder under RepresentationEmbeddings/.
# The artifact list is EmbeddingsTSNE.png plus EmbeddingsTSNEByDice.png.
# The list continues with EmbeddingsUMAP.png, ClusterQuality.csv, and EmbeddingsSamples.csv.
# The list finishes with EmbeddingsSummary.json and Interpretation.txt.

# Import the argparse module for command-line interface.
import argparse  # Command-line interface of the analysis phase.
import csv  # Reading RawResults.csv and writing the cluster quality table.
import json  # Serialization of the embeddings summary.
import numpy as np  # Numerical array operations of the analysis.
import torch  # Tensor computations and forward hooks.
import yaml  # Reading the per-seed ConfigUsed.yaml echoes.
from HMB.Initializations import SeedEverything  # Reproducibility of the analysis.
from HMB.LoggingHelper import fprint  # Console printing helper.
from HMB.PlotsHelper import UpdateMatplotlibSettings  # Publication matplotlib defaults.
from HMB.SerializationHelper import NumpyEncoder, ReadProjectConfig  # Config and JSON helpers.
from HMB.PyTorchHelper import LoadModel  # Checkpoint loader of the HMB package.
from matplotlib import pyplot as plt  # Plotting interface for the figures.
from pathlib import Path  # Cross-platform filesystem paths.
from tqdm import tqdm  # Progress bars of the streaming loops.
from typing import Any, Dict, List, Optional, Tuple  # Typing constructs of the signatures.

# Import the frozen Phase1 engine pieces (zero duplicated training or metric logic).
from Phase1_PyTorchUNetSegmentationPipeline import (
  BuildSegmentationModel,
  ComputePredictionFromLogits,
  ComputeSampleMetrics,
  PyTorchSegmentationDataPipeline,
)

# Attempt to import the scikit-learn manifold and cluster-quality helpers.
try:
  # Import the t-SNE projector of scikit-learn.
  from sklearn.manifold import TSNE
  # Import the silhouette helpers of scikit-learn.
  from sklearn.metrics import silhouette_samples

  # Mark the scikit-learn dependent analyses as available.
  SKLEARN_AVAILABLE = True
except ImportError:
  # Report the missing optional dependency with one clear console note.
  fprint("scikit-learn is not installed; the t-SNE projection and the silhouette indices are skipped.")
  # Disable the scikit-learn dependent analyses.
  SKLEARN_AVAILABLE = False

# Attempt to import the optional UMAP dimensionality-reduction package.
try:
  # Import the UMAP projector package.
  import umap

  # Mark the optional UMAP panel as available.
  UMAP_AVAILABLE = True
except ImportError:
  # Report the missing optional dependency with one clear console note.
  fprint("umap is not installed; the optional UMAP panel is skipped (install umap-learn to enable it).")
  # Disable the optional UMAP panel.
  UMAP_AVAILABLE = False

# Define the maximum number of samples kept for the projection analyses.
MAX_PROJECTION_SAMPLES = 5000


# Map the configured StatMetric name onto the RawResults.csv metric column.
def ResolveStatMetricColumn(statMetric: str) -> str:
  '''
  Resolve the ranking column of RawResults.csv for the configured StatMetric.
  '''

  # Normalize the configured metric name.
  cleanedMetric = str(statMetric).strip()
  # Map every supported metric name onto its raw results column.
  metricMap = {"Dice": "MeanDice", "IoU": "MeanIoU", "F1": "Weighted F1", "PixelAccuracy": "Micro Accuracy"}
  # Return the mapped column or the conventional MeanDice fallback.
  return metricMap.get(cleanedMetric, "MeanDice")


# Resolve the reference experiment of the analysis from the collected results.
def ResolveReferenceExperiment(baseOutputDir: str, targetSplit: str, statMetric: str) -> Dict[str, Any]:
  '''
  Read RawResults.csv and resolve the best experiment on the target split.

  The best record maximizes the StatMetric column among the rows of the
  configured TargetSplit; the first maximal row wins a tie so the resolution
  stays deterministic when several runs share the same score.
  '''

  # Resolve the raw results table path inside the base output directory.
  rawResultsPath = Path(baseOutputDir) / "RawResults.csv"
  # Fail loudly when the collected results table is missing.
  if (not rawResultsPath.exists()):
    # Raise the explicit missing-table error.
    raise FileNotFoundError(
      f"RawResults.csv not found at {rawResultsPath}. Run the Phase1 grid and the Phase2 collectors first.")
  # Resolve the metric column used for the best-run selection.
  metricColumn = ResolveStatMetricColumn(statMetric)
  # Initialize the best record holder.
  bestRecord = None
  # Initialize the best metric value holder.
  bestValue = None
  # Read and scan the raw results table row by row.
  with open(rawResultsPath, "r", newline="") as csvFile:
    # Create the dictionary reader of the results table.
    reader = csv.DictReader(csvFile)
    # Iterate over every collected run row.
    for row in reader:
      # Skip the rows of the other splits.
      if (row.get("SplitName", "") != targetSplit):
        # Continue to the next row.
        continue
      # Parse the metric value of the current row.
      try:
        # Convert the metric cell into a floating-point value.
        value = float(row.get(metricColumn, "nan"))
      except (TypeError, ValueError):
        # Skip the rows whose metric cell is unreadable.
        continue
      # Keep the first row that improves the best value.
      if ((bestValue is None) or (value > bestValue)):
        # Store the current row as the best record.
        bestRecord = dict(row)
        # Store the current value as the best value.
        bestValue = value
  # Fail loudly when no row matched the target split.
  if (bestRecord is None):
    # Raise the explicit empty-split error.
    raise ValueError(f"No rows for split \"{targetSplit}\" found in {rawResultsPath}.")
  # Attach the resolved metric column and value to the returned record.
  bestRecord["MetricColumn"] = metricColumn
  # Attach the resolved metric value to the returned record.
  bestRecord["MetricValue"] = bestValue
  # Return the resolved best record.
  return bestRecord


# Load and normalize the per-seed configuration echo of one seed folder.
def LoadSeedConfig(seedDir: Path) -> Dict[str, Any]:
  '''
  Read ConfigUsed.yaml of one seed run and fill the Phase1 default keys.
  '''

  # Resolve the configuration echo path of the seed folder.
  configPath = seedDir / "ConfigUsed.yaml"
  # Fail loudly when the echo file is missing.
  if (not configPath.exists()):
    # Raise the explicit missing-echo error.
    raise FileNotFoundError(f"ConfigUsed.yaml not found at {configPath}.")
  # Load the configuration echo from the YAML file.
  with open(configPath, "r") as yamlFile:
    # Parse the YAML echo into a dictionary.
    seedConfig = yaml.safe_load(yamlFile) or {}
  # Return the parsed configuration echo.
  return seedConfig


# Locate the bottleneck module of one segmentation model through a probe pass.
def ResolveBottleneckModule(model: torch.nn.Module, inputChannels: int, imageSize: int, device: str) -> Tuple[
  str, torch.nn.Module, Tuple[int, ...]]:
  '''
  Locate the deepest encoder feature module of a U-Net family model.

  The model factory builds plain nn.Module encoders whose bottleneck blocks
  carry architecture-specific names (center, bottleneck, bridge, and similar),
  so the phase never hardcodes a name. Instead a probe pass with one dummy
  input records the output of every named module through temporary forward
  hooks; the bottleneck is resolved as the convolutional feature (a four
  dimensional output) with the smallest spatial resolution, breaking ties by
  the largest channel count, then by the shallowest module depth (the block
  output wins over its internal layers), then by the first registration order.
  The same resolution logic works for every architecture of the zoo because it
  only inspects the observed forward shapes.
  '''

  # Initialize the probe record of every four-dimensional module output.
  probeShapes = {}
  # Initialize the temporary probe hook handles.
  probeHooks = []

  # Define the probe hook factory recording one named module output shape.
  def MakeProbeHook(moduleName: str):
    # Define the hook closure appending the latest four-dimensional output.
    def ProbeHook(module, inputs, output):
      # Record only plain tensor outputs with the convolutional layout.
      if (isinstance(output, torch.Tensor) and (output.dim() == 4)):
        # Store the latest observed output shape of the module.
        probeShapes[moduleName] = tuple(output.shape)

    # Return the probe hook closure.
    return ProbeHook

  # Register one probe hook on every named module of the model.
  for moduleName, module in model.named_modules():
    # Skip the empty root entry of the module tree.
    if (moduleName == ""):
      # Continue to the next named module.
      continue
    # Register the probe hook on the current module.
    probeHooks.append(module.register_forward_hook(MakeProbeHook(moduleName)))
  # Run the probe forward pass with one dummy input on the target device.
  with torch.no_grad():
    # Forward the dummy input through the model in evaluation mode.
    model(torch.zeros(1, inputChannels, imageSize, imageSize, device=device))
  # Remove every temporary probe hook after the probe pass.
  for hookHandle in probeHooks:
    # Remove the current probe hook handle.
    hookHandle.remove()
  # Fail loudly when the probe pass recorded no convolutional output.
  if (len(probeShapes) == 0):
    # Raise the explicit probe failure error.
    raise ValueError(
      "The bottleneck probe recorded no four-dimensional module output; the architecture is not a convolutional encoder.")
  # Resolve the best bottleneck candidate with the documented tie-breaking order.
  bestName = min(
    probeShapes.keys(),
    key=lambda name: (
      probeShapes[name][2] * probeShapes[name][3],
      -probeShapes[name][1],
      name.count("."),
      name,
    ),
  )
  # Resolve the module object of the winning candidate by name.
  bottleneckModule = dict(model.named_modules())[bestName]
  # Report the resolved bottleneck module and its feature shape.
  fprint(f"Resolved bottleneck module \"{bestName}\" with feature shape {probeShapes[bestName]}.")
  # Return the module name, the module object, and the probe feature shape.
  return bestName, bottleneckModule, probeShapes[bestName]


# Stream one split and extract bottleneck embeddings with per-sample metadata.
def ExtractBottleneckEmbeddings(
  model: torch.nn.Module,
  dataLoader: torch.utils.data.DataLoader,
  classLabels: List[int],
  taskMode: str,
  bottleneckModule: torch.nn.Module,
  device: str,
) -> Dict[str, Any]:
  '''
  Extract the global-average-pooled bottleneck embedding of every sample.

  The forward hook captures the bottleneck feature map of each batch, the
  pooled vector is paired with the per-sample Dice (computed through the
  Phase1 per-sample metric block) and the dominant ground-truth class (the
  most frequent foreground label of the mask, falling back to the background
  when the mask carries no foreground pixel).
  '''

  # Initialize the captured bottleneck output holder.
  capturedOutput = {}
  # Initialize the embedding and metadata collectors.
  embeddingList = []
  # Initialize the per-sample Dice collector.
  diceList = []
  # Initialize the dominant class label collector.
  dominantList = []
  # Initialize the sample name collector.
  sampleNameList = []
  # Initialize the running sample index of the split.
  sampleIndex = 0

  # Define the capture hook storing the latest bottleneck output.
  def CaptureHook(module, inputs, output):
    # Store a detached clone so later in-place ops cannot mutate the feature.
    capturedOutput["features"] = output.detach().clone()

  # Register the capture hook on the bottleneck module.
  captureHandle = bottleneckModule.register_forward_hook(CaptureHook)
  # Switch the model to evaluation mode before the streaming pass.
  model.eval()
  # Disable the gradient computation of the extraction pass.
  with torch.no_grad():
    # Stream the split batches with a progress bar.
    for inputs, masks in tqdm(dataLoader, desc="Extracting bottleneck embeddings", leave=False):
      # Move the input batch to the target device.
      inputs = inputs.to(device)
      # Forward the batch through the model so the capture hook fires.
      logits = model(inputs)
      # Convert the logits into probability and label maps through Phase1.
      probabilities, labelMaps = ComputePredictionFromLogits(logits, taskMode)
      # Resolve the captured bottleneck feature map of the batch.
      features = capturedOutput["features"]
      # Fail loudly when the hook produced an unexpected layout.
      if (features.dim() != 4):
        # Raise the explicit layout error.
        raise ValueError(
          f"The bottleneck hook captured a {features.dim()}-dimensional output; expected the (N, C, H, W) layout.")
      # Global-average-pool the feature map over the spatial axes.
      pooledFeatures = features.mean(dim=(2, 3))
      # Move the pooled embeddings to the CPU as a numpy array.
      pooledNumpy = pooledFeatures.float().cpu().numpy()
      # Move the ground-truth masks to the numpy device.
      maskNumpy = masks.numpy()
      # Iterate over every sample of the current batch.
      for batchIdx in range(labelMaps.shape[0]):
        # Resolve the predicted label map of the current sample.
        predMap = labelMaps[batchIdx]
        # Resolve the ground-truth label map of the current sample.
        gtMap = maskNumpy[batchIdx]
        # Compute the per-sample metric block through the Phase1 helper.
        sampleMetrics = ComputeSampleMetrics(predMap, gtMap, classLabels, taskMode)
        # Count the pixels of every foreground class of the mask.
        classCounts = {classIdx: int((gtMap == classIdx).sum()) for classIdx in classLabels}
        # Resolve the dominant foreground label by the largest pixel count.
        dominantLabel = max(classCounts, key=lambda classIdx: classCounts[classIdx]) if (
          max(classCounts.values()) > 0) else 0
        # Resolve the sample file name for the per-sample table.
        sampleName = Path(dataLoader.dataset.imageFiles[sampleIndex]).stem
        # Append the pooled embedding of the current sample.
        embeddingList.append(pooledNumpy[batchIdx])
        # Append the per-sample Dice of the current sample.
        diceList.append(float(sampleMetrics.get("Dice", 0.0)))
        # Append the dominant class label of the current sample.
        dominantList.append(int(dominantLabel))
        # Append the sample name of the current sample.
        sampleNameList.append(sampleName)
        # Advance the running sample index of the split.
        sampleIndex += 1
  # Remove the capture hook after the streaming pass.
  captureHandle.remove()
  # Assemble the extraction payload dictionary.
  payload = {
    "Embeddings"     : np.asarray(embeddingList, dtype=np.float32) if (len(embeddingList) > 0) else np.zeros((0, 0),
                                                                                                             dtype=np.float32),
    "Dice"           : np.asarray(diceList, dtype=np.float32),
    "DominantLabels" : np.asarray(dominantList, dtype=np.int64),
    "SampleNames"    : sampleNameList,
    "FeatureMapShape": tuple(capturedOutput["features"].shape[1:]) if ("features" in capturedOutput) else None,
  }
  # Return the extraction payload dictionary.
  return payload


# Compute the full pairwise euclidean distance matrix of the projection points.
def ComputePairwiseDistanceMatrix(points: np.ndarray) -> np.ndarray:
  '''
  Compute the euclidean distance matrix of one two-dimensional point cloud.
  '''

  # Compute the pairwise difference tensor of the point cloud.
  differences = points[:, np.newaxis, :] - points[np.newaxis, :, :]
  # Return the euclidean distances along the coordinate axis.
  return np.sqrt(np.sum(differences * differences, axis=-1))


# Compute the per-class cluster quality table of the projection space.
def ComputeClusterQualityTable(points: np.ndarray, dominantLabels: np.ndarray, classNames: List[str]) -> Tuple[
  List[Dict[str, Any]], Optional[float]]:
  '''
  Compute the mean intra- and inter-class distances and the silhouette block.

  The intra-class distance of one class averages the distances between the
  projection points of that class; the inter-class distance averages the
  distances from the points of that class to every point of the other classes.
  The silhouette score and the per-class silhouette contributions are computed
  through scikit-learn whenever at least two dominant classes are present and
  scikit-learn is available.
  '''

  # Resolve the sample count of the projection.
  sampleCount = points.shape[0]
  # Compute the pairwise distance matrix of the projection points.
  distanceMatrix = ComputePairwiseDistanceMatrix(points)
  # Collect the ordered unique dominant labels of the projection.
  uniqueLabels = sorted(set(int(v) for v in dominantLabels.tolist()))
  # Compute the per-sample silhouette contributions when they are defined.
  sampleSilhouette = None
  # Attempt the scikit-learn silhouette computation.
  if (SKLEARN_AVAILABLE and (len(uniqueLabels) >= 2) and (len(uniqueLabels) < sampleCount)):
    # Guard the silhouette computation behind a defensive try block.
    try:
      # Compute the per-sample silhouette values of the projection.
      sampleSilhouette = silhouette_samples(points, dominantLabels)
    except Exception as silhouetteError:
      # Report the failed silhouette computation and continue without it.
      fprint(
        f"Silhouette computation failed ({silhouetteError}); the cluster table continues without the silhouette indices.")
  # Initialize the per-class record list.
  records = []
  # Iterate over every present dominant class label.
  for classLabel in uniqueLabels:
    # Resolve the member indices of the current class.
    memberIndices = np.flatnonzero(dominantLabels == classLabel)
    # Resolve the non-member indices of the other classes.
    otherIndices = np.flatnonzero(dominantLabels != classLabel)
    # Compute the mean intra-class distance of the current class.
    if (len(memberIndices) >= 2):
      # Extract the intra-class distance block of the member pairs.
      intraBlock = distanceMatrix[np.ix_(memberIndices, memberIndices)]
      # Average the strictly upper triangle of the intra-class block.
      meanIntra = float(intraBlock[np.triu_indices(len(memberIndices), k=1)].mean())
    else:
      # Report the undefined intra-class distance of a singleton class.
      meanIntra = float("nan")
    # Compute the mean inter-class distance of the current class.
    if (len(otherIndices) > 0):
      # Extract the inter-class distance block of the class pairs.
      interBlock = distanceMatrix[np.ix_(memberIndices, otherIndices)]
      # Average every inter-class pair distance.
      meanInter = float(interBlock.mean())
    else:
      # Report the undefined inter-class distance of a single-class set.
      meanInter = float("nan")
    # Compute the mean silhouette contribution of the current class.
    if (sampleSilhouette is not None):
      # Average the per-sample silhouette values of the class members.
      silhouetteContribution = float(sampleSilhouette[memberIndices].mean())
    else:
      # Report the undefined silhouette contribution.
      silhouetteContribution = float("nan")
    # Append the cluster quality record of the current class.
    records.append({
      "DominantClass"         : classNames[classLabel] if (classLabel < len(classNames)) else f"Class{classLabel}",
      "MeanIntraDistance"     : meanIntra,
      "MeanInterDistance"     : meanInter,
      "SilhouetteContribution": silhouetteContribution,
    })
  # Resolve the global silhouette score of the projection.
  globalSilhouette = None
  # Compute the global silhouette score when the per-sample values exist.
  if (sampleSilhouette is not None):
    # Average the per-sample silhouette values into the global score.
    globalSilhouette = float(np.mean(sampleSilhouette))
  # Return the per-class records and the global silhouette score.
  return records, globalSilhouette


# Plot the t-SNE projection colored by the dominant ground-truth class.
def PlotEmbeddingsTSNE(points: np.ndarray, dominantLabels: np.ndarray, classNames: List[str], outputDir: Path, dpi: int,
                       perplexity: float) -> str:
  '''
  Render and save the dominant-class colored t-SNE scatter figure.
  '''

  # Define the fixed color palette of the dominant classes.
  palette = [(230, 57, 70), (29, 53, 87), (42, 157, 143), (231, 111, 81), (137, 207, 240), (155, 93, 229), (61, 84, 63),
             (244, 208, 63), (119, 119, 119)]
  # Create the scatter figure.
  plt.figure(figsize=(7.5, 6.5))
  # Collect the ordered unique dominant labels for the legend.
  uniqueLabels = sorted(set(int(v) for v in dominantLabels.tolist()))
  # Iterate over every present dominant class label.
  for paletteIdx, classLabel in enumerate(uniqueLabels):
    # Resolve the member indices of the current class.
    memberIndices = np.flatnonzero(dominantLabels == classLabel)
    # Resolve the display name of the current class.
    className = classNames[classLabel] if (classLabel < len(classNames)) else f"Class{classLabel}"
    # Resolve the normalized color of the current class.
    color = np.array(palette[paletteIdx % len(palette)], dtype=np.float32) / 255.0
    # Scatter the projection points of the current class.
    plt.scatter(points[memberIndices, 0], points[memberIndices, 1], s=42, c=[color], edgecolors="white", linewidths=0.6,
                label=f"{className} (n={len(memberIndices)})")
  # Set the x-axis label of the projection.
  plt.xlabel("t-SNE Component 1", fontsize=12, fontweight="bold")
  # Set the y-axis label of the projection.
  plt.ylabel("t-SNE Component 2", fontsize=12, fontweight="bold")
  # Set the figure title with the resolved perplexity.
  plt.title(f"Bottleneck Embeddings t-SNE (perplexity={perplexity:g})", fontsize=13, fontweight="bold")
  # Add the dominant-class legend to the figure.
  plt.legend(title="Dominant Class", fontsize=9)
  # Add a light grid for readability.
  plt.grid(True, alpha=0.3)
  # Adjust the figure layout.
  plt.tight_layout()
  # Resolve the output file path of the figure.
  figurePath = str(outputDir / "EmbeddingsTSNE.png")
  # Save the scatter figure.
  plt.savefig(figurePath, dpi=dpi, bbox_inches="tight")
  # Close the scatter figure.
  plt.close()
  # Return the saved figure path.
  return figurePath


# Plot the t-SNE projection colored by the per-sample Dice score.
def PlotEmbeddingsTSNEByDice(points: np.ndarray, diceValues: np.ndarray, outputDir: Path, dpi: int) -> str:
  '''
  Render and save the Dice colored t-SNE scatter figure.
  '''

  # Create the scatter figure.
  plt.figure(figsize=(7.5, 6.5))
  # Scatter the projection points colored by the per-sample Dice.
  scatterHandle = plt.scatter(points[:, 0], points[:, 1], s=46, c=diceValues, cmap="viridis", vmin=0.0, vmax=1.0,
                              edgecolors="white", linewidths=0.6)
  # Attach the Dice colorbar to the figure.
  colorBar = plt.colorbar(scatterHandle)
  # Label the colorbar with the metric name.
  colorBar.set_label("Per-Sample Dice", fontsize=11, fontweight="bold")
  # Set the x-axis label of the projection.
  plt.xlabel("t-SNE Component 1", fontsize=12, fontweight="bold")
  # Set the y-axis label of the projection.
  plt.ylabel("t-SNE Component 2", fontsize=12, fontweight="bold")
  # Set the figure title.
  plt.title("Bottleneck Embeddings t-SNE Colored by Dice", fontsize=13, fontweight="bold")
  # Add a light grid for readability.
  plt.grid(True, alpha=0.3)
  # Adjust the figure layout.
  plt.tight_layout()
  # Resolve the output file path of the figure.
  figurePath = str(outputDir / "EmbeddingsTSNEByDice.png")
  # Save the scatter figure.
  plt.savefig(figurePath, dpi=dpi, bbox_inches="tight")
  # Close the scatter figure.
  plt.close()
  # Return the saved figure path.
  return figurePath


# Plot the optional UMAP projection colored by the dominant class.
def PlotEmbeddingsUMAP(embeddings: np.ndarray, dominantLabels: np.ndarray, classNames: List[str], outputDir: Path,
                       dpi: int, randomState: int) -> Optional[str]:
  '''
  Render and save the optional UMAP panel when the package is available.
  '''

  # Return without a figure when the optional package is unavailable.
  if (not UMAP_AVAILABLE):
    # Report the skip with one clear console note.
    fprint("Skipping the optional UMAP panel: the umap package is not installed in this environment.")
    # Signal that no UMAP figure was produced.
    return None
  # Guard the whole optional panel behind a defensive try block.
  try:
    # Build the UMAP projector with the fixed random state.
    projector = umap.UMAP(n_components=2, random_state=randomState)
    # Project the pooled embeddings into two dimensions.
    projectedPoints = projector.fit_transform(embeddings)
    # Define the fixed color palette of the dominant classes.
    palette = [(230, 57, 70), (29, 53, 87), (42, 157, 143), (231, 111, 81), (137, 207, 240), (155, 93, 229),
               (61, 84, 63), (244, 208, 63), (119, 119, 119)]
    # Create the scatter figure.
    plt.figure(figsize=(7.5, 6.5))
    # Collect the ordered unique dominant labels for the legend.
    uniqueLabels = sorted(set(int(v) for v in dominantLabels.tolist()))
    # Iterate over every present dominant class label.
    for paletteIdx, classLabel in enumerate(uniqueLabels):
      # Resolve the member indices of the current class.
      memberIndices = np.flatnonzero(dominantLabels == classLabel)
      # Resolve the display name of the current class.
      className = classNames[classLabel] if (classLabel < len(classNames)) else f"Class{classLabel}"
      # Resolve the normalized color of the current class.
      color = np.array(palette[paletteIdx % len(palette)], dtype=np.float32) / 255.0
      # Scatter the projection points of the current class.
      plt.scatter(projectedPoints[memberIndices, 0], projectedPoints[memberIndices, 1], s=42, c=[color],
                  edgecolors="white", linewidths=0.6, label=f"{className} (n={len(memberIndices)})")
    # Set the x-axis label of the projection.
    plt.xlabel("UMAP Component 1", fontsize=12, fontweight="bold")
    # Set the y-axis label of the projection.
    plt.ylabel("UMAP Component 2", fontsize=12, fontweight="bold")
    # Set the figure title.
    plt.title("Bottleneck Embeddings UMAP", fontsize=13, fontweight="bold")
    # Add the dominant-class legend to the figure.
    plt.legend(title="Dominant Class", fontsize=9)
    # Add a light grid for readability.
    plt.grid(True, alpha=0.3)
    # Adjust the figure layout.
    plt.tight_layout()
    # Resolve the output file path of the figure.
    figurePath = str(outputDir / "EmbeddingsUMAP.png")
    # Save the scatter figure.
    plt.savefig(figurePath, dpi=dpi, bbox_inches="tight")
    # Close the scatter figure.
    plt.close()
    # Return the saved figure path.
    return figurePath
  except Exception as umapError:
    # Report the failed optional panel and continue without it.
    fprint(f"The optional UMAP panel failed ({umapError}); the phase continues without it.")
    # Close any partially created figure.
    plt.close()
    # Signal that no UMAP figure was produced.
    return None


# Write the plain-text interpretation of one seed embedding analysis.
def WriteInterpretationText(outputDir: Path, summary: Dict[str, Any], clusterRecords: List[Dict[str, Any]]) -> str:
  '''
  Write the human-readable Interpretation.txt of one seed analysis.
  '''

  # Resolve the interpretation file path.
  interpretationPath = outputDir / "Interpretation.txt"
  # Open the interpretation file for writing.
  with open(interpretationPath, "w") as textFile:
    # Write the phase header paragraph.
    textFile.write("Phase 6 - Representation Learning Embeddings of the Segmentation Encoder\n")
    # Write the separator line of the header.
    textFile.write("=" * 78 + "\n\n")
    # Write the provenance paragraph.
    textFile.write(
      f"The analysis rebuilt the {summary['ModelName']} encoder of seed folder {summary['SeedFolder']} from its\n")
    textFile.write("ConfigUsed.yaml and BestModelCheckpoint.pth, registered a forward hook on the bottleneck module\n")
    textFile.write(
      f"\"{summary['BottleneckModule']}\" (feature layout {summary['FeatureMapShape']}), and streamed the\n")
    textFile.write(
      f"{summary['TargetSplit']} split once. Every sample contributes one global-average-pooled embedding of\n")
    textFile.write(
      f"dimension {summary['EmbeddingDim']} paired with its per-sample Dice and its dominant ground-truth class.\n\n")
    # Write the projection paragraph.
    textFile.write(f"The t-SNE projection used perplexity {summary['Perplexity']:g} with the fixed random state\n")
    textFile.write(
      f"{summary['TSNERandomState']} so the figure is reproducible. The projection contains {summary['SampleCount']}\n")
    textFile.write(f"samples; the mean per-sample Dice of the analyzed set is {summary['MeanDice']:.4f}.\n\n")
    # Write the cluster quality paragraph.
    if (summary["SilhouetteScore"] is not None):
      # Report the resolved silhouette score.
      textFile.write(
        f"The silhouette score of the dominant-class coloring in the t-SNE space is {summary['SilhouetteScore']:.4f};\n")
      # Explain the score interpretation.
      textFile.write("values near one indicate separated class clusters while values near or below zero indicate\n")
      # Complete the interpretation sentence.
      textFile.write("overlapping latent regions between the dominant classes.\n")
    else:
      # Report the absent silhouette score with the reason.
      textFile.write("The silhouette score is undefined for this set (fewer than two dominant classes or an\n")
      # Complete the absence sentence.
      textFile.write("insufficient sample count), so only the distance table is reported.\n")
    # Write the per-class distance table header.
    textFile.write("\nMean intra- versus inter-class distances in the t-SNE space per dominant class:\n\n")
    # Iterate over every cluster quality record.
    for record in clusterRecords:
      # Format the intra-class distance of the current class.
      intraText = f"{record['MeanIntraDistance']:.4f}" if (np.isfinite(record["MeanIntraDistance"])) else "undefined"
      # Format the inter-class distance of the current class.
      interText = f"{record['MeanInterDistance']:.4f}" if (np.isfinite(record["MeanInterDistance"])) else "undefined"
      # Format the silhouette contribution of the current class.
      silhouetteText = f"{record['SilhouetteContribution']:.4f}" if (
        np.isfinite(record["SilhouetteContribution"])) else "undefined"
      # Write the table row of the current class.
      textFile.write(
        f"  - {record['DominantClass']}: intra={intraText}, inter={interText}, silhouette contribution={silhouetteText}\n")
    # Write the closing paragraph about the UMAP panel.
    textFile.write("\nThe optional UMAP panel requires the umap package; it was " + (
      "produced as EmbeddingsUMAP.png.\n" if (
        summary["UmapAvailable"]) else "skipped because the package is not installed.\n"))
    # Write the reading hint paragraph.
    textFile.write("\nRead EmbeddingsTSNE.png for the class structure of the latent space and\n")
    # Complete the reading hint paragraph.
    textFile.write("EmbeddingsTSNEByDice.png for the alignment between the latent geometry and the\n")
    # Finish the reading hint paragraph.
    textFile.write("per-sample segmentation quality: samples that cluster tightly usually share their\n")
    # Finish the final sentence.
    textFile.write("dominant anatomy while Dice-colored outliers mark the latent positions of failures.\n")
  # Return the written interpretation path.
  return str(interpretationPath)


# Run the complete embedding analysis of one seed folder of the reference experiment.
def RunSeedEmbeddingAnalysis(
  seedDir: Path,
  outputDir: Path,
  dataLoader: torch.utils.data.DataLoader,
  classNames: List[str],
  classLabels: List[int],
  taskMode: str,
  numClasses: int,
  device: str,
  imageSize: int,
  inputChannels: int,
  targetSplit: str,
  specificCheckpointPath: Optional[str],
  dpi: int,
  randomState: int,
) -> Dict[str, Any]:
  '''
  Rebuild one seed model and produce its complete RepresentationEmbeddings bundle.
  '''

  # Report the starting seed analysis.
  fprint(f"Analyzing seed folder: {seedDir}")
  # Load the per-seed configuration echo.
  seedConfig = LoadSeedConfig(seedDir)
  # Resolve the architecture name of the seed run.
  modelName = str(seedConfig.get("ModelName", "UNet"))
  # Resolve the architecture hyperparameters with the Phase1 defaults.
  baseChannels = int(seedConfig.get("BaseChannels", 64))
  # Resolve the encoder depth of the seed run.
  depth = int(seedConfig.get("Depth", 4))
  # Resolve the upsampling mode of the seed run.
  upMode = str(seedConfig.get("UpMode", "transpose"))
  # Resolve the normalization mode of the seed run.
  norm = str(seedConfig.get("Norm", "batch"))
  # Resolve the dropout rate of the seed run.
  dropout = float(seedConfig.get("Dropout", 0.0))
  # Resolve the checkpoint path of the seed run.
  checkpointPath = str(specificCheckpointPath) if (specificCheckpointPath) else str(seedDir / "BestModelCheckpoint.pth")
  # Fail loudly when the checkpoint file is missing.
  if (not Path(checkpointPath).exists()):
    # Raise the explicit missing-checkpoint error.
    raise FileNotFoundError(f"BestModelCheckpoint.pth not found at {checkpointPath}.")
  # Rebuild the segmentation architecture from the recorded configuration.
  model = BuildSegmentationModel(modelName, inputChannels, numClasses, baseChannels, depth, upMode, norm, dropout)
  # Load the trained checkpoint weights into the rebuilt architecture.
  model = LoadModel(model, filename=checkpointPath, device=device)
  # Fail loudly when the HMB loader could not restore the weights.
  if (model is None):
    # Raise the explicit load failure error.
    raise RuntimeError(f"Loading the checkpoint failed for {checkpointPath}.")
  # Move the rebuilt model to the target device.
  model = model.to(device)
  # Switch the model to evaluation mode.
  model.eval()
  # Locate the bottleneck module through the probe pass.
  bottleneckName, bottleneckModule, featureShape = ResolveBottleneckModule(model, inputChannels, imageSize, device)
  # Extract the pooled bottleneck embeddings and the per-sample metadata.
  payload = ExtractBottleneckEmbeddings(model, dataLoader, classLabels, taskMode, bottleneckModule, device)
  # Resolve the raw embeddings matrix of the split.
  embeddings = payload["Embeddings"]
  # Fail loudly when the split carried no sample.
  if (embeddings.shape[0] == 0):
    # Raise the explicit empty-split error.
    raise ValueError(f"The {targetSplit} loader carries no sample; the embedding analysis needs at least one sample.")
  # Subsample the analyzed set when it exceeds the projection cap.
  if (embeddings.shape[0] > MAX_PROJECTION_SAMPLES):
    # Report the seeded subsampling step.
    fprint(
      f"The split carries {embeddings.shape[0]} samples; subsampling {MAX_PROJECTION_SAMPLES} of them for the projection analyses.")
    # Create the seeded subsampling generator.
    subsampleGenerator = np.random.RandomState(randomState)
    # Draw the subsample indices without replacement.
    keepIndices = np.sort(subsampleGenerator.choice(embeddings.shape[0], MAX_PROJECTION_SAMPLES, replace=False))
    # Slice the embeddings to the subsample.
    embeddings = embeddings[keepIndices]
    # Slice the Dice values to the subsample.
    payload["Dice"] = payload["Dice"][keepIndices]
    # Slice the dominant labels to the subsample.
    payload["DominantLabels"] = payload["DominantLabels"][keepIndices]
  # Resolve the sample count of the analyzed set.
  sampleCount = int(embeddings.shape[0])
  # Resolve the embedding dimension of the analyzed set.
  embeddingDim = int(embeddings.shape[1])
  # Compute the t-SNE perplexity bounded by the sample count.
  perplexity = float(min(30, max(1, sampleCount - 1)))
  # Initialize the projection points holder.
  projectionPoints = None
  # Run the t-SNE projection when scikit-learn is available and the set is large enough.
  if (SKLEARN_AVAILABLE and (sampleCount >= 3)):
    # Guard the t-SNE projection behind a defensive try block.
    try:
      # Create the t-SNE projector with the fixed random state and perplexity.
      projector = TSNE(n_components=2, perplexity=perplexity, random_state=randomState, init="pca",
                       learning_rate="auto")
      # Project the pooled embeddings into two dimensions.
      projectionPoints = projector.fit_transform(embeddings)
    except Exception as tsneError:
      # Report the failed projection and continue with the raw embeddings.
      fprint(f"The t-SNE projection failed ({tsneError}); the cluster table falls back to the raw pooled embeddings.")
  else:
    # Report the skipped projection with the reason.
    fprint(
      "The t-SNE projection is skipped (scikit-learn missing or fewer than three samples); the cluster table falls back to the raw pooled embeddings.")
  # Fall back to the raw pooled embeddings when the projection is unavailable.
  analysisPoints = projectionPoints if (projectionPoints is not None) else embeddings
  # Render the dominant-class colored t-SNE figure.
  PlotEmbeddingsTSNE(analysisPoints, payload["DominantLabels"], classNames, outputDir, dpi, perplexity)
  # Render the Dice colored t-SNE figure.
  PlotEmbeddingsTSNEByDice(analysisPoints, payload["Dice"], outputDir, dpi)
  # Render the optional UMAP panel.
  umapFigurePath = PlotEmbeddingsUMAP(embeddings, payload["DominantLabels"], classNames, outputDir, dpi, randomState)
  # Compute the cluster quality table of the analysis space.
  clusterRecords, globalSilhouette = ComputeClusterQualityTable(analysisPoints, payload["DominantLabels"], classNames)
  # Resolve the cluster quality table path.
  clusterQualityPath = outputDir / "ClusterQuality.csv"
  # Write the cluster quality table with a header row.
  with open(clusterQualityPath, "w", newline="") as csvFile:
    # Create the CSV writer of the cluster table.
    csvWriter = csv.writer(csvFile)
    # Write the header row of the cluster table.
    csvWriter.writerow(["DominantClass", "MeanIntraDistance", "MeanInterDistance", "SilhouetteContribution"])
    # Iterate over every cluster quality record.
    for record in clusterRecords:
      # Write the metric row of the current class.
      csvWriter.writerow([record["DominantClass"], record["MeanIntraDistance"], record["MeanInterDistance"],
                          record["SilhouetteContribution"]])
  # Write the per-sample table of the analysis.
  samplesCsvPath = outputDir / "EmbeddingsSamples.csv"
  # Write the per-sample embedding table with a header row.
  with open(samplesCsvPath, "w", newline="") as csvFile:
    # Create the CSV writer of the per-sample table.
    csvWriter = csv.writer(csvFile)
    # Write the header row of the per-sample table.
    csvWriter.writerow(
      ["SampleName", "DominantClass", "DominantClassLabel", "Dice", "TSNEComponent1", "TSNEComponent2"])
    # Iterate over every analyzed sample.
    for sampleIdx in range(sampleCount):
      # Resolve the dominant class label of the current sample.
      classLabel = int(payload["DominantLabels"][sampleIdx])
      # Resolve the dominant class name of the current sample.
      className = classNames[classLabel] if (classLabel < len(classNames)) else f"Class{classLabel}"
      # Resolve the projection coordinates of the current sample.
      pointX = float(analysisPoints[sampleIdx, 0]) if (analysisPoints.ndim == 2) else ""
      # Resolve the second projection coordinate of the current sample.
      pointY = float(analysisPoints[sampleIdx, 1]) if (analysisPoints.ndim == 2) else ""
      # Write the per-sample row of the table.
      csvWriter.writerow(
        [payload["SampleNames"][sampleIdx], className, classLabel, float(payload["Dice"][sampleIdx]), pointX, pointY])
  # Compute the per-class sample counts of the dominant coloring.
  classCounts = {}
  # Iterate over every present dominant class label.
  for classLabel in sorted(set(int(v) for v in payload["DominantLabels"].tolist())):
    # Resolve the display name of the current class.
    className = classNames[classLabel] if (classLabel < len(classNames)) else f"Class{classLabel}"
    # Count the samples of the current dominant class.
    classCounts[className] = int((payload["DominantLabels"] == classLabel).sum())
  # Assemble the embeddings summary dictionary.
  summary = {
    "SeedFolder"              : str(seedDir),
    "ModelName"               : modelName,
    "TargetSplit"             : targetSplit,
    "BottleneckModule"        : bottleneckName,
    "FeatureMapShape"         : [int(v) for v in featureShape],
    "EmbeddingDim"            : embeddingDim,
    "SampleCount"             : sampleCount,
    "Perplexity"              : perplexity,
    "TSNERandomState"         : int(randomState),
    "SilhouetteScore"         : globalSilhouette,
    "MeanDice"                : float(np.mean(payload["Dice"])),
    "StdDice"                 : float(np.std(payload["Dice"])),
    "DominantClassCounts"     : classCounts,
    "CheckpointPath"          : checkpointPath,
    "UmapAvailable"           : bool(UMAP_AVAILABLE),
    "UmapFigurePath"          : umapFigurePath,
    "UsedRawEmbeddingFallback": bool(projectionPoints is None),
    "ClusterQualityCsv"       : str(clusterQualityPath),
    "EmbeddingsSamplesCsv"    : str(samplesCsvPath),
  }
  # Persist the embeddings summary JSON.
  with open(outputDir / "EmbeddingsSummary.json", "w") as jsonFile:
    # Dump the summary dictionary with the numpy-safe encoder.
    json.dump(summary, jsonFile, indent=4, cls=NumpyEncoder)
  # Write the interpretation text of the seed analysis.
  WriteInterpretationText(outputDir, summary, clusterRecords)
  # Report the completed seed analysis.
  fprint(
    f"Seed analysis complete: {outputDir} (samples={sampleCount}, embedding dim={embeddingDim}, silhouette={globalSilhouette}).")
  # Return the summary dictionary of the seed analysis.
  return summary


# Execute the representation embedding analysis from the configuration.
if (__name__ == "__main__"):
  # Apply the publication-quality matplotlib defaults.
  UpdateMatplotlibSettings()
  # Initialize the argument parser for the command-line interface.
  parser = argparse.ArgumentParser(
    description="Phase 6 - Representation Learning Embeddings of the Segmentation Encoder")
  # Add the configuration file argument of the analysis.
  parser.add_argument("--config", type=str, default="config.pytorch.yaml",
                      help="Path to the YAML or JSON configuration file")
  # Parse the command-line arguments into the namespace object.
  args = parser.parse_args()
  # Load the configuration from the requested file.
  config = ReadProjectConfig(args.config)
  # Seed every random generator for the reproducibility of the analysis.
  SeedEverything(int(config.get("CrossStatBootstrapSeed", 42)))
  # Resolve the experiments base directory from the configured output directory.
  baseOutputDir = str(Path(config.get("OutputDir", "Results")).parent)
  # Report the resolved results root.
  fprint(f"Reading the collected experiment results from: {baseOutputDir}")
  # Resolve the capitalized target split name of the analysis.
  targetSplit = str(config.get("TargetSplit", "test")).strip().lower().capitalize()
  # Resolve the selection metric of the reference experiment.
  statMetric = str(config.get("StatMetric", "Dice"))
  # Resolve the reference experiment record from the collected table.
  bestRecord = ResolveReferenceExperiment(baseOutputDir, targetSplit, statMetric)
  # Resolve the reference experiment directory.
  experimentDir = Path(baseOutputDir) / bestRecord["ExperimentName"]
  # Report the resolved reference experiment.
  fprint(
    f"Reference experiment: {bestRecord['ExperimentName']} | Run: {bestRecord['RunName']} | {bestRecord['MetricColumn']}={bestRecord['MetricValue']:.6f} on {targetSplit}")
  # Collect the seed run folders of the reference experiment.
  seedDirs = sorted([d for d in experimentDir.iterdir() if (d.is_dir() and d.name.startswith("Seed-"))])
  # Fail loudly when the reference experiment carries no seed folder.
  if (len(seedDirs) == 0):
    # Raise the explicit missing-seeds error listing the experiment folder.
    raise FileNotFoundError(f"No Seed-* folders found under {experimentDir}.")
  # Report the resolved seed folders of the analysis.
  fprint(f"Found {len(seedDirs)} seed folder(s): {[d.name for d in seedDirs]}")
  # Resolve the computation device from the preference.
  devicePref = str(config.get("Device", "auto"))
  # Resolve the effective computation device.
  device = ("cuda" if (torch.cuda.is_available()) else "cpu") if (devicePref == "auto") else devicePref
  # Report the resolved computation device.
  fprint(f"Using device: {device}")
  # Resolve the dataset split settings of the optional section.
  dataSplitConfig = config.get("DataSplit", {}) or {}
  # Resolve the split ratio tuple from the split section.
  splitRatio = tuple(dataSplitConfig.get("Ratio", [0.8, 0.1, 0.1]))
  # Resolve the split seed from the split section.
  splitSeed = int(dataSplitConfig.get("Seed", 1337))
  # Resolve the target image size of the loaders.
  imageSize = int(config.get("ImageSize", 256))
  # Build the shared data pipeline once with the augmentation disabled for the analysis.
  pipeline = PyTorchSegmentationDataPipeline(
    dataDir=str(config.get("DataDir", "./Data")),
    batchSize=int(config.get("BatchSize", 16)),
    imageSize=imageSize,
    inputChannels=int(config.get("InputChannels", 3)),
    numClasses=config.get("NumClasses", None),
    useAugmentation=False,
    numWorkers=int(config.get("NumWorkers", 2)),
    splitRatio=splitRatio,
    splitSeed=splitSeed,
  )
  # Mirror the loader fallbacks of the main pipeline so the analysis always has a loader.
  if (pipeline.val is None):
    # Alias the testing loader as the validation loader.
    pipeline.val = pipeline.test
  # Alias the validation loader when the testing loader is missing.
  if (pipeline.test is None):
    # Alias the validation loader as the testing loader.
    pipeline.test = pipeline.val
  # Resolve the requested loader of the target split with the fallback chain.
  loaderMap = {"Test": pipeline.test, "Val": pipeline.val, "Train": pipeline.train}
  # Resolve the effective loader of the analysis.
  analysisLoader = loaderMap.get(targetSplit, None)
  # Fall back to the testing, then the validation, then the training loader.
  if (analysisLoader is None):
    # Resolve the first available loader of the fallback chain.
    analysisLoader = next((loader for loader in [pipeline.test, pipeline.val, pipeline.train] if (loader is not None)),
                          None)
  # Fail loudly when no loader resolved at all.
  if (analysisLoader is None):
    # Raise the explicit missing-loader error.
    raise FileNotFoundError("No split loader resolved from the data pipeline; the analysis needs at least one split.")
  # Report the resolved analysis split.
  fprint(f"Streaming the {targetSplit} split ({len(analysisLoader.dataset)} samples) for the embedding extraction.")
  # Resolve the visualization dpi of the figures.
  visualizationConfig = config.get("Visualization", {}) if (isinstance(config.get("Visualization", {}), dict)) else {}
  # Resolve the figure resolution of the phase.
  figureDpi = int(visualizationConfig.get("Dpi", 720))
  # Resolve the fixed random state of the projections.
  randomState = int(config.get("CrossStatBootstrapSeed", 42))
  # Initialize the per-seed summary collector.
  seedSummaries = []
  # Iterate over every seed folder of the reference experiment.
  for seedDir in tqdm(seedDirs, desc="Seed embedding analyses"):
    # Resolve the output folder of the current seed analysis.
    seedOutputDir = seedDir / "RepresentationEmbeddings"
    # Create the output folder of the current seed analysis.
    seedOutputDir.mkdir(parents=True, exist_ok=True)
    # Wrap the seed analysis in the continuation guard.
    try:
      # Run the complete embedding analysis of the current seed.
      seedSummary = RunSeedEmbeddingAnalysis(
        seedDir=seedDir,
        outputDir=seedOutputDir,
        dataLoader=analysisLoader,
        classNames=list(pipeline.classNames),
        classLabels=list(pipeline.classLabels),
        taskMode=str(pipeline.taskMode),
        numClasses=int(pipeline.numClasses),
        device=device,
        imageSize=imageSize,
        inputChannels=int(config.get("InputChannels", 3)),
        targetSplit=targetSplit,
        specificCheckpointPath=config.get("SpecificCheckpointPath", None),
        dpi=figureDpi,
        randomState=randomState,
      )
      # Collect the summary of the finished seed analysis.
      seedSummaries.append(seedSummary)
    # Catch every exception of the seed analysis.
    except Exception as seedError:
      # Report the failed seed analysis.
      fprint(f"ERROR in the embedding analysis of {seedDir}: {seedError}")
      # Import the traceback module for the detailed error report.
      import traceback

      # Print the full traceback of the failure.
      traceback.print_exc()
      # Continue to the next seed folder.
      continue
  # Shut down the shared data pipeline workers.
  pipeline.Shutdown()
  # Fail loudly when no seed analysis finished.
  if (len(seedSummaries) == 0):
    # Raise the explicit empty-analysis error.
    raise RuntimeError("No seed embedding analysis finished; inspect the errors above.")
  # Report the completion banner of the phase.
  fprint("=" * 60)
  # Report the number of finished seed analyses.
  fprint(f"Phase 6 complete: {len(seedSummaries)} seed embedding bundle(s) produced.")
  # Report the output locations of the phase.
  fprint(f"Artifacts written next to each seed under: {experimentDir}/Seed-*/RepresentationEmbeddings/")

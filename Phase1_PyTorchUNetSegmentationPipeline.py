import argparse  # Import the argparse module for command-line interface.
import csv  # Import the csv module for writing CSV files.
import gc  # Import the gc module for garbage collection.
import json  # Import the json module for data serialization.
import numpy as np  # Import the numpy module under the alias used by the HMB helpers.
import random  # Import the random module for paired augmentation draws.
import shutil  # Import the shutil module for the automatic dataset split.
import torch  # Import the torch module for tensor computations.
import torch.nn  # Import the neural network module from torch.
import torch.optim  # Import the optim module from torch.
import yaml  # Import the yaml module for configuration parsing.
from HMB.ImageSegmentationMetrics import (  # Import the segmentation metric helpers of the HMB package.
  BoundaryMetrics,
  ComputeBoundaryF1Score,
  ComputeSegmentationMetricsTable,
  ComputeSurfaceDice,
)
from HMB.Initializations import SeedEverything  # Import the reproducibility helper.
from HMB.LoggingHelper import fprint  # Import the console printing helper.
from HMB.PerformanceMetrics import (  # Import the performance metric helpers of the HMB package.
  CalculatePerformanceMetrics,
  HistoryPlotter,
  PlotConfusionMatrix,
)
from HMB.PlotsHelper import UpdateMatplotlibSettings  # Import the matplotlib publication style helper.
from HMB.PyTorchHelper import (  # Import the PyTorch training utilities of the HMB package.
  EarlyStopping,
  ExponentialMovingAverage,
  GetOptimizer,
  GetScheduler,
  LoadModel,
  SaveModel,
)
from HMB.PyTorchSegmentationLosses import (  # Import the segmentation losses of the HMB package.
  DiceBCELoss,
  DiceLoss,
  FocalLoss,
  GeneralizedDiceLoss,
  JaccardLoss,
  TverskyLoss,
)
from HMB.PyTorchUNetModelsZoo import CreateUNet  # Import the U-Net family factory of the HMB package.
from HMB.SerializationHelper import NumpyEncoder, ReadProjectConfig  # Import the serialization helpers.
from PIL import Image  # Import the Image module from PIL.
from matplotlib import pyplot as plt  # Import the pyplot module from matplotlib.
from pathlib import Path  # Import the Path module for filesystem paths.
from tqdm import tqdm  # Import the tqdm module for progress bars.
from typing import Any, Dict, List, Optional, Tuple  # Import the typing constructs used in signatures.

# Define the accepted image suffixes of the dataset discovery.
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")

# Define the registry mapping the configuration model names to the HMB factory model types.
MODEL_REGISTRY = {
  "UNet"                 : "original",
  "DynamicUNet"          : "dynamic",
  "ResidualUNet"         : "residual",
  "AttentionUNet"        : "attention",
  "MobileUNet"           : "mobile",
  "SEUNet"               : "se",
  "ResidualAttentionUNet": "residualattention",
  "MultiResUNet"         : "multiresunet",
  "DenseUNet"            : "denseunet",
  "R2UNet"               : "r2unet",
  "ASPPUNet"             : "asppunet",
  "TransUNet"            : "transunet",
  "CBAMUNet"             : "cbamunet",
  "EfficientUNet"        : "efficientunet",
  "BoundaryAwareUNet"    : "boundaryaware",
  "VNet"                 : "vnet",
}

# Define the maximum downsampling factor the input size must be divisible by.
MODEL_DIVISIBILITY = 16

# Enable the CuDNN benchmark for optimized convolution algorithms when a GPU is present.
torch.backends.cudnn.benchmark = True


# Resolve and validate a model name against the supported architecture registry.
def ResolveModelName(modelName: str) -> str:
  # Normalize the incoming model name by stripping the surrounding whitespace.
  cleanedName = str(modelName).strip()
  # Check the registry for the exact architecture name.
  if (cleanedName not in MODEL_REGISTRY):
    # Raise an explicit error listing every supported architecture.
    raise ValueError(f"Unsupported model name \"{cleanedName}\". Available: {sorted(MODEL_REGISTRY.keys())}")
  # Return the validated architecture name.
  return cleanedName


# List every supported architecture name of the pipeline.
def ListAvailableModels() -> List[str]:
  # Return the sorted registry keys so help texts and validators share one source of truth.
  return sorted(MODEL_REGISTRY.keys())


# Build a U-Net family segmentation model through the HMB factory.
def BuildSegmentationModel(
  modelName: str,
  inputChannels: int = 3,
  numClasses: int = 2,
  baseChannels: int = 64,
  depth: int = 4,
  upMode: str = "transpose",
  norm: str = "batch",
  dropout: float = 0.0,
) -> torch.nn.Module:
  '''
  Instantiate one architecture of the U-Net family with a segmentation head.

  The factory wraps the HMB Helpers PyTorchUNetModelsZoo builder and normalizes
  the head contract: every model returns the raw segmentation logits of shape
  (N, C, H, W) - the boundary-aware variant returns a (logits, boundary) tuple
  from its native forward pass, so it is wrapped to keep only the segmentation
  head output while the boundary branch stays available to its own loss.
  '''

  # Validate the architecture name against the registry.
  resolvedName = ResolveModelName(modelName)
  # Resolve the HMB factory model type from the registry.
  modelType = MODEL_REGISTRY[resolvedName]
  # Instantiate the requested architecture through the HMB factory.
  model = CreateUNet(
    inputChannels=inputChannels,
    numClasses=numClasses,
    baseChannels=baseChannels,
    depth=depth,
    upMode=upMode,
    norm=norm,
    dropout=dropout,
    modelType=modelType,
  )
  # Wrap the boundary-aware variant so every model shares the plain logits contract.
  if (resolvedName == "BoundaryAwareUNet"):
    # Return the thin wrapper that discards the auxiliary boundary output.
    model = BoundaryAwareWrapper(model)
  # Return the configured segmentation model.
  return model


# Define the wrapper that normalizes the boundary-aware U-Net forward contract.
class BoundaryAwareWrapper(torch.nn.Module):

  # Initialize the boundary-aware wrapper around the native model.
  def __init__(self, model):
    # Call the parent neural network module constructor.
    super(BoundaryAwareWrapper, self).__init__()
    # Store the wrapped boundary-aware model.
    self.model = model

  # Define the forward pass that keeps only the segmentation logits.
  def forward(self, x):
    # Run the native forward pass which returns a (logits, boundary) tuple.
    outputs = self.model(x)
    # Return the segmentation logits and drop the auxiliary boundary branch.
    return outputs[0]


# Load and preprocess one image and mask pair into aligned arrays.
# Define the maximum number of unique values a mask may carry and still be read as an exact label map.
MAX_EXACT_LABEL_VALUES = 16

# Define the maximum magnitude of a label value inside an exact label map.
MAX_EXACT_LABEL_VALUE = 32


# Compute the Otsu threshold of a two-dimensional integer label array.
def ComputeOtsuThreshold(values: np.ndarray) -> int:
  '''
  Compute the Otsu threshold of a label array without external dependencies.

  The helper builds the 256-bin histogram of the array values and maximizes
  the between-class variance over every candidate split; it is used to separate
  the two modes of soft (anti-aliased orJPEG-compressed) grayscale masks.
  '''

  # Build the 256-bin histogram of the values (values above 255 saturate into the last bin).
  hist = np.bincount(np.clip(values.ravel(), 0, 255).astype(np.int64), minlength=256).astype(np.float64)
  # Resolve the total pixel count.
  total = hist.sum()
  # Return the midpoint when the histogram is empty.
  if (total == 0):
    # Return the neutral midpoint.
    return 128
  # Resolve the cumulative sums of the bin weights.
  weightLow = np.cumsum(hist)
  # Resolve the cumulative sums of the bin-value-weighted histograms.
  sumLow = np.cumsum(hist * np.arange(256, dtype=np.float64))
  # Resolve the total value sum.
  sumTotal = sumLow[-1]
  # Iterate over every candidate threshold bin.
  bestThreshold = 0
  # Initialize the best between-class variance.
  bestVariance = -1.0
  # Iterate over the candidate thresholds (excluding the saturated edge bins).
  for t in range(1, 255):
    # Resolve the background weight and mean of the split.
    w0 = weightLow[t - 1]
    # Skip the empty background side.
    if (w0 == 0):
      # Continue to the next threshold.
      continue
    # Resolve the foreground weight of the split.
    w1 = total - w0
    # Skip the empty foreground side.
    if (w1 == 0):
      # Break when the foreground side is empty for every later threshold too.
      break
    # Resolve the background mean of the split.
    mu0 = sumLow[t - 1] / w0
    # Resolve the foreground mean of the split.
    mu1 = (sumTotal - sumLow[t - 1]) / w1
    # Compute the between-class variance of the split.
    variance = w0 * w1 * (mu0 - mu1) ** 2
    # Keep the split with the larger variance.
    if (variance > bestVariance):
      # Store the best variance.
      bestVariance = variance
      # Store the best threshold.
      bestThreshold = t
  # Return the best threshold.
  return bestThreshold


# Read one mask file into the normalized label convention shared by every consumer.
def ReadSegmentationMaskFile(maskPath: str, imageSize: Optional[int] = None) -> np.ndarray:
  '''
  Read one ground-truth mask file and normalize it to the label convention.

  A mask stored in a wide-integer mode (16/32-bit PNG) is always treated as an
  exact label map - those modes exist precisely to store label values - while
  a byte mask carrying few small values (at most 16 values, each at most 32)
  is also treated as an exact label map. A byte mask carrying many distinct
  grayscale values is a soft mask (anti-aliased edges, JPEG-compressed
  boundaries, or a grayscale confidence rendering); it is binarized with an
  Otsu threshold so the foreground regions survive instead of collapsing onto
  the handful of pixels that happen to store the exact label value.
  '''

  # Open the mask file.
  with Image.open(maskPath) as openedMask:
    # Resolve whether the file stores a wide-integer label map.
    isWideMode = openedMask.mode in ("I", "I;16", "I;16B", "F")
    # Read wide-integer masks natively instead of clipping them through the eight-bit conversion.
    if (isWideMode):
      # Resize the wide mask with nearest-neighbor interpolation without the grayscale conversion.
      resizedMask = openedMask.resize((imageSize, imageSize), Image.NEAREST) if (
        imageSize is not None) else openedMask.copy()
    else:
      # Convert the byte mask to grayscale and resize it with nearest-neighbor interpolation.
      resizedMask = (openedMask.convert("L").resize((imageSize, imageSize), Image.NEAREST) if (imageSize is not None)
                     else openedMask.convert("L").copy())
  # Convert the resized mask to the integer label array.
  maskArray = np.asarray(resizedMask, dtype=np.int64)
  # Collapse the value axis of grayscale-loaded RGBA-remnant masks when present.
  if (maskArray.ndim == 3):
    # Take the first channel of the accidental multi-channel mask.
    maskArray = maskArray[:, :, 0]
  # Normalize the exact two-value storage conventions to the label convention.
  uniqueValues = np.unique(maskArray)
  # Apply the 0/255 storage convention remap.
  if (set(uniqueValues.tolist()) <= {0, 255}):
    # Map the white foreground pixels to label 1.
    maskArray = (maskArray == 255).astype(np.int64)
  # Return the exact label map untouched: wide modes always, byte masks with few small values.
  elif (isWideMode or (
    (uniqueValues.size <= MAX_EXACT_LABEL_VALUES) and (int(uniqueValues.max()) <= MAX_EXACT_LABEL_VALUE))):
    # Return the label map as-is (already a class-index map).
    return maskArray
  # Binarize the soft grayscale mask with the Otsu threshold of its two modes.
  else:
    # Compute the Otsu threshold separating the two grayscale modes.
    threshold = ComputeOtsuThreshold(maskArray)
    # Binarize the soft mask around the threshold.
    maskArray = (maskArray >= threshold).astype(np.int64)
  # Return the normalized label map.
  return maskArray


def LoadSegmentationPair(
  imagePath: str,
  maskPath: str,
  imageSize: int,
  inputChannels: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
  '''
  Load one image and its ground-truth mask from disk as aligned arrays.

  Images are resized with bilinear interpolation and converted to the requested
  channel count; masks are read through the shared normalized mask reader
  (nearest-neighbor resize so labels are never blended, storage-convention
  normalization, and Otsu binarization of soft grayscale masks) and returned
  as a two-dimensional integer label map.
  '''

  # Open the image file and convert it to the RGB convention.
  with Image.open(imagePath) as openedImage:
    # Convert the image to RGB and resize it with bilinear interpolation.
    resizedImage = openedImage.convert("RGB").resize((imageSize, imageSize), Image.BILINEAR)
  # Read the mask through the shared normalized mask reader (conventions and soft masks handled identically everywhere).
  maskArray = ReadSegmentationMaskFile(maskPath, imageSize)
  # Convert the resized image to a floating-point array in the [0, 1] range.
  imageArray = np.asarray(resizedImage, dtype=np.float32) / 255.0
  # Adapt the channel count of the image array to the requested input channels.
  if (inputChannels == 1):
    # Collapse the RGB image to a single luminance channel when requested.
    imageArray = (imageArray[:, :, 0] * 0.299 + imageArray[:, :, 1] * 0.587 + imageArray[:, :, 2] * 0.114).astype(
      np.float32)
    # Add the channel axis back after the luminance collapse.
    imageArray = imageArray[:, :, np.newaxis]
  # Return the aligned image and mask arrays.
  return imageArray, maskArray


# Discover image and mask file pairs inside one dataset directory.
def DiscoverSegmentationPairs(dataDir: str, imagesFolderName: str = "Images", masksFolderName: str = "Masks") -> Tuple[
  List[str], List[str]]:
  '''
  Discover aligned image and mask file lists inside one dataset directory.

  The discovery accepts the canonical Images/Masks folder pair of the HMB
  convention; when the pair is missing it falls back to a recursive scan that
  matches image and mask files by basename across the directory tree.
  '''

  # Resolve the canonical images directory inside the provided root.
  imagesDir = Path(dataDir) / imagesFolderName
  # Resolve the canonical masks directory inside the provided root.
  masksDir = Path(dataDir) / masksFolderName
  # Check whether the canonical folder pair exists.
  if (imagesDir.is_dir() and masksDir.is_dir()):
    # Collect the image file paths sorted for reproducibility.
    imageFiles = sorted([str(p) for p in imagesDir.iterdir() if (p.suffix.lower() in IMAGE_SUFFIXES)])
    # Collect the mask file paths sorted for reproducibility.
    maskFiles = sorted([str(p) for p in masksDir.iterdir() if (p.suffix.lower() in IMAGE_SUFFIXES)])
  else:
    # Initialize the recursive image and mask collectors.
    imageFiles, maskFiles = [], []
    # Walk the directory tree recursively to find every image-like file.
    for candidate in sorted(Path(dataDir).rglob("*")):
      # Skip every entry that is not a file with an accepted suffix.
      if ((not candidate.is_file()) or (candidate.suffix.lower() not in IMAGE_SUFFIXES)):
        # Continue to the next candidate entry.
        continue
      # Classify the file as a mask when any mask marker appears in its path.
      if ((masksFolderName.lower() in candidate.parent.name.lower()) or (candidate.stem.lower().endswith("_mask"))):
        # Append the file to the recursive mask collector.
        maskFiles.append(str(candidate))
      else:
        # Append the file to the recursive image collector.
        imageFiles.append(str(candidate))
  # Build the basename lookup of the discovered mask files.
  maskByStem = {Path(p).stem: p for p in maskFiles}
  # Align the image list with the mask list by the shared basename.
  alignedImages, alignedMasks = [], []
  # Iterate over every discovered image file.
  for imagePath in imageFiles:
    # Resolve the matching mask path by the image basename.
    maskPath = maskByStem.get(Path(imagePath).stem)
    # Keep the pair only when a matching mask exists.
    if (maskPath is not None):
      # Append the image path to the aligned list.
      alignedImages.append(imagePath)
      # Append the matching mask path to the aligned list.
      alignedMasks.append(maskPath)
  # Return the aligned pair lists.
  return alignedImages, alignedMasks


# Build the lookup table remapping the raw mask label values onto the contiguous class identifiers.
def BuildLabelLut(classLabelValues: List[int]) -> np.ndarray:
  '''
  Build the raw-to-contiguous label lookup table of the dataset.

  The masks may carry arbitrary positive label values (for example 1, 2, and 4,
  or the 0/255 storage convention remapped to 0/1); the lookup table maps every
  raw value onto its contiguous class identifier 1..K so the model channels, the
  exported label maps, and the metric helpers all share one label space. Raw
  values that never appear in the training masks map to the background.
  '''

  # Initialize the lookup table mapping every raw value to the background by default.
  lut = np.zeros(max(classLabelValues) + 1, dtype=np.int64)
  # Iterate over the raw label values with their contiguous class identifiers.
  for contiguousId, rawLabel in enumerate(classLabelValues, start=1):
    # Map the raw label value onto its contiguous class identifier.
    lut[rawLabel] = contiguousId
  # Return the label lookup table.
  return lut


# Scan the training masks and compute the foreground pixel fraction of the binary task.
def ComputeForegroundFraction(maskFiles: List[str], imageSize: int, labelLut: Optional[np.ndarray] = None) -> float:
  '''
  Scan the mask files at the training resolution and compute the foreground fraction.

  The fraction drives the automatic positive-class weight of the binary BCE
  objective: the masks are loaded with the exact normalized reader of the
  training dataset (nearest-neighbor resize, storage-convention remap, Otsu
  binarization of soft grayscale masks, and the raw-to-contiguous lookup
  table) so the computed weight matches the tensors the training loop sees.
  '''

  # Initialize the foreground pixel counter of the scan.
  foregroundPixels = 0
  # Initialize the total pixel counter of the scan.
  totalPixels = 0
  # Iterate over every mask file of the scan.
  for maskPath in maskFiles:
    # Read the mask through the shared normalized mask reader (identical to the training tensors).
    maskArray = ReadSegmentationMaskFile(maskPath, imageSize)
    # Apply the raw-to-contiguous lookup table when one is configured.
    if (labelLut is not None):
      # Remap the in-range raw values and send the out-of-range values to the background.
      maskArray = np.where(maskArray < labelLut.size, labelLut[np.minimum(maskArray, labelLut.size - 1)], 0)
    # Accumulate the foreground pixels of the mask.
    foregroundPixels += int((maskArray > 0).sum())
    # Accumulate the total pixels of the mask.
    totalPixels += int(maskArray.size)
  # Return the foreground fraction or the neutral half when no pixels were scanned.
  return (foregroundPixels / totalPixels) if (totalPixels > 0) else 0.5


# Detect whether the dataset root already carries train/val/test split folders.
def ResolveDatasetSplitRoot(dataDir: str) -> bool:
  '''
  Detect whether the dataset root already carries the train/val/test splits.

  Returns True when the root directory contains a "train" folder with a
  discoverable image/mask pair layout; the pipeline then uses the existing
  splits directly instead of creating its own automatic split.
  '''

  # Resolve the train directory inside the dataset root.
  trainDir = Path(dataDir) / "train"
  # Check whether the train directory exists and contains discoverable pairs.
  if (trainDir.is_dir()):
    # Discover the train pairs to confirm the split carries usable data.
    trainImages, _ = DiscoverSegmentationPairs(str(trainDir))
    # Report the split as present when at least one pair is discovered.
    return len(trainImages) > 0
  # Report the split as absent when the train directory is missing or empty.
  return False


# Materialize the automatic train/val/test split of the flat pair layout.
def PerformAutomaticSplit(dataDir: str, ratio: Tuple[float, float, float] = (0.8, 0.1, 0.1), seed: int = 1337) -> None:
  '''
  Materialize the automatic train/val/test split under the dataset root.

  The flat Images/Masks pair layout is partitioned with a seeded shuffle and
  copied into train/val/test folders that mirror the canonical layout, so every
  later run (and every analysis phase) reuses the exact same split without
  re-copying. The copy is skipped entirely when the split folders already exist.
  '''

  # Discover the aligned pair lists of the flat layout.
  imageFiles, maskFiles = DiscoverSegmentationPairs(dataDir)
  # Raise an explicit error when the flat layout carries no usable pairs.
  if (len(imageFiles) == 0):
    # Fail loudly instead of silently training on an empty dataset.
    raise ValueError(f"No image/mask pairs discovered under \"{dataDir}\".")
  # Initialize the random generator with the configured split seed.
  randomGenerator = random.Random(seed)
  # Build the index list of the discovered pairs.
  indices = list(range(len(imageFiles)))
  # Shuffle the index list deterministically with the split seed.
  randomGenerator.shuffle(indices)
  # Resolve the split boundaries from the configured ratio.
  trainEnd = int(round(ratio[0] * len(indices)))
  # Resolve the validation boundary from the configured ratio.
  valEnd = trainEnd + int(round(ratio[1] * len(indices)))
  # Partition the shuffled indices into the three split index lists.
  trainIndices = indices[:trainEnd]
  # Partition the remaining indices into the validation index list.
  valIndices = indices[trainEnd:valEnd]
  # Partition the remaining indices into the testing index list.
  testIndices = indices[valEnd:]
  # Map every split name to its index list.
  splitMap = {"train": trainIndices, "val": valIndices, "test": testIndices}
  # Resolve the automatic split root directory beside the dataset root.
  splitRoot = Path(dataDir).parent / "SegSplit"
  # Resolve the provenance file path of the automatic split.
  provenancePath = splitRoot / "SplitProvenance.json"
  # Assemble the provenance payload of the split for the staleness check.
  provenance = {
    "Ratio"    : [float(v) for v in ratio],
    "Seed"     : int(seed),
    "SourceDir": str(Path(dataDir).resolve()),
    "NumPairs" : len(imageFiles),
    "Splits"   : {name: len(indices) for name, indices in splitMap.items()},
  }
  # Read the recorded provenance when the split folders already exist.
  recordedProvenance = None
  if (provenancePath.is_file()):
    # Load the recorded provenance payload with a guarded parse.
    try:
      with open(provenancePath, "r") as provenanceFile:
        # Parse the recorded provenance JSON.
        recordedProvenance = json.load(provenanceFile)
    except Exception:
      # Treat an unreadable provenance file as a missing one.
      recordedProvenance = None
  # Detect the stale split case: folders exist but the provenance disagrees or is missing.
  splitFoldersExist = all((splitRoot / splitName).is_dir() for splitName in splitMap)
  staleSplit = splitFoldersExist and (
    (recordedProvenance is None) or
    (recordedProvenance.get("Ratio") != provenance["Ratio"]) or
    (int(recordedProvenance.get("Seed", -1)) != provenance["Seed"]) or
    (int(recordedProvenance.get("NumPairs", -1)) != provenance["NumPairs"])
  )
  # Fail loudly on the stale split so a ratio or seed change never trains on the old folders.
  if (staleSplit):
    # Raise the actionable error naming the conflict and the resolution.
    raise RuntimeError(
      f"The automatic split at \"{splitRoot}\" was created with a different Ratio/Seed/source than the current run "
      f"(recorded: {recordedProvenance}). Delete the folder (or point DataDir at a dataset that already carries "
      f"train/val/test folders) so the new split is materialized.")
  # Write the provenance file once with the freshly created split.
  if (not splitFoldersExist):
    # Create the split root directory.
    splitRoot.mkdir(parents=True, exist_ok=True)
    # Dump the provenance payload next to the split folders.
    with open(provenancePath, "w") as provenanceFile:
      # Write the provenance JSON with the numpy-safe encoder.
      json.dump(provenance, provenanceFile, indent=4, cls=NumpyEncoder)
  # Iterate over every split of the partition.
  for splitName, splitIndices in splitMap.items():
    # Resolve the destination split directory inside the dataset root.
    splitDir = splitRoot / splitName
    # Skip the copy when the split directory already exists.
    if (splitDir.exists()):
      # Continue to the next split without touching the existing folder.
      continue
    # Create the destination image and mask directories.
    (splitDir / "Images").mkdir(parents=True, exist_ok=True)
    # Create the destination mask directory.
    (splitDir / "Masks").mkdir(parents=True, exist_ok=True)
    # Copy every pair of the current split into the destination folders.
    for idx in splitIndices:
      # Copy the image file of the current pair.
      shutil.copy2(imageFiles[idx], splitDir / "Images" / Path(imageFiles[idx]).name)
      # Copy the mask file of the current pair.
      shutil.copy2(maskFiles[idx], splitDir / "Masks" / Path(maskFiles[idx]).name)
    # Report the materialized split and its size.
    fprint(f"Automatic split created: {splitDir} ({len(splitIndices)} pairs).")
  # Warn when the testing split ends up empty so the user notices early.
  if (len(testIndices) == 0):
    # Print the explicit warning about the empty testing split.
    fprint("Warning: the testing split is empty; consider a larger dataset or a different ratio.")


# Scan the masks of one directory and derive the ordered class label list.
def DetectMaskClasses(imageFiles: List[str], maskFiles: List[str]) -> List[int]:
  '''
  Scan the provided mask files and derive the sorted list of class labels.

  The scan collects the unique positive label values across every mask; masks
  stored in the 0/255 convention are remapped to 0/1 before the scan so the
  derived class list is stable across storage conventions. Soft grayscale
  masks (many distinct values) are binarized by the shared reader before the
  scan, so such datasets resolve to the binary task instead of exploding into
  hundreds of phantom classes.
  '''

  # Initialize the collector of the discovered positive labels.
  labels = set()
  # Iterate over every mask file of the scan.
  for maskPath in maskFiles:
    # Read the mask through the shared normalized mask reader (no resize: the scan works at the stored resolution).
    maskArray = ReadSegmentationMaskFile(maskPath, None)
    # Extend the label collector with the positive labels of the current mask.
    labels.update(int(v) for v in np.unique(maskArray) if (v > 0))
  # Return the sorted label list (0 is always the implicit background).
  return sorted(labels)


# Apply one paired geometric or photometric augmentation to an image and mask.
def ApplyPairedAugmentation(
  imageArray: np.ndarray,
  maskArray: np.ndarray,
  geometricProbability: float = 0.5,
  photometricProbability: float = 0.3,
  randomGenerator: Optional[random.Random] = None,
) -> Tuple[np.ndarray, np.ndarray]:
  '''
  Apply one paired augmentation draw to an image and its mask.

  The geometric family (horizontal flip, vertical flip, and the 90/180/270
  rotations) transforms the image and the mask identically; the photometric
  family (brightness and contrast jitter) touches the image only so the class
  labels of the mask are never invalidated.
  '''

  # Fall back to the global random module when no generator is supplied.
  rng = randomGenerator if (randomGenerator is not None) else random
  # Copy the inputs so the caller-owned arrays are never mutated.
  augImage = imageArray.copy()
  # Copy the mask array for the same ownership reason.
  augMask = maskArray.copy()
  # Draw the geometric augmentation decision with the configured probability.
  if (rng.random() < geometricProbability):
    # Draw which geometric transformation to apply.
    choice = rng.randint(0, 4)
    # Apply the horizontal flip.
    if (choice == 0):
      # Flip the image along the horizontal axis.
      augImage = np.flip(augImage, axis=1).copy()
      # Flip the mask along the horizontal axis.
      augMask = np.flip(augMask, axis=1).copy()
    # Apply the vertical flip.
    elif (choice == 1):
      # Flip the image along the vertical axis.
      augImage = np.flip(augImage, axis=0).copy()
      # Flip the mask along the vertical axis.
      augMask = np.flip(augMask, axis=0).copy()
    # Apply the 90-degree rotation.
    elif (choice == 2):
      # Rotate the image by 90 degrees.
      augImage = np.rot90(augImage, 1).copy()
      # Rotate the mask by 90 degrees.
      augMask = np.rot90(augMask, 1).copy()
    # Apply the 180-degree rotation.
    elif (choice == 3):
      # Rotate the image by 180 degrees.
      augImage = np.rot90(augImage, 2).copy()
      # Rotate the mask by 180 degrees.
      augMask = np.rot90(augMask, 2).copy()
    # Apply the 270-degree rotation.
    else:
      # Rotate the image by 270 degrees.
      augImage = np.rot90(augImage, 3).copy()
      # Rotate the mask by 270 degrees.
      augMask = np.rot90(augMask, 3).copy()
  # Draw the photometric augmentation decision with the configured probability.
  if (rng.random() < photometricProbability):
    # Draw the brightness factor in the [0.8, 1.2] range.
    brightnessFactor = rng.uniform(0.8, 1.2)
    # Draw the contrast factor in the [0.8, 1.2] range.
    contrastFactor = rng.uniform(0.8, 1.2)
    # Scale the image by the brightness factor and clip to the [0, 1] range.
    augImage = np.clip(augImage * brightnessFactor, 0.0, 1.0)
    # Blend the image toward its channel means by the contrast factor.
    channelMeans = augImage.mean(axis=(0, 1), keepdims=True)
    # Apply the contrast blend and clip to the [0, 1] range.
    augImage = np.clip((augImage - channelMeans) * contrastFactor + channelMeans, 0.0, 1.0)
  # Return the augmented image and mask arrays.
  return augImage.astype(np.float32), augMask.astype(np.int64)


# Define the paired image and mask dataset of the segmentation pipeline.
class SegmentationImageMaskDataset(torch.utils.data.Dataset):
  '''
  Paired image and mask dataset serving tensors for the segmentation training.

  Every item loads one image/mask pair through LoadSegmentationPair, optionally
  applies the paired augmentation of the training split, and returns the image
  tensor (C, H, W) in the [0, 1] range together with the integer label map
  tensor (H, W). The dataset also exposes the aligned file paths so the
  evaluation loops can export per-sample artifacts under the original names.
  '''

  # Initialize the paired segmentation dataset.
  def __init__(
    self,
    imageFiles: List[str],
    maskFiles: List[str],
    imageSize: int,
    inputChannels: int = 3,
    useAugmentation: bool = False,
    geometricProbability: float = 0.5,
    photometricProbability: float = 0.3,
    augmentationSeed: int = 42,
    labelLut: Optional[np.ndarray] = None,
  ) -> None:
    # Call the parent dataset constructor.
    super().__init__()
    # Store the aligned image file list.
    self.imageFiles = list(imageFiles)
    # Store the aligned mask file list.
    self.maskFiles = list(maskFiles)
    # Store the target image size.
    self.imageSize = int(imageSize)
    # Store the input channel count.
    self.inputChannels = int(inputChannels)
    # Store the paired augmentation flag.
    self.useAugmentation = bool(useAugmentation)
    # Store the geometric augmentation probability.
    self.geometricProbability = float(geometricProbability)
    # Store the photometric augmentation probability.
    self.photometricProbability = float(photometricProbability)
    # Store the raw-to-contiguous label lookup table.
    self.labelLut = labelLut
    # Initialize the per-worker augmentation generator lazily on first access.
    self._augmentationGenerator = None
    # Store the augmentation seed for the lazy per-worker generator.
    self._augmentationSeed = int(augmentationSeed)
    # Guard against misaligned pair lists at construction time.
    if (len(self.imageFiles) != len(self.maskFiles)):
      # Fail loudly on any pair-list misalignment.
      raise ValueError("The image and mask file lists must have identical lengths.")

  # Report the number of pairs in the dataset.
  def __len__(self) -> int:
    # Return the pair count of the aligned lists.
    return len(self.imageFiles)

  # Load, augment, and tensorize one dataset item.
  def __getitem__(self, idx: int):
    # Create the per-worker augmentation generator lazily so every DataLoader worker owns an independent stream.
    if (self._augmentationGenerator is None):
      # Derive the worker identifier when the worker context is available.
      workerInfo = torch.utils.data.get_worker_info()
      # Resolve the worker id (zero in the main process).
      workerId = workerInfo.id if (workerInfo is not None) else 0
      # Seed the independent per-worker generator from the base seed and the worker id.
      self._augmentationGenerator = random.Random(self._augmentationSeed + workerId)
    # Load the aligned image and mask arrays of the requested index.
    imageArray, maskArray = LoadSegmentationPair(
      self.imageFiles[idx],
      self.maskFiles[idx],
      self.imageSize,
      self.inputChannels,
    )
    # Apply the raw-to-contiguous label lookup table when one is configured.
    if (self.labelLut is not None):
      # Remap the in-range raw values and send the out-of-range values to the background.
      maskArray = np.where(maskArray < self.labelLut.size, self.labelLut[np.minimum(maskArray, self.labelLut.size - 1)],
                           0)
    # Apply the paired augmentation when the dataset is the training split.
    if (self.useAugmentation):
      # Apply one paired augmentation draw to the loaded arrays.
      imageArray, maskArray = ApplyPairedAugmentation(
        imageArray,
        maskArray,
        self.geometricProbability,
        self.photometricProbability,
        self._augmentationGenerator,
      )
    # Convert the image array to the channel-first tensor layout.
    imageTensor = torch.from_numpy(np.ascontiguousarray(imageArray.transpose(2, 0, 1))).float()
    # Convert the mask array to the integer label map tensor.
    maskTensor = torch.from_numpy(np.ascontiguousarray(maskArray)).long()
    # Return the image tensor and the mask tensor.
    return imageTensor, maskTensor


# Define the unified data pipeline that resolves splits and builds the loaders.
class PyTorchSegmentationDataPipeline:
  '''
  Unified data pipeline resolving the dataset layout and building the loaders.

  The class accepts a dataset root in any supported layout (already-split
  train/val/test folders, or the flat Images/Masks pair layout), materializes
  the automatic split once when needed, auto-detects the class list from the
  training masks, and exposes the train/val/test DataLoaders together with the
  class names and the segmentation task mode (binary or multi-class).
  '''

  # Initialize the unified segmentation data pipeline.
  def __init__(
    self,
    dataDir: str,
    batchSize: int = 16,
    imageSize: int = 256,
    inputChannels: int = 3,
    numClasses: Optional[int] = None,
    useAugmentation: bool = True,
    geometricProbability: float = 0.5,
    photometricProbability: float = 0.3,
    numWorkers: int = 2,
    splitRatio: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    splitSeed: int = 1337,
    augmentationSeed: int = 42,
    pinMemory: bool = False,
  ) -> None:
    # Store the dataset root directory.
    self.dataDir = str(dataDir)
    # Store the batch size of every loader.
    self.batchSize = int(batchSize)
    # Store the target image size.
    self.imageSize = int(imageSize)
    # Store the input channel count.
    self.inputChannels = int(inputChannels)
    # Store the configured class count (None means auto-detect).
    self.numClassesConfig = numClasses
    # Store the paired augmentation flag of the training split.
    self.useAugmentation = bool(useAugmentation)
    # Store the geometric augmentation probability.
    self.geometricProbability = float(geometricProbability)
    # Store the photometric augmentation probability.
    self.photometricProbability = float(photometricProbability)
    # Store the data loader worker count.
    self.numWorkers = int(numWorkers)
    # Store the automatic split ratio.
    self.splitRatio = tuple(splitRatio)
    # Store the automatic split seed.
    self.splitSeed = int(splitSeed)
    # Store the augmentation generator seed.
    self.augmentationSeed = int(augmentationSeed)
    # Store the pinned-memory flag of the loaders.
    self.pinMemory = bool(pinMemory)
    # Initialize the train/val/test loader slots.
    self.train = None
    # Initialize the validation loader slot.
    self.val = None
    # Initialize the testing loader slot.
    self.test = None
    # Initialize the class label list.
    self.classLabels = []
    # Initialize the raw-to-contiguous label lookup table.
    self.labelLut = None
    # Initialize the foreground pixel fraction of the binary task.
    self.foregroundFraction = float("nan")
    # Initialize the class name list.
    self.classNames = []
    # Initialize the segmentation task mode.
    self.taskMode = "binary"
    # Build the dataset and the loaders of every available split.
    self._Build()

  # Resolve the dataset layout and build the loaders of every split.
  def _Build(self) -> None:
    # Detect whether the dataset root already carries the split folders.
    hasSplits = ResolveDatasetSplitRoot(self.dataDir)
    # Resolve the effective split root: the dataset root itself when it is pre-split, the automatic split folder otherwise.
    splitRoot = self.dataDir if (hasSplits) else str(Path(self.dataDir).parent / "SegSplit")
    # Materialize the automatic split when the root is the flat pair layout.
    if (not hasSplits):
      # Create the train/val/test folders under the dataset root once.
      PerformAutomaticSplit(self.dataDir, self.splitRatio, self.splitSeed)
    # Discover the pair lists of the training split from the effective split root.
    trainImages, trainMasks = DiscoverSegmentationPairs(str(Path(splitRoot) / "train"))
    # Discover the pair lists of the validation split.
    valImages, valMasks = DiscoverSegmentationPairs(str(Path(splitRoot) / "val"))
    # Discover the pair lists of the testing split.
    testImages, testMasks = DiscoverSegmentationPairs(str(Path(splitRoot) / "test"))
    # Resolve the class label list from the configuration or the mask scan.
    if (self.numClassesConfig is None):
      # Auto-detect the positive labels from the training masks.
      self.classLabels = DetectMaskClasses(trainImages, trainMasks)
    else:
      # Derive the explicit label list from the configured class count.
      self.classLabels = list(range(1, int(self.numClassesConfig) + 1))
    # Raise an explicit error when no positive class is resolvable.
    if (len(self.classLabels) == 0):
      # Fail loudly instead of training a degenerate zero-class task.
      raise ValueError("No positive class label found in the masks; check the dataset or set NumClasses.")
    # Build the raw-to-contiguous label lookup table of the dataset.
    self.labelLut = BuildLabelLut(self.classLabels)
    # Derive the task mode from the number of positive classes.
    self.taskMode = "binary" if (len(self.classLabels) == 1) else "multiclass"
    # Derive the ordered class name list (background first).
    self.classNames = ["Background"] + [f"Class{label}" for label in self.classLabels]
    # Resolve the model output channel count from the task mode.
    self.numClasses = 1 if (self.taskMode == "binary") else (len(self.classLabels) + 1)
    # Report the resolved class configuration.
    fprint(f"Task mode: {self.taskMode} | Classes: {self.classNames} | Model channels: {self.numClasses}")
    # Compute the foreground pixel fraction of the binary task for the positive-class weighting.
    self.foregroundFraction = ComputeForegroundFraction(trainMasks, self.imageSize, self.labelLut) if (
      self.taskMode == "binary") else float("nan")
    # Report the resolved foreground fraction of the binary task.
    if (self.taskMode == "binary"):
      # Report the fraction driving the automatic positive-class weight.
      fprint(f"Binary foreground fraction: {self.foregroundFraction:.4f}")
    # Build the training dataset with the paired augmentation enabled.
    trainDataset = SegmentationImageMaskDataset(
      trainImages, trainMasks, self.imageSize, self.inputChannels,
      useAugmentation=self.useAugmentation,
      geometricProbability=self.geometricProbability,
      photometricProbability=self.photometricProbability,
      augmentationSeed=self.augmentationSeed,
      labelLut=self.labelLut,
    )
    # Build the validation dataset without augmentation.
    valDataset = SegmentationImageMaskDataset(valImages, valMasks, self.imageSize, self.inputChannels,
                                              labelLut=self.labelLut)
    # Build the testing dataset without augmentation.
    testDataset = SegmentationImageMaskDataset(testImages, testMasks, self.imageSize, self.inputChannels,
                                               labelLut=self.labelLut)
    # Build the training loader when the training split carries pairs.
    if (len(trainDataset) > 0):
      # Create the shuffled training loader.
      self.train = torch.utils.data.DataLoader(
        trainDataset, batch_size=self.batchSize, shuffle=True,
        num_workers=self.numWorkers, pin_memory=self.pinMemory, drop_last=False,
      )
    # Build the validation loader when the validation split carries pairs.
    if (len(valDataset) > 0):
      # Create the ordered validation loader.
      self.val = torch.utils.data.DataLoader(
        valDataset, batch_size=self.batchSize, shuffle=False,
        num_workers=self.numWorkers, pin_memory=self.pinMemory, drop_last=False,
      )
    # Build the testing loader when the testing split carries pairs.
    if (len(testDataset) > 0):
      # Create the ordered testing loader.
      self.test = torch.utils.data.DataLoader(
        testDataset, batch_size=self.batchSize, shuffle=False,
        num_workers=self.numWorkers, pin_memory=self.pinMemory, drop_last=False,
      )
    # Report the resolved split sizes.
    fprint(f"Split sizes | Train: {len(trainDataset)} | Val: {len(valDataset)} | Test: {len(testDataset)}")

  # Shut down the loader workers before the interpreter exits.
  def Shutdown(self) -> None:
    # Iterate over every loader slot of the pipeline.
    for loader in [self.train, self.val, self.test]:
      # Skip the empty loader slots.
      if (loader is None):
        # Continue to the next loader slot.
        continue
      # Resolve the active iterator of the loader when one exists.
      iterator = getattr(loader, "_iterator", None)
      # Shut down the worker pool of a live iterator when the hook exists.
      if ((iterator is not None) and (hasattr(iterator, "_shutdown_workers"))):
        # Stop the loader worker processes of the live iterator.
        iterator._shutdown_workers()
      # Drop the loader reference so the garbage collector reaps any persistent workers.
      del loader


# Define the region-based loss wrapper for the multi-class one-hot contract.
class MultiClassRegionLoss(torch.nn.Module):
  '''
  Adapter applying a binary region-based HMB loss to multi-class one-hot maps.

  The HMB segmentation losses are binary (sigmoid) objectives; the adapter
  one-hot encodes the integer label maps into per-class channels and averages
  the loss over the foreground class channels, so every region-based loss works
  unchanged for multi-class tasks while the background channel stays excluded
  from the region objective.
  '''

  # Initialize the multi-class region loss adapter.
  def __init__(self, baseLoss: torch.nn.Module, numClasses: int) -> None:
    # Call the parent neural network module constructor.
    super(MultiClassRegionLoss, self).__init__()
    # Store the wrapped binary region loss.
    self.baseLoss = baseLoss
    # Store the channel count of the one-hot encoding.
    self.numClasses = int(numClasses)

  # Define the forward pass over the logits and the integer label maps.
  def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    # One-hot encode the integer label maps into the class channels.
    oneHot = torch.nn.functional.one_hot(targets.long(), num_classes=self.numClasses)
    # Move the class axis into the channel position (N, C, H, W).
    oneHot = oneHot.permute(0, 3, 1, 2).contiguous().float()
    # Initialize the per-class loss accumulator.
    classLosses = []
    # Iterate over every foreground class channel.
    for classIdx in range(1, self.numClasses):
      # Slice the contiguous logits of the current foreground class.
      classLogits = logits[:, classIdx: classIdx + 1, :, :].contiguous()
      # Slice the contiguous one-hot channel of the current foreground class.
      classTargets = oneHot[:, classIdx: classIdx + 1, :, :].contiguous()
      # Compute the region loss of the current class channel.
      classLosses.append(self.baseLoss(classLogits, classTargets))
    # Return the mean loss over the foreground class channels.
    return torch.stack(classLosses).mean()


# Define the binary cross-entropy loss on the single sigmoid channel.
class BinaryCrossEntropyLossWrapper(torch.nn.Module):
  '''
  Binary segmentation loss on the single sigmoid channel of the binary task.

  The wrapper applies BCEWithLogitsLoss to the raw foreground logits against
  the binarized label map, the exact pixel-wise CrossEntropy baseline of the
  binary segmentation task. The positive-class weight balances the label
  imbalance: with the default AutoPosWeight the weight is derived from the
  training foreground fraction (clamped to a safe range) so the dominant
  background cannot reduce the objective to the background-collapse plateau.
  '''

  # Initialize the binary cross-entropy wrapper.
  def __init__(self, posWeight: Optional[float] = None) -> None:
    # Call the parent neural network module constructor.
    super(BinaryCrossEntropyLossWrapper, self).__init__()
    # Create the numerically stable logits loss module.
    self.lossFn = torch.nn.BCEWithLogitsLoss(
      pos_weight=torch.tensor(float(posWeight)) if (posWeight is not None) else None)

  # Define the forward pass over the foreground logits and the label maps.
  def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    # Binarize the integer label maps into float foreground targets of the logits shape.
    binaryTargets = (targets > 0).float().unsqueeze(1)
    # Return the BCEWithLogits loss of the foreground channel.
    return self.lossFn(logits, binaryTargets)


# Resolve the effective positive-class weight of the binary BCE objective.
def ResolveBinaryPosWeight(configuredValue: Any, foregroundFraction: float) -> Optional[float]:
  '''
  Resolve the positive-class weight of the binary BCEWithLogits objective.

  The configured value may be a number (used as-is), "Auto" (derived from the
  training foreground fraction as (1 - p) / p, clamped to the safe range
  [1.0, 100.0]), or None/anything else (no weighting). The auto weight is the
  standard inverse-frequency balance: with a 7 percent foreground the weight is
  about 13, so a background pixel error costs as much as a foreground pixel
  error and the model cannot minimize the loss by predicting all background.
  '''

  # Resolve the automatic weight from the foreground fraction when requested.
  if (isinstance(configuredValue, str) and (configuredValue.strip().lower() == "auto")):
    # Guard the degenerate fraction range.
    clampedFraction = min(max(foregroundFraction, 0.01), 0.99)
    # Return the clamped inverse-frequency positive weight.
    return min(max((1.0 - clampedFraction) / clampedFraction, 1.0), 100.0)
  # Return the explicit numeric weight when one is configured.
  if (isinstance(configuredValue, (int, float)) and (not isinstance(configuredValue, bool))):
    # Return the explicit weight value.
    return float(configuredValue)
  # Return the unweighted sentinel.
  return None


# Define the float-target adapter of the binary HMB region losses.
class BinaryRegionLossAdapter(torch.nn.Module):
  '''
  Adapter aligning the binary HMB region losses with the training tensor contract.

  The HMB region losses (Dice, DiceBCE, Jaccard, Tversky, Focal) flatten
  logits and targets elementwise; the training loop passes the single-channel
  logits (N, 1, H, W) and the integer label maps (N, H, W). The adapter
  binarizes the labels to float targets of the exact logits shape first, so
  every region loss receives aligned float tensors and never crashes on the
  shape or dtype contract.
  '''

  # Initialize the binary region loss adapter.
  def __init__(self, baseLoss: torch.nn.Module) -> None:
    # Call the parent neural network module constructor.
    super(BinaryRegionLossAdapter, self).__init__()
    # Store the wrapped binary region loss.
    self.baseLoss = baseLoss

  # Define the forward pass over the foreground logits and the label maps.
  def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    # Binarize the integer label maps into float foreground targets of the logits shape.
    binaryTargets = (targets > 0).float().unsqueeze(1)
    # Return the region loss of the aligned logits and float targets.
    return self.baseLoss(logits, binaryTargets)


# Build the configured segmentation loss for the resolved task mode.
def BuildSegmentationLoss(lossName: str, numClasses: int, taskMode: str,
                          posWeight: Optional[float] = None) -> torch.nn.Module:
  '''
  Instantiate the configured segmentation loss through the HMB loss registry.

  The binary task trains on the single sigmoid channel; the multi-class task
  trains the pixel-wise CrossEntropy on the softmax head, the Generalized Dice
  on one-hot targets, and every other region-based HMB loss through the
  per-class one-hot adapter.
  '''

  # Normalize the incoming loss name.
  cleanedName = str(lossName).strip()
  # Resolve the binary loss family.
  if (taskMode == "binary"):
    # Map the CrossEntropy alias of the binary task onto the BCEWithLogits baseline.
    if (cleanedName in ("CrossEntropy", "BCEWithLogits")):
      # Return the binary cross-entropy wrapper with the resolved positive weight.
      return BinaryCrossEntropyLossWrapper(posWeight)
    # Resolve the region-based losses through the HMB registry names.
    regionMap = {"Dice" : DiceLoss, "DiceBCE": DiceBCELoss, "Jaccard": JaccardLoss, "Tversky": TverskyLoss,
                 "Focal": FocalLoss}
    # Check the region-based registry for the requested loss.
    if (cleanedName in regionMap):
      # Return the float-target adapter around the requested binary region loss.
      return BinaryRegionLossAdapter(regionMap[cleanedName]())
  else:
    # Map the CrossEntropy of the multi-class task onto the pixel-wise objective.
    if (cleanedName == "CrossEntropy"):
      # Return the standard pixel-wise cross-entropy over the softmax head.
      return torch.nn.CrossEntropyLoss()
    # Map the Generalized Dice onto its native one-hot multi-class objective.
    if (cleanedName == "GeneralizedDice"):
      # Return the HMB generalized dice loss.
      return GeneralizedDiceLossWrapper(numClasses)
    # Resolve the remaining region-based losses through the one-hot adapter.
    regionMap = {"Dice" : DiceLoss, "DiceBCE": DiceBCELoss, "Jaccard": JaccardLoss, "Tversky": TverskyLoss,
                 "Focal": FocalLoss}
    # Check the region-based registry for the requested loss.
    if (cleanedName in regionMap):
      # Return the per-class one-hot adapter around the requested loss.
      return MultiClassRegionLoss(regionMap[cleanedName](), numClasses)
  # Raise an explicit error listing the supported loss names.
  raise ValueError(
    f"Unsupported loss function \"{cleanedName}\" for the {taskMode} task. Available: CrossEntropy, Dice, DiceBCE, Jaccard, Tversky, Focal, GeneralizedDice.")


# Define the one-hot adapter of the HMB generalized dice loss.
class GeneralizedDiceLossWrapper(torch.nn.Module):
  '''
  Adapter encoding the integer label maps for the HMB generalized dice loss.

  The native HMB GeneralizedDiceLoss expects one-hot targets of shape
  (N, C, H, W); the adapter performs the encoding so the training loop can
  keep passing the integer label maps it loads from disk.
  '''

  # Initialize the generalized dice adapter.
  def __init__(self, numClasses: int) -> None:
    # Call the parent neural network module constructor.
    super(GeneralizedDiceLossWrapper, self).__init__()
    # Create the wrapped HMB loss instance.
    self.baseLoss = GeneralizedDiceLoss()
    # Store the channel count of the one-hot encoding.
    self.numClasses = int(numClasses)

  # Define the forward pass over the logits and the integer label maps.
  def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    # One-hot encode the integer label maps into the class channels.
    oneHot = torch.nn.functional.one_hot(targets.long(), num_classes=self.numClasses)
    # Move the class axis into the channel position (N, C, H, W).
    oneHot = oneHot.permute(0, 3, 1, 2).contiguous().float()
    # Return the generalized dice loss of the encoded maps.
    return self.baseLoss(logits, oneHot)


# Convert the raw model logits into probability maps and the predicted label maps.
def ComputePredictionFromLogits(logits: torch.Tensor, taskMode: str) -> Tuple[np.ndarray, np.ndarray]:
  '''
  Convert the raw segmentation logits into probability and label maps.

  The binary task applies the sigmoid to the single foreground channel and
  thresholds at 0.5; the multi-class task applies the softmax over the class
  axis and takes the per-pixel argmax. The returned probability array keeps
  the full (N, C, H, W) layout (C = 2 for the binary task: background and
  foreground) so every downstream analysis phase shares one canonical layout.
  '''

  # Detach the logits and move them to the CPU as a numpy array.
  logitsNumpy = logits.detach().float().cpu().numpy()
  # Resolve the probability maps of the binary task.
  if (taskMode == "binary"):
    # Apply the sigmoid to the single foreground channel.
    foregroundProbs = 1.0 / (1.0 + np.exp(-logitsNumpy[:, 0, :, :]))
    # Stack the background and foreground probabilities into the (N, 2, H, W) layout.
    probabilities = np.stack([1.0 - foregroundProbs, foregroundProbs], axis=1)
    # Threshold the foreground channel at 0.5 for the binary label maps.
    labelMaps = (foregroundProbs > 0.5).astype(np.int64)
  else:
    # Stabilize the softmax by subtracting the per-pixel maximum.
    shifted = logitsNumpy - logitsNumpy.max(axis=1, keepdims=True)
    # Exponentiate the shifted logits for the softmax numerator.
    expShifted = np.exp(shifted)
    # Normalize the exponentials into the per-pixel class probabilities.
    probabilities = expShifted / expShifted.sum(axis=1, keepdims=True)
    # Take the per-pixel argmax for the multi-class label maps.
    labelMaps = np.argmax(probabilities, axis=1).astype(np.int64)
  # Return the probability maps and the predicted label maps.
  return probabilities.astype(np.float32), labelMaps


# Compute the per-sample metric block of one predicted and ground-truth pair.
def ComputeSampleMetrics(predMap: np.ndarray, gtMap: np.ndarray, classLabels: List[int], taskMode: str) -> Dict[
  str, float]:
  '''
  Compute the per-sample metric block of one prediction and ground-truth pair.

  The block restricts the region metrics to the classes present in the pair
  (the union of the predicted and the ground-truth labels) so absent classes
  never inflate the macro averages, and adds the guarded boundary metrics
  (boundary F1, Hausdorff distance family, surface Dice) of the foreground.
  '''

  # Initialize the metric block of the current sample.
  metrics = {}
  # Collect the class labels present in the pair.
  presentLabels = sorted(set(np.unique(predMap).tolist()) | set(np.unique(gtMap).tolist()))
  # Restrict the present labels to the known positive classes.
  presentForeground = [c for c in presentLabels if (c in classLabels)]
  # Binarize the maps to the foreground union when no positive class is present.
  if (len(presentForeground) == 0):
    # Fall back to the overall pixel accuracy of the empty pair.
    metrics["Dice"] = 1.0 if (np.array_equal(predMap, gtMap)) else 0.0
    # Report the degenerate intersection-over-union.
    metrics["IoU"] = metrics["Dice"]
    # Report the degenerate F1.
    metrics["F1"] = metrics["Dice"]
    # Report the pixel accuracy of the pair.
    metrics["PixelAccuracy"] = float((predMap == gtMap).mean())
    # Report the remaining block members as degenerate values.
    metrics["Precision"] = metrics["Dice"]
    # Report the degenerate recall.
    metrics["Recall"] = metrics["Dice"]
    # Return the degenerate metric block early.
    return metrics
  # Initialize the per-present-class metric collectors.
  diceValues, iouValues, precisionValues, recallValues, f1Values, accuracyValues = [], [], [], [], [], []
  # Binarize the maps to the foreground union once for the sample-level overlap.
  predUnion = np.isin(predMap, classLabels).astype(np.uint8)
  # Binarize the ground truth to the same foreground union.
  gtUnion = np.isin(gtMap, classLabels).astype(np.uint8)
  # Compute the sample-level union overlap table (the per-sample Dice of the record).
  unionTable = ComputeSegmentationMetricsTable(predUnion, gtUnion, metrics=("dice", "iou", "precision", "recall"))
  # Iterate over every present foreground class.
  for classIdx in presentForeground:
    # Binarize the prediction to the current class channel.
    predBinary = (predMap == classIdx).astype(np.uint8)
    # Binarize the ground truth to the current class channel.
    gtBinary = (gtMap == classIdx).astype(np.uint8)
    # Compute the overlap metric table of the current class pair.
    table = ComputeSegmentationMetricsTable(predBinary, gtBinary,
                                            metrics=("dice", "iou", "precision", "recall", "accuracy"))
    # Collect the class metrics into the per-sample accumulators.
    diceValues.append(table["dice"])
    # Collect the intersection-over-union.
    iouValues.append(table["iou"])
    # Collect the precision.
    precisionValues.append(table["precision"])
    # Collect the recall.
    recallValues.append(table["recall"])
    # Collect the pixel accuracy.
    accuracyValues.append(table["accuracy"])
    # Collect the F1 through the HMB F1 helper of the binarized pair.
    f1Values.append(float(2 * table["precision"] * table["recall"] / max(table["precision"] + table["recall"], 1e-10)))
  # Average the class metrics into the per-sample block.
  metrics["Dice"] = float(unionTable["dice"])
  # Store the union intersection-over-union of the sample.
  metrics["IoU"] = float(unionTable["iou"])
  # Store the union precision of the sample.
  metrics["Precision"] = float(unionTable["precision"])
  # Store the union recall of the sample.
  metrics["Recall"] = float(unionTable["recall"])
  # Average the F1 values.
  metrics["F1"] = float(np.mean(f1Values)) if (f1Values) else float(unionTable["dice"])
  # Average the pixel accuracy values.
  metrics["PixelAccuracy"] = float(np.mean(accuracyValues)) if (accuracyValues) else float((predMap == gtMap).mean())
  # Add the overall pixel accuracy of the full label maps.
  metrics["OverallPixelAccuracy"] = float((predMap == gtMap).mean())
  # Compute the guarded boundary metrics of the foreground union.
  try:
    # Reuse the sample-level foreground unions of the overlap block.
    # Check that both unions carry pixels for the boundary family.
    if (predUnion.any() and gtUnion.any()):
      # Compute the boundary F1 at the default dilation ratio.
      metrics["BoundaryF1"] = float(ComputeBoundaryF1Score(predUnion, gtUnion))
      # Compute the Hausdorff distance family through the HMB helper.
      boundaryTable = BoundaryMetrics(predUnion, gtUnion)
      # Collect the symmetric Hausdorff distance.
      metrics["Hausdorff"] = float(boundaryTable["hausdorff"])
      # Collect the 95th-percentile Hausdorff distance.
      metrics["Hausdorff95"] = float(boundaryTable["hausdorff95"])
      # Collect the average surface distance.
      metrics["AverageSurfaceDistance"] = float(boundaryTable["averageSurfaceDistance"])
      # Compute the surface Dice at the one-pixel tolerance.
      metrics["SurfaceDice"] = float(ComputeSurfaceDice(predUnion, gtUnion, tolerance=1.0))
    else:
      # Report the empty-boundary degenerate values.
      metrics["BoundaryF1"] = 1.0 if (predUnion.any() == gtUnion.any()) else 0.0
      # Report the degenerate Hausdorff distance.
      metrics["Hausdorff"] = 0.0 if (predUnion.any() == gtUnion.any()) else float(predMap.shape[0])
      # Report the degenerate 95th-percentile Hausdorff distance.
      metrics["Hausdorff95"] = metrics["Hausdorff"]
      # Report the degenerate average surface distance.
      metrics["AverageSurfaceDistance"] = 0.0
      # Report the degenerate surface Dice.
      metrics["SurfaceDice"] = metrics["BoundaryF1"]
  except Exception:
    # Report the boundary family as not-a-number when the helper fails.
    metrics["BoundaryF1"] = float("nan")
    # Report the failed Hausdorff distance.
    metrics["Hausdorff"] = float("nan")
    # Report the failed 95th-percentile Hausdorff distance.
    metrics["Hausdorff95"] = float("nan")
    # Report the failed average surface distance.
    metrics["AverageSurfaceDistance"] = float("nan")
    # Report the failed surface Dice.
    metrics["SurfaceDice"] = float("nan")
  # Return the per-sample metric block.
  return metrics


# Render the color-coded overlay of a predicted mask on its source image.
def RenderSegmentationOverlay(imageArray: np.ndarray, labelMap: np.ndarray, classLabels: List[int],
                              alpha: float = 0.45) -> np.ndarray:
  '''
  Render the color-coded overlay of a predicted label map on its source image.

  Every foreground class receives a fixed distinct color; the background keeps
  the original image pixels so the overlay highlights the segmented regions
  against the anatomy of the source image.
  '''

  # Define the fixed color palette of the foreground classes.
  palette = [(230, 57, 70), (29, 53, 87), (42, 157, 143), (231, 111, 81), (137, 207, 240), (155, 93, 229), (61, 84, 63),
             (244, 208, 63)]
  # Normalize the image array to the [0, 1] range when needed.
  displayImage = imageArray if (imageArray.max() <= 1.0 + 1e-6) else (imageArray / 255.0)
  # Initialize the overlay canvas from a copy of the image.
  overlay = displayImage.copy()
  # Iterate over every foreground class of the palette.
  for paletteIdx, classIdx in enumerate(classLabels):
    # Resolve the color of the current class from the palette.
    color = np.array(palette[paletteIdx % len(palette)], dtype=np.float32) / 255.0
    # Resolve the pixel mask of the current class.
    classMask = (labelMap == classIdx)
    # Blend the class color into the overlay canvas.
    overlay[classMask] = (1.0 - alpha) * overlay[classMask] + alpha * color
  # Return the clipped overlay canvas.
  return np.clip(overlay, 0.0, 1.0)


# Render the color-coded error map of one predicted and ground-truth pair.
def RenderErrorMap(predMap: np.ndarray, gtMap: np.ndarray, classLabels: List[int]) -> np.ndarray:
  '''
  Render the color-coded error map of one prediction and ground-truth pair.

  True-positive foreground pixels are green, false positives are red, and
  false negatives are blue; the untouched background stays near-white so the
  error map reads as a spatial failure report at one glance.
  '''

  # Initialize the RGB canvas of the error map.
  errorMap = np.ones((predMap.shape[0], predMap.shape[1], 3), dtype=np.float32) * 0.94
  # Binarize the maps to the foreground union of the known classes.
  predUnion = np.isin(predMap, classLabels)
  # Binarize the ground truth to the same foreground union.
  gtUnion = np.isin(gtMap, classLabels)
  # Paint the true-positive pixels green.
  errorMap[predUnion & gtUnion] = np.array([0.20, 0.78, 0.35], dtype=np.float32)
  # Paint the false-positive pixels red.
  errorMap[predUnion & ~gtUnion] = np.array([0.90, 0.16, 0.21], dtype=np.float32)
  # Paint the false-negative pixels blue.
  errorMap[~predUnion & gtUnion] = np.array([0.16, 0.46, 0.90], dtype=np.float32)
  # Return the rendered error map.
  return errorMap


# Render one label map as a color-coded RGB mask on a near-black canvas.
def RenderColorCodedMask(labelMap: np.ndarray, classLabels: List[int]) -> np.ndarray:
  '''
  Render one label map with the fixed overlay palette on a black canvas.

  The renderer paints every foreground class with the exact color the overlay
  and error-map family uses, at the full opacity, on a black background - so
  the exported *_Prediction.png and *_GroundTruth.png masks read at the same
  glance as the overlay panels instead of rendering as near-black index maps.
  '''

  # Create the black display canvas of the mask panel.
  canvas = np.zeros((labelMap.shape[0], labelMap.shape[1], 3), dtype=np.float32)
  # Paint the class regions through the overlay palette at the full opacity.
  return RenderSegmentationOverlay(canvas, labelMap, classLabels, alpha=1.0)


# Write the color legend text file of one prediction export folder.
def WriteColorLegendFile(outputDir, classNames: List[str], classLabels: List[int], overlayAlpha: float = 0.45) -> None:
  '''
  Write the ColorLegend.txt file of one prediction export folder.

  The legend documents every color a folder's exports use: the four error-map
  colors, the per-class palette of the color-coded masks and overlays, and the
  naming convention of the color-coded versus raw class-index files - so any
  figure or PNG of the folder can be interpreted without reading the code.
  '''

  # Define the fixed color palette shared by the overlay and mask renderers.
  palette = [(230, 57, 70), (29, 53, 87), (42, 157, 143), (231, 111, 81), (137, 207, 240), (155, 93, 229), (61, 84, 63),
             (244, 208, 63)]
  # Initialize the legend text lines.
  legendLines = []
  # Append the legend banner.
  legendLines.append("COLOR LEGEND OF THIS FOLDER")
  # Append the empty spacing line.
  legendLines.append("")
  # Append the error-map section banner.
  legendLines.append("1. ERROR MAP COLORS (*_ErrorMap.png and the \"Error Map\" panels)")
  # Explain the true-negative background color.
  legendLines.append(
    "   - Near-white (RGB 240, 240, 240): true-negative background - pixels correctly left as background by both the prediction and the ground truth.")
  # Explain the true-positive foreground color.
  legendLines.append(
    "   - Green (RGB 51, 199, 89): true-positive foreground - predicted foreground where the ground truth is also foreground (correct region).")
  # Explain the false-positive foreground color.
  legendLines.append(
    "   - Red (RGB 230, 41, 54): false-positive foreground - predicted foreground where the ground truth is background (over-segmentation).")
  # Explain the false-negative foreground color.
  legendLines.append(
    "   - Blue (RGB 41, 117, 230): false-negative foreground - ground-truth foreground missed by the prediction (under-segmentation).")
  # Append the empty spacing line.
  legendLines.append("")
  # Append the class-color section banner.
  legendLines.append(
    "2. CLASS COLORS (the color-coded masks, the \"Ground Truth\" / \"Prediction\" panels, and the overlays)")
  # Explain the background color of the color-coded masks.
  legendLines.append(
    "   - Background (label 0): black (RGB 0, 0, 0) in the color-coded masks; the untouched source pixels in the overlays.")
  # Guard the class iteration against an empty class-label list.
  foregroundPairs = list(zip(classLabels, classNames[1:])) if (len(classNames) > 1) else [(label, f"Class{label}") for
                                                                                          label in classLabels]
  # Iterate over every foreground class with its palette color.
  for paletteIdx, (classLabel, className) in enumerate(foregroundPairs):
    # Resolve the palette color of the current class.
    colorRed, colorGreen, colorBlue = palette[paletteIdx % len(palette)]
    # Append the class color line with its exact RGB values.
    legendLines.append(f"   - {className} (label {classLabel}): RGB {colorRed}, {colorGreen}, {colorBlue}.")
  # Explain the overlay blending of the class colors.
  legendLines.append(
    f"   - The overlays (*_Overlay.png and the \"Overlay\" panels) blend every class color at {overlayAlpha:.2f} opacity over the source image.")
  # Append the empty spacing line.
  legendLines.append("")
  # Append the file-naming section banner.
  legendLines.append("3. FILE NAMING OF THE MASK EXPORTS")
  # Explain the color-coded mask naming.
  legendLines.append(
    "   - *_Prediction.png / *_GroundTruth.png: human-readable color-coded RGB masks using the class colors above.")
  # Explain the raw class-index mask naming.
  legendLines.append(
    "   - *_PredictionIndex.png / *_GroundTruthIndex.png: raw class-index maps (0 = background, 1..K = the class labels) for programmatic use; they look near-black in standard image viewers because the class indices are small integers.")
  # Resolve the legend file path of the folder.
  legendPath = Path(outputDir) / "ColorLegend.txt"
  # Write the legend text file next to the exports.
  with open(legendPath, "w", encoding="utf-8") as legendFile:
    # Write every legend line with a trailing newline.
    legendFile.write("\n".join(legendLines) + "\n")
  # Report the exported legend file.
  fprint(f"Color legend saved to {legendPath}")


# Plot the pixel-class histograms of every split of the data pipeline.
def PlotMaskClassHistograms(
  dataLoaders: Dict[str, torch.utils.data.DataLoader],
  classNames: List[str],
  classLabels: List[int],
  outputDir: str = "Results",
) -> None:
  '''
  Plot the foreground pixel-class distribution of every split of the pipeline.

  The histogram reports how many pixels of every class the masks of every split
  carry, the segmentation counterpart of the classification class histogram -
  the class imbalance of the labels is the first thing a segmentation study
  must document.
  '''

  # Initialize the per-split class pixel counts.
  classCounts = {}
  # Initialize the per-split total pixel counts.
  splitTotals = {}
  # Iterate over every split loader of the pipeline.
  for splitName, loader in dataLoaders.items():
    # Initialize the class counter of the current split (indexed by the contiguous class identifiers).
    counts = np.zeros(len(classLabels) + 1, dtype=np.int64)
    # Initialize the total pixel counter of the current split.
    totalPixels = 0
    # Iterate over every batch of the current split.
    for _, masks in loader:
      # Accumulate the per-class pixel counts of the batch (masks carry the contiguous labels).
      for contiguousIdx in range(len(classLabels) + 1):
        # Count the pixels of the current class in the batch masks.
        counts[contiguousIdx] += int((masks.numpy() == contiguousIdx).sum())
      # Accumulate the total pixel count of the batch.
      totalPixels += int(masks.numpy().size)
    # Store the class counts of the current split.
    classCounts[splitName] = counts
    # Store the total pixel count of the current split.
    splitTotals[splitName] = totalPixels
  # Resolve the number of histogram groups.
  numClasses = len(classNames)
  # Return early when the histogram has no class to draw.
  if (numClasses == 0):
    # Exit the histogram helper without a figure.
    return
  # Create the histogram figure.
  plt.figure(figsize=(max(6, numClasses * 0.8), 5))
  # Define the width of the grouped bars.
  barWidth = 0.25
  # Define the base x positions of the class groups.
  r1 = np.arange(numClasses)
  # Initialize the split bar index.
  splitIdx = 0
  # Initialize the bar container list for the count annotations.
  barContainers = []
  # Iterate over every split of the collected counts.
  for splitName, counts in classCounts.items():
    # Compute the shifted x positions of the current split group.
    rPos = [x + splitIdx * barWidth for x in r1]
    # Build the legend label with the split pixel total.
    labelWithCount = f"{splitName} (Pixels={splitTotals.get(splitName, 0)})" if (
      splitTotals.get(splitName, 0) > 0) else f"{splitName} (empty)"
    # Draw the bar group of the current split and keep the container.
    bars = plt.bar(rPos, counts, width=barWidth, edgecolor="grey", label=labelWithCount)
    # Append the bar container to the annotation list.
    barContainers.append(bars)
    # Advance the split bar index.
    splitIdx += 1
  # Set the x-axis ticks to the class-group centers.
  plt.xticks([r + barWidth for r in range(numClasses)], classNames, rotation=45, ha="right")
  # Set the x-axis label of the histogram.
  plt.xlabel("Class", fontsize=12, fontweight="bold")
  # Set the y-axis label of the histogram.
  plt.ylabel("Pixel Count", fontsize=12, fontweight="bold")
  # Set the histogram title.
  plt.title("Mask Class Distribution Across Splits", fontsize=14, fontweight="bold")
  # Add the split legend to the figure.
  plt.legend()
  # Annotate the count above every non-empty bar.
  for bars in barContainers:
    # Iterate over every bar of the current container.
    for bar in bars:
      # Resolve the bar height.
      yVal = bar.get_height()
      # Annotate only the visible bars.
      if (yVal > 0):
        # Write the pixel count above the bar.
        plt.text(bar.get_x() + bar.get_width() / 2.0, yVal, int(yVal), ha="center", va="bottom", fontsize=8)
  # Adjust the figure layout.
  plt.tight_layout()
  # Resolve the output file path of the histogram.
  histogramFilePath = str(Path(outputDir) / "MaskClassHistograms.png")
  # Save the histogram figure.
  plt.savefig(histogramFilePath, dpi=720, bbox_inches="tight")
  # Close the histogram figure.
  plt.close()
  # Report the saved histogram path.
  fprint(f"Mask class histograms saved to {histogramFilePath}")


# Define the background color of the colorized class maps (near-black).
SAMPLE_BACKGROUND_COLOR = np.array([15, 15, 15], dtype=np.float32)

# Define the fixed foreground color palette of the colorized class maps.
SAMPLE_CLASS_PALETTE = [
  np.array([230, 57, 70], dtype=np.float32),  # Red.
  np.array([46, 196, 182], dtype=np.float32),  # Teal.
  np.array([244, 208, 63], dtype=np.float32),  # Yellow.
  np.array([155, 93, 229], dtype=np.float32),  # Purple.
  np.array([61, 84, 63], dtype=np.float32),  # Dark green.
  np.array([137, 207, 240], dtype=np.float32),  # Sky blue.
  np.array([231, 111, 81], dtype=np.float32),  # Orange.
  np.array([29, 53, 87], dtype=np.float32),  # Navy.
]

# Define the row cap of one column group of the dataset sample sheet.
# Sheets with more samples than this cap extend horizontally: the rows are split into balanced
# column groups of at most this many rows placed side by side (10 samples become 5 + 5).
DATASET_SAMPLES_MAX_ROWS = 5


# Colorize one contiguous label map into an RGB class map.
def ColorizeLabelMap(labelMap: np.ndarray) -> np.ndarray:
  '''
  Render one contiguous label map as an RGB image with one fixed color per class.

  The background (label 0) is painted near-black so even the tiniest foreground
  regions stay visible against it; every contiguous class identifier 1..K
  receives its fixed palette color, so the map reads as "what the model is
  asked to segment" at one glance.
  '''

  # Initialize the RGB canvas with the background color.
  canvas = np.ones((labelMap.shape[0], labelMap.shape[1], 3), dtype=np.float32) * SAMPLE_BACKGROUND_COLOR
  # Iterate over every positive contiguous label present in the map.
  for classIdx in np.unique(labelMap):
    # Skip the background label.
    if (classIdx == 0):
      # Continue to the next label.
      continue
    # Resolve the palette color of the current class (cycling on overflow).
    color = SAMPLE_CLASS_PALETTE[(int(classIdx) - 1) % len(SAMPLE_CLASS_PALETTE)]
    # Paint the pixels of the current class with its color.
    canvas[labelMap == classIdx] = color
  # Return the colorized canvas.
  return canvas


# Visualize a configurable number of dataset samples as image/mask/class-map triplets.
def VisualizeDatasetSamples(
  dataPipeline: PyTorchSegmentationDataPipeline,
  outputDir: str = "Results",
  numSamples: int = 10,
  dpi: int = 720,
) -> None:
  '''
  Export the training-data sanity sheet of the pipeline.

  The sheet draws one row per sampled training pair with three aligned panels:
  the input image exactly as the model receives it, the ground-truth mask as
  the training dataset loads it (nearest-neighbor resized, the 0/255 storage
  convention normalized), and the colorized class map after the label lookup
  remap - the exact label tensor the loss and the metrics consume. Reading the
  three panels together catches the classic silent failures (misaligned pairs,
  empty masks, or a remap that erases the foreground) before any training epoch
  is spent.
  '''

  # Skip the export when no sample is requested.
  if ((numSamples is None) or (numSamples <= 0)):
    # Exit the visualizer without a figure.
    return
  # Resolve the training dataset of the pipeline.
  trainDataset = dataPipeline.train.dataset if (dataPipeline.train is not None) else None
  # Fall back to the validation dataset when no training loader exists.
  if (trainDataset is None):
    # Use the validation dataset of the pipeline.
    trainDataset = dataPipeline.val.dataset if (dataPipeline.val is not None) else None
  # Fall back to the testing dataset when no validation loader exists either.
  if (trainDataset is None):
    # Use the testing dataset of the pipeline.
    trainDataset = dataPipeline.test.dataset if (dataPipeline.test is not None) else None
  # Exit the visualizer when no dataset is available at all.
  if ((trainDataset is None) or (len(trainDataset) == 0)):
    # Report the skipped export.
    fprint("Dataset sample sheet skipped: no dataset split available.")
    # Exit the visualizer without a figure.
    return
  # Clamp the requested sample count to the dataset size.
  numSamples = min(int(numSamples), len(trainDataset))
  # Resolve the evenly spaced sample indices over the dataset (sorted for reproducibility).
  sampleIndices = np.unique(np.linspace(0, len(trainDataset) - 1, numSamples, dtype=int)).tolist()
  # Resolve the effective sample count after the spacing collapse.
  numSamples = len(sampleIndices)
  # Resolve the number of horizontal column groups so no group exceeds the row cap.
  numGroups = int(np.ceil(numSamples / DATASET_SAMPLES_MAX_ROWS)) if (numSamples > 0) else 1
  # Resolve the balanced group sizes: the remainder spreads one extra row over the first groups.
  baseGroupSize = numSamples // numGroups
  # Resolve the number of groups that carry one extra row.
  extraRows = numSamples % numGroups
  # Compose the balanced row count of every column group.
  groupRowCounts = [baseGroupSize + (1 if (groupIdx < extraRows) else 0) for groupIdx in range(numGroups)]
  # Resolve the tallest group so the grid reserves a row slot for every group.
  maxGroupRows = max(groupRowCounts) if (groupRowCounts) else 1
  # Create the samples figure with balanced column groups of three panels each.
  figure, axes = plt.subplots(maxGroupRows, 3 * numGroups, figsize=(8.8 * numGroups, 2.9 * maxGroupRows), squeeze=False)
  # Iterate over every column group with its row count.
  for groupIdx, groupRowCount in enumerate(groupRowCounts):
    # Resolve the column offset of the current group in the combined grid.
    groupColumnOffset = groupIdx * 3
    # Slice the sample indices of the current group.
    groupIndices = sampleIndices[sum(groupRowCounts[:groupIdx]):sum(groupRowCounts[:groupIdx]) + groupRowCount]
    # Iterate over every sampled index of the group with its row position.
    for rowIdx, sampleIdx in enumerate(groupIndices):
      # Load the aligned image and mask arrays through the dataset loader (no augmentation).
      imageArray, maskArray = LoadSegmentationPair(
        trainDataset.imageFiles[sampleIdx],
        trainDataset.maskFiles[sampleIdx],
        trainDataset.imageSize,
        trainDataset.inputChannels,
      )
      # Remap the raw mask onto the contiguous label space the model sees.
      if (dataPipeline.labelLut is not None):
        # Remap the in-range raw values and send the out-of-range values to the background.
        contiguousMap = np.where(maskArray < dataPipeline.labelLut.size,
                                 dataPipeline.labelLut[np.minimum(maskArray, dataPipeline.labelLut.size - 1)], 0)
      else:
        # Keep the raw mask as the contiguous label map.
        contiguousMap = maskArray
      # Resolve the display image with three channels.
      displayImage = imageArray if (imageArray.ndim == 3) else np.stack([imageArray] * 3, axis=-1)
      # Draw the input image panel.
      axes[rowIdx][groupColumnOffset].imshow(displayImage)
      # Resolve the display range of the raw mask (auto-scaled so 0/1 and 0/255 both read).
      maskMax = max(int(maskArray.max()), 1)
      # Draw the raw stored mask panel scaled to its own value range.
      axes[rowIdx][groupColumnOffset + 1].imshow(maskArray, cmap="gray", vmin=0, vmax=maskMax)
      # Draw the colorized class map panel.
      axes[rowIdx][groupColumnOffset + 2].imshow(ColorizeLabelMap(contiguousMap) / 255.0)
      # Resolve the sample name for the row label.
      sampleName = Path(trainDataset.imageFiles[sampleIdx]).stem
      # Annotate the row label on the first panel of the group.
      axes[rowIdx][groupColumnOffset].set_ylabel(sampleName, fontsize=8, fontweight="bold", rotation=0, ha="right",
                                                 va="center")
      # Report the split and the raw-to-contiguous label pairs of the row.
      rawLabels = [int(v) for v in np.unique(maskArray)]
      # Resolve the contiguous labels of the row after the remap.
      contiguousLabels = [int(v) for v in np.unique(contiguousMap)]
      # Write the label provenance under the third panel of the group.
      axes[rowIdx][groupColumnOffset + 2].set_xlabel(f"raw {rawLabels} -> contiguous {contiguousLabels}", fontsize=6)
    # Hide the unused panel slots of a group shorter than the tallest group.
    for rowIdx in range(groupRowCount, maxGroupRows):
      # Iterate over the three panel columns of the group.
      for panelIdx in range(3):
        # Hide the unused panel axes completely.
        axes[rowIdx][groupColumnOffset + panelIdx].set_visible(False)
  # Iterate over every column group for the shared column titles.
  for groupIdx in range(numGroups):
    # Resolve the column offset of the current group in the combined grid.
    groupColumnOffset = groupIdx * 3
    # Set the input image column title of the group.
    axes[0][groupColumnOffset].set_title("Input Image", fontsize=10, fontweight="bold")
    # Set the raw mask column title of the group.
    axes[0][groupColumnOffset + 1].set_title("Input Mask", fontsize=10, fontweight="bold")
    # Set the colorized class map column title of the group.
    axes[0][groupColumnOffset + 2].set_title("Colorized Classes (RGB)", fontsize=10, fontweight="bold")
  # Remove every axis tick and frame of the panels.
  for rowAxes in axes:
    # Iterate over every panel of the row.
    for axis in rowAxes:
      # Hide the panel ticks.
      axis.set_xticks([])
      # Hide the panel y ticks.
      axis.set_yticks([])
  # Add the class color legend below the sheet.
  legendHandles = [plt.Line2D([0], [0], marker="s", linestyle="", markersize=8,
                              markerfacecolor=np.array([15, 15, 15]) / 255.0, markeredgecolor="grey")]
  # Initialize the legend label list with the background entry.
  legendLabels = [dataPipeline.classNames[0]]
  # Iterate over every foreground class of the palette.
  for classIdx, className in enumerate(dataPipeline.classNames[1:], start=1):
    # Resolve the palette color of the current class.
    color = SAMPLE_CLASS_PALETTE[(classIdx - 1) % len(SAMPLE_CLASS_PALETTE)] / 255.0
    # Append the legend patch of the current class.
    legendHandles.append(plt.Line2D([0], [0], marker="s", linestyle="", markersize=8,
                                    markerfacecolor=color, markeredgecolor="grey"))
    # Append the class name to the legend labels.
    legendLabels.append(className)
  # Place the legend under the sheet.
  figure.legend(legendHandles, legendLabels, loc="lower center", ncol=min(len(legendLabels), 5), fontsize=8,
                frameon=False)
  # Adjust the figure layout with room for the legend.
  plt.tight_layout(rect=[0, 0.04, 1, 1])
  # Resolve the output file path of the sample sheet.
  samplesFilePath = str(Path(outputDir) / "DatasetSamples.png")
  # Save the sample sheet figure.
  plt.savefig(samplesFilePath, dpi=dpi, bbox_inches="tight")
  # Close the sample sheet figure.
  plt.close()
  # Report the saved sample sheet path.
  fprint(f"Dataset samples sheet saved to {samplesFilePath} ({numSamples} samples)")


# Run the full split evaluation of a trained segmentation model.
def EvaluateSegmentationModel(
  model: torch.nn.Module,
  dataLoader: torch.utils.data.DataLoader,
  outputDir: str = "Results",
  savePlots: bool = True,
  classNames: Optional[List[str]] = None,
  classLabels: Optional[List[int]] = None,
  taskMode: str = "binary",
  numClasses: int = 2,
  prefix: str = "Test",
  device: str = "cuda",
  maxPredictionExports: Optional[int] = 25,
  overlayAlpha: float = 0.45,
  dpi: int = 720,
) -> Dict[str, Any]:
  '''
  Evaluate a trained segmentation model on one split and export every artifact.

  The evaluation streams the split once: it accumulates the per-sample metric
  blocks (Dice, IoU, precision, recall, F1, pixel accuracy, and the guarded
  boundary family), the pixel confusion matrix, the per-class aggregates, and
  the probability summaries, then exports the metrics JSON, the per-sample and
  per-class CSV tables, the confusion-matrix figure and CSV, and the bounded
  prediction exports (predicted masks, overlays, and error maps) - the exact
  artifact contract every analysis phase of the repository consumes.
  '''

  # Report the start of the split evaluation.
  fprint(f"Starting evaluation: prefix={prefix} | outputDir={outputDir}")
  # Resolve the number of label-space entries the confusion matrix tracks.
  # The binary head carries one channel but the label space keeps both entries (background and foreground).
  confusionSize = 2 if (taskMode == "binary") else numClasses
  # Resolve the evaluation output directory of the current prefix.
  evalOutputDir = Path(outputDir) / prefix
  # Create the evaluation output directory.
  evalOutputDir.mkdir(parents=True, exist_ok=True)
  # Resolve the prediction export directory of the split.
  predictionsDir = evalOutputDir / "Predictions"
  # Create the prediction export directory.
  predictionsDir.mkdir(parents=True, exist_ok=True)
  # Write the color legend text file of the prediction export folder.
  WriteColorLegendFile(predictionsDir, list(classNames or []), list(classLabels or []), overlayAlpha)
  # Move the model to the target device and switch it to evaluation mode.
  model = model.to(device)
  # Switch the model to evaluation mode.
  model.eval()
  # Initialize the per-sample record list of the split.
  sampleRecords = []
  # Initialize the pixel confusion matrix accumulator.
  pixelConfusion = np.zeros((confusionSize, confusionSize), dtype=np.int64)
  # Initialize the per-class pixel metric accumulators.
  perClassAccumulator = {classIdx: {"tp": 0, "fp": 0, "fn": 0} for classIdx in range(confusionSize)}
  # Initialize the exported prediction counter.
  exportedCount = 0
  # Initialize the running sample index of the split.
  sampleIndex = 0
  # Disable the gradient computation of the evaluation pass.
  with torch.no_grad():
    # Iterate over the split batches with a progress bar.
    for inputs, masks in tqdm(dataLoader, desc=f"Evaluating {prefix}", leave=False):
      # Move the input batch to the target device.
      inputs = inputs.to(device)
      # Run the forward pass of the segmentation model.
      logits = model(inputs)
      # Convert the logits into the probability and label maps.
      probabilities, labelMaps = ComputePredictionFromLogits(logits, taskMode)
      # Move the ground-truth masks to the numpy device.
      maskNumpy = masks.numpy()
      # Iterate over every sample of the current batch.
      for batchIdx in range(labelMaps.shape[0]):
        # Resolve the predicted label map of the current sample.
        predMap = labelMaps[batchIdx]
        # Resolve the ground-truth label map of the current sample.
        gtMap = maskNumpy[batchIdx]
        # Compute the per-sample metric block of the pair.
        sampleMetrics = ComputeSampleMetrics(predMap, gtMap, classLabels, taskMode)
        # Resolve the sample file name for the artifact exports.
        sampleName = Path(dataLoader.dataset.imageFiles[sampleIndex]).stem
        # Resolve the foreground probability summary of the current sample.
        if (taskMode == "binary"):
          # Take the sigmoid foreground channel of the binary head.
          meanForegroundProb = float(probabilities[batchIdx, 1, :, :].mean())
        else:
          # Compute the mean probability of the predicted class per pixel.
          meanForegroundProb = float(probabilities[batchIdx].max(axis=0).mean())
        # Assemble the per-sample record of the detailed table.
        record = {"Split"                    : prefix, "Index": sampleIndex, "SampleName": sampleName, **sampleMetrics,
                  "MeanForegroundProbability": meanForegroundProb}
        # Append the per-sample record to the split table.
        sampleRecords.append(record)
        # Accumulate the pixel confusion matrix of the sample.
        for gtClass in range(confusionSize):
          # Resolve the ground-truth pixels of the current class.
          gtMask = (gtMap == gtClass)
          # Accumulate the predicted labels of the ground-truth pixels.
          for predClass in range(confusionSize):
            # Accumulate the confusion count of the label pair.
            pixelConfusion[gtClass, predClass] += int((gtMask & (predMap == predClass)).sum())
        # Accumulate the per-class pixel counts of the sample.
        for classIdx in range(confusionSize):
          # Accumulate the true positives of the current class.
          perClassAccumulator[classIdx]["tp"] += int(((predMap == classIdx) & (gtMap == classIdx)).sum())
          # Accumulate the false positives of the current class.
          perClassAccumulator[classIdx]["fp"] += int(((predMap == classIdx) & (gtMap != classIdx)).sum())
          # Accumulate the false negatives of the current class.
          perClassAccumulator[classIdx]["fn"] += int(((predMap != classIdx) & (gtMap == classIdx)).sum())
        # Export the bounded prediction artifacts of the current sample.
        if ((maxPredictionExports is None) or (exportedCount < maxPredictionExports)):
          # Re-load the display image of the current sample at the export size.
          displayImage, _ = LoadSegmentationPair(dataLoader.dataset.imageFiles[sampleIndex],
                                                 dataLoader.dataset.maskFiles[sampleIndex], predMap.shape[0], 3)
          # Save the color-coded predicted mask so the export reads at a glance.
          Image.fromarray((RenderColorCodedMask(predMap, classLabels) * 255.0).astype(np.uint8)).save(
            predictionsDir / f"{sampleName}_Prediction.png")
          # Save the color-coded ground-truth mask with the same palette.
          Image.fromarray((RenderColorCodedMask(gtMap, classLabels) * 255.0).astype(np.uint8)).save(
            predictionsDir / f"{sampleName}_GroundTruth.png")
          # Save the raw predicted label map as the class-index PNG for programmatic use.
          Image.fromarray(predMap.astype(np.uint8)).save(predictionsDir / f"{sampleName}_PredictionIndex.png")
          # Save the raw ground-truth label map as the class-index PNG for programmatic use.
          Image.fromarray(gtMap.astype(np.uint8)).save(predictionsDir / f"{sampleName}_GroundTruthIndex.png")
          # Render and save the color-coded overlay of the predicted map.
          overlayArray = RenderSegmentationOverlay(displayImage, predMap, classLabels, overlayAlpha)
          # Convert the overlay to the eight-bit image and save it.
          Image.fromarray((overlayArray * 255.0).astype(np.uint8)).save(predictionsDir / f"{sampleName}_Overlay.png")
          # Render and save the color-coded error map of the pair.
          errorArray = RenderErrorMap(predMap, gtMap, classLabels)
          # Convert the error map to the eight-bit image and save it.
          Image.fromarray((errorArray * 255.0).astype(np.uint8)).save(predictionsDir / f"{sampleName}_ErrorMap.png")
          # Advance the exported prediction counter.
          exportedCount += 1
        # Advance the running sample index of the split.
        sampleIndex += 1
  # Compute the pixel-level performance metrics through the HMB helper.
  pixelMetrics = CalculatePerformanceMetrics(pixelConfusion, addWeightedAverage=True, addPerClass=True)
  # Replace the helper's string-encoded aggregate counters with the exact per-class lists.
  # The HMB helper returns the four aggregate counters through str() in every task mode.
  # The counters are therefore recomputed locally from the accumulated per-class counts.
  # This keeps the exported JSON free of stringified arrays under every task mode.
  totalPixelCount = float(pixelConfusion.sum())
  # Overwrite the true-positive list with the exact per-class counts.
  pixelMetrics["TP"] = [float(perClassAccumulator[classIdx]["tp"]) for classIdx in range(confusionSize)]
  # Overwrite the false-positive list with the exact per-class counts.
  pixelMetrics["FP"] = [float(perClassAccumulator[classIdx]["fp"]) for classIdx in range(confusionSize)]
  # Overwrite the false-negative list with the exact per-class counts.
  pixelMetrics["FN"] = [float(perClassAccumulator[classIdx]["fn"]) for classIdx in range(confusionSize)]
  # Overwrite the true-negative list with the exact per-class counts.
  pixelMetrics["TN"] = [float(
    totalPixelCount - perClassAccumulator[classIdx]["tp"] - perClassAccumulator[classIdx]["fp"] -
    perClassAccumulator[classIdx]["fn"]) for classIdx in range(confusionSize)]
  # Initialize the split-level metrics dictionary.
  metrics = {**pixelMetrics}
  # Compute the split-level statistics of the per-sample Dice.
  diceValues = np.array([record["Dice"] for record in sampleRecords], dtype=np.float64)
  # Compute the split-level statistics of the per-sample IoU.
  iouValues = np.array([record["IoU"] for record in sampleRecords], dtype=np.float64)
  # Store the mean per-sample Dice.
  metrics["MeanDice"] = float(np.mean(diceValues)) if (diceValues.size > 0) else 0.0
  # Store the standard deviation of the per-sample Dice.
  metrics["StdDice"] = float(np.std(diceValues)) if (diceValues.size > 0) else 0.0
  # Store the median per-sample Dice.
  metrics["MedianDice"] = float(np.median(diceValues)) if (diceValues.size > 0) else 0.0
  # Store the mean per-sample IoU.
  metrics["MeanIoU"] = float(np.mean(iouValues)) if (iouValues.size > 0) else 0.0
  # Store the standard deviation of the per-sample IoU.
  metrics["StdIoU"] = float(np.std(iouValues)) if (iouValues.size > 0) else 0.0
  # Store the median per-sample IoU.
  metrics["MedianIoU"] = float(np.median(iouValues)) if (iouValues.size > 0) else 0.0
  # Compute the per-class pixel-level metric table.
  perClassMetrics = {}
  # Iterate over every class of the confusion matrix.
  for classIdx in range(confusionSize):
    # Resolve the accumulators of the current class.
    tp = perClassAccumulator[classIdx]["tp"]
    # Resolve the false positives of the current class.
    fp = perClassAccumulator[classIdx]["fp"]
    # Resolve the false negatives of the current class.
    fn = perClassAccumulator[classIdx]["fn"]
    # Compute the pixel Dice of the current class.
    classDice = (2 * tp / (2 * tp + fp + fn)) if ((2 * tp + fp + fn) > 0) else 1.0
    # Compute the pixel IoU of the current class.
    classIou = (tp / (tp + fp + fn)) if ((tp + fp + fn) > 0) else 1.0
    # Store the per-class metric block under the class name.
    perClassMetrics[classNames[classIdx]] = {"Dice": round(float(classDice), 6), "IoU": round(float(classIou), 6),
                                             "TP"  : int(tp), "FP": int(fp), "FN": int(fn)}
  # Store the per-class table in the split metrics.
  metrics["PerClassMetrics"] = perClassMetrics
  # Store the class names of the split evaluation.
  metrics["ClassNames"] = list(classNames)
  # Store the class labels of the split evaluation.
  metrics["ClassLabels"] = list(classLabels)
  # Store the segmentation task mode.
  metrics["TaskMode"] = taskMode
  # Store the number of model output channels.
  metrics["NumClasses"] = int(numClasses)
  # Store the pixel confusion matrix.
  metrics["PixelConfusionMatrix"] = pixelConfusion.tolist()
  # Store the sample count of the split.
  metrics["NumSamples"] = int(len(sampleRecords))
  # Compute the mean of the guarded boundary metrics across the samples.
  for boundaryKey in ["BoundaryF1", "Hausdorff95", "SurfaceDice", "AverageSurfaceDistance"]:
    # Collect the finite values of the current boundary metric.
    finiteValues = [record[boundaryKey] for record in sampleRecords if
                    (np.isfinite(record.get(boundaryKey, float("nan"))))]
    # Store the mean of the finite boundary values.
    metrics[f"Mean{boundaryKey}"] = float(np.mean(finiteValues)) if (len(finiteValues) > 0) else float("nan")
  # Save the split metrics JSON with the numpy-safe encoder.
  with open(evalOutputDir / f"{prefix}EvaluationMetrics.json", "w") as jsonFile:
    # Dump the metrics dictionary into the JSON file.
    json.dump(metrics, jsonFile, indent=4, cls=NumpyEncoder)
  # Save the per-sample detailed predictions CSV.
  with open(evalOutputDir / f"{prefix}DetailedPredictions.csv", "w", newline="") as csvFile:
    # Create the CSV writer of the detailed table.
    csvWriter = csv.writer(csvFile)
    # Collect the header fields of the detailed table.
    headerFields = ["Split", "Index", "SampleName", "Dice", "IoU", "Precision", "Recall", "F1", "PixelAccuracy",
                    "OverallPixelAccuracy", "BoundaryF1", "Hausdorff", "Hausdorff95", "AverageSurfaceDistance",
                    "SurfaceDice", "MeanForegroundProbability"]
    # Write the header row of the detailed table.
    csvWriter.writerow(headerFields)
    # Iterate over every per-sample record of the split.
    for record in sampleRecords:
      # Write the record row aligned with the header fields.
      csvWriter.writerow([record.get(field, "") for field in headerFields])
  # Save the per-class pixel metrics CSV.
  with open(evalOutputDir / f"{prefix}PerClassMetrics.csv", "w", newline="") as csvFile:
    # Create the CSV writer of the per-class table.
    csvWriter = csv.writer(csvFile)
    # Write the header row of the per-class table.
    csvWriter.writerow(["ClassName", "Dice", "IoU", "TP", "FP", "FN"])
    # Iterate over every class of the per-class table.
    for className, classBlock in perClassMetrics.items():
      # Write the metric row of the current class.
      csvWriter.writerow(
        [className, classBlock["Dice"], classBlock["IoU"], classBlock["TP"], classBlock["FP"], classBlock["FN"]])
  # Save the pixel confusion matrix CSV with the class-name headers.
  with open(evalOutputDir / f"{prefix}CM.csv", "w", newline="") as csvFile:
    # Create the CSV writer of the confusion matrix.
    csvWriter = csv.writer(csvFile)
    # Write the header row with the class-name columns.
    csvWriter.writerow([""] + list(classNames))
    # Iterate over the confusion-matrix rows.
    for rowIdx, className in enumerate(classNames):
      # Write the matrix row with its class-name row header.
      csvWriter.writerow([className] + pixelConfusion[rowIdx].tolist())
  # Save the pixel confusion matrix figure when plots are requested.
  if (savePlots):
    # Resolve the figure file path of the confusion matrix.
    cmFilePath = str(evalOutputDir / f"{prefix}CM.png")
    # Plot the confusion matrix through the HMB helper.
    PlotConfusionMatrix(
      cm=pixelConfusion,
      classes=list(classNames),
      normalize=False,
      title=f"{prefix} Pixel Confusion Matrix",
      display=False,
      save=True,
      fileName=cmFilePath,
      fontSize=12,
      annotate=True,
      figSize=(8, 6),
      colorbar=True,
      returnFig=False,
      dpi=dpi,
    )
    # Report the saved confusion matrix.
    fprint(f"Pixel confusion matrix saved to {cmFilePath}")
  # Return the split-level metrics dictionary.
  return metrics


# Compute the batch Dice score of the predicted and ground-truth label maps.
def ComputeBatchDice(predMaps: np.ndarray, gtMaps: np.ndarray, classLabels: Optional[List[int]] = None) -> float:
  '''
  Compute the foreground-union Dice score of one batch of label maps.

  The helper drives the training-time validation metric: the maps are binarized
  to the foreground union of the known classes and scored with the HMB overlap
  table, the exact convention the per-sample metric block and the reported
  evaluation use, so the checkpoint selection metric matches the final numbers.
  '''

  # Resolve the positive label list: the known classes when provided, the present positive labels otherwise.
  positiveLabels = list(classLabels) if (classLabels is not None) else sorted(
    {label for label in (set(np.unique(predMaps).tolist()) | set(np.unique(gtMaps).tolist())) if (label > 0)})
  # Binarize the predictions to the foreground union.
  predUnion = np.isin(predMaps, positiveLabels).astype(np.uint8)
  # Binarize the ground truth to the same foreground union.
  gtUnion = np.isin(gtMaps, positiveLabels).astype(np.uint8)
  # Compute the union overlap table of the batch.
  table = ComputeSegmentationMetricsTable(predUnion, gtUnion, metrics=("dice",))
  # Return the batch Dice of the foreground union.
  return float(table["dice"])


# Create, train, and checkpoint one segmentation model of the experiment grid.
def CreateFitSegmentationModel(
  trainLoader: torch.utils.data.DataLoader,
  valLoader: torch.utils.data.DataLoader,
  modelName: str,
  numClasses: int,
  taskMode: str,
  numEpochs: int,
  learningRate: float,
  device: str,
  outputDir: str,
  patience: int,
  imageSize: int,
  classLabels: Optional[List[int]] = None,
  optimizerName: str = "AdamW",
  weightDecay: float = 0.0001,
  lossFunction: str = "Dice",
  schedulerName: str = "None",
  inputChannels: int = 3,
  baseChannels: int = 64,
  depth: int = 4,
  upMode: str = "transpose",
  norm: str = "batch",
  dropout: float = 0.0,
  useAmp: bool = False,
  accumulationSteps: int = 1,
  useEma: bool = False,
  maxGradNorm: Optional[float] = None,
  saveEvery: Optional[int] = None,
  resumeFromCheckpoint: bool = False,
  judgeBy: str = "val_dice",
  posWeightConfig: Any = "Auto",
  foregroundFraction: float = 0.5,
  progress: Optional[Dict[str, Any]] = None,
) -> Tuple[torch.nn.Module, Dict[str, List[float]], Dict[str, Any]]:
  '''
  Build, train, and checkpoint one segmentation model of the experiment grid.

  The engine wires the HMB training utilities (the optimizer and scheduler
  factories, the EMA, the early stopping, and the checkpoint saver) around a
  compact AMP-ready training loop, tracks the loss and Dice history of the
  train and validation splits, saves the best checkpoint under the JudgeBy
  criterion, and returns the trained model, the history, and the run configs.
  '''

  # Report the start of the model fitting.
  fprint(f"Building and training model: {modelName} | Loss: {lossFunction} | Optimizer: {optimizerName}")
  # Build the segmentation model through the HMB factory.
  model = BuildSegmentationModel(modelName, inputChannels, numClasses, baseChannels, depth, upMode, norm, dropout)
  # Move the model to the target device.
  model = model.to(device)
  # Create the optimizer through the HMB factory.
  optimizer = GetOptimizer(model, optimizerType=optimizerName, learningRate=learningRate, weightDecay=weightDecay)
  # Resolve the loss module for the resolved task mode with the resolved positive-class weight.
  criterion = BuildSegmentationLoss(lossFunction, numClasses, taskMode,
                                    posWeight=ResolveBinaryPosWeight(posWeightConfig, foregroundFraction))
  # Report the parameter count of the model.
  fprint(f"Model parameters: {sum(p.numel() for p in model.parameters() if (p.requires_grad)):,}")
  # Resolve the training device type for the AMP context.
  deviceType = "cuda" if (str(device).startswith("cuda")) else "cpu"
  # Create the gradient scaler only for the CUDA AMP path.
  scaler = torch.amp.GradScaler(enabled=(useAmp and deviceType == "cuda"))
  # Create the EMA tracker when requested.
  emaTracker = ExponentialMovingAverage(model, decay=0.999) if (useEma) else None
  # Create the early stopping callback on the same judge criterion as the checkpoint selection.
  # The unified criterion keeps the saved best checkpoint and the stopping decision consistent: the previous
  # wiring judged checkpoints by val_loss but stopped by val_dice, so noise-level Dice changes reset the
  # counter while the checkpoint tracked the loss, burning the whole epoch budget on a collapsed plateau.
  earlyStopper = EarlyStopping(patience=max(1, patience), mode="max", verbose=True, minDelta=1e-5)
  # Resolve the best-checkpoint file path of the experiment.
  checkpointPath = str(Path(outputDir) / "BestModelCheckpoint.pth")
  # Resolve the last-checkpoint file path of the experiment.
  lastCheckpointPath = str(Path(outputDir) / "LastCheckpoint.pth.tar")
  # Initialize the training history dictionary.
  history = {"train_loss"   : [], "val_loss": [], "train_dice": [], "val_dice": [], "train_iou": [], "val_iou": [],
             "learning_rate": []}
  # Initialize the best judge score of the checkpoint selection.
  bestScore = -float("inf")
  # Initialize the starting epoch of the training loop.
  startEpoch = 0
  # Resume the training when a last checkpoint exists and resuming is requested.
  if (resumeFromCheckpoint and Path(lastCheckpointPath).exists()):
    # Load the checkpoint payload from the last checkpoint file.
    payload = torch.load(lastCheckpointPath, map_location=device, weights_only=False)
    # Restore the model weights from the payload.
    model.load_state_dict(payload["state_dict"])
    # Restore the optimizer state from the payload.
    optimizer.load_state_dict(payload["optimizer"])
    # Restore the starting epoch from the payload.
    startEpoch = int(payload.get("epoch", 0)) + 1
    # Restore the tracked history from the payload.
    history = payload.get("history", history)
    # Restore the best judge score from the payload.
    bestScore = float(payload.get("bestScore", -float("inf")))
    # Report the resumed epoch.
    fprint(f"Resumed training from {lastCheckpointPath} at epoch {startEpoch}.")
  # Create the learning-rate scheduler through the HMB factory when requested.
  scheduler = None
  # Check whether a scheduler was configured.
  if (str(schedulerName).lower() not in ("none", "", "null")):
    # Create the scheduler with the HMB factory.
    scheduler = GetScheduler(schedulerName, optimizer)
  # Initialize the epoch loop over the configured range.
  for epoch in range(startEpoch, numEpochs):
    # Switch the model to training mode.
    model.train()
    # Initialize the running training loss of the epoch.
    runningLoss = 0.0
    # Initialize the running training sample count of the epoch.
    runningSamples = 0
    # Initialize the batch Dice accumulator of the epoch.
    trainDiceValues = []
    # Initialize the batch IoU accumulator of the epoch.
    trainIouValues = []
    # Zero the gradients before the accumulation loop.
    optimizer.zero_grad()
    # Iterate over the training batches with a progress bar.
    trainBar = tqdm(trainLoader, desc=f"Epoch {epoch + 1}/{numEpochs} [Train]", leave=False)
    # Loop over every training batch of the epoch.
    for batchIdx, (inputs, masks) in enumerate(trainBar):
      # Move the input batch to the target device.
      inputs = inputs.to(device)
      # Move the ground-truth masks to the target device.
      masks = masks.to(device)
      # Run the forward pass under the AMP context when enabled.
      with torch.amp.autocast(device_type=deviceType, enabled=useAmp):
        # Compute the segmentation logits of the batch.
        logits = model(inputs)
        # Compute the training loss of the batch.
        loss = criterion(logits, masks)
        # Scale the loss for the accumulated backward pass.
        scaledLoss = loss / max(1, accumulationSteps)
      # Backpropagate the scaled loss through the scaler.
      scaler.scale(scaledLoss).backward()
      # Accumulate the batch loss into the running epoch loss.
      runningLoss += float(loss.item()) * inputs.size(0)
      # Accumulate the sample count of the batch.
      runningSamples += inputs.size(0)
      # Convert the logits into the label maps for the batch metrics.
      _, labelMaps = ComputePredictionFromLogits(logits.detach(), taskMode)
      # Compute the batch Dice for the live progress metric.
      batchDice = ComputeBatchDice(labelMaps, masks.detach().cpu().numpy(), classLabels)
      # Accumulate the batch Dice of the epoch.
      trainDiceValues.append(batchDice)
      # Compute the batch IoU from the Dice relation (IoU = Dice / (2 - Dice)).
      trainIouValues.append(batchDice / max(2.0 - batchDice, 1e-10))
      # Update the progress bar with the live loss and Dice.
      trainBar.set_postfix(loss=f"{loss.item():.4f}", dice=f"{batchDice:.4f}")
      # Perform the optimizer step when the accumulation window closes.
      if (((batchIdx + 1) % accumulationSteps) == 0) or ((batchIdx + 1) == len(trainLoader)):
        # Unscale the gradients when gradient clipping is requested.
        if (maxGradNorm is not None):
          # Unscale the gradients before the clipping step.
          scaler.unscale_(optimizer)
          # Clip the gradient norm to the configured maximum.
          torch.nn.utils.clip_grad_norm_(model.parameters(), maxGradNorm)
        # Perform the scaled optimizer step.
        scaler.step(optimizer)
        # Update the gradient scaler state.
        scaler.update()
        # Zero the gradients for the next accumulation window.
        optimizer.zero_grad()
        # Update the EMA tracker after every optimizer step.
        if (emaTracker is not None):
          # Update the EMA shadow weights from the live model.
          emaTracker.update(model)
    # Compute the epoch mean training loss.
    trainLoss = runningLoss / max(1, runningSamples)
    # Compute the epoch mean training Dice.
    trainDice = float(np.mean(trainDiceValues)) if (trainDiceValues) else 0.0
    # Compute the epoch mean training IoU.
    trainIou = float(np.mean(trainIouValues)) if (trainIouValues) else 0.0
    # Switch the model to evaluation mode for the validation pass.
    model.eval()
    # Initialize the running validation loss of the epoch.
    valLoss = 0.0
    # Initialize the running validation sample count of the epoch.
    valSamples = 0
    # Initialize the validation Dice accumulator of the epoch.
    valDiceValues = []
    # Initialize the validation IoU accumulator of the epoch.
    valIouValues = []
    # Disable the gradient computation of the validation pass.
    with torch.no_grad():
      # Iterate over the validation batches with a progress bar.
      for inputs, masks in tqdm(valLoader, desc=f"Epoch {epoch + 1}/{numEpochs} [Val]", leave=False):
        # Move the input batch to the target device.
        inputs = inputs.to(device)
        # Move the ground-truth masks to the target device.
        masks = masks.to(device)
        # Run the forward pass under the AMP context when enabled.
        with torch.amp.autocast(device_type=deviceType, enabled=useAmp):
          # Compute the segmentation logits of the batch.
          logits = model(inputs)
          # Compute the validation loss of the batch.
          loss = criterion(logits, masks)
        # Accumulate the batch loss into the running validation loss.
        valLoss += float(loss.item()) * inputs.size(0)
        # Accumulate the sample count of the batch.
        valSamples += inputs.size(0)
        # Convert the logits into the label maps for the batch metrics.
        _, labelMaps = ComputePredictionFromLogits(logits, taskMode)
        # Compute the batch Dice of the validation batch.
        batchDice = ComputeBatchDice(labelMaps, masks.detach().cpu().numpy(), classLabels)
        # Accumulate the batch Dice of the epoch.
        valDiceValues.append(batchDice)
        # Compute the batch IoU from the Dice relation.
        valIouValues.append(batchDice / max(2.0 - batchDice, 1e-10))
    # Compute the epoch mean validation loss.
    valLoss = valLoss / max(1, valSamples)
    # Compute the epoch mean validation Dice.
    valDice = float(np.mean(valDiceValues)) if (valDiceValues) else 0.0
    # Compute the epoch mean validation IoU.
    valIou = float(np.mean(valIouValues)) if (valIouValues) else 0.0
    # Append the epoch metrics to the history dictionary.
    history["train_loss"].append(trainLoss)
    # Append the validation loss.
    history["val_loss"].append(valLoss)
    # Append the training Dice.
    history["train_dice"].append(trainDice)
    # Append the validation Dice.
    history["val_dice"].append(valDice)
    # Append the training IoU.
    history["train_iou"].append(trainIou)
    # Append the validation IoU.
    history["val_iou"].append(valIou)
    # Append the current learning rate of the optimizer.
    history["learning_rate"].append(float(optimizer.param_groups[0]["lr"]))
    # Report the epoch summary line.
    fprint(
      f"Epoch {epoch + 1}/{numEpochs} | Train Loss: {trainLoss:.4f} | Val Loss: {valLoss:.4f} | Train Dice: {trainDice:.4f} | Val Dice: {valDice:.4f}")
    # Step the plateau scheduler on the validation loss when configured.
    if (scheduler is not None):
      # Resolve the scheduler step metric for the plateau family.
      if (hasattr(scheduler, "mode")):
        # Step the plateau scheduler on the validation loss.
        scheduler.step(valLoss)
      else:
        # Step the epoch scheduler normally.
        scheduler.step()
    # Resolve the judge score of the checkpoint selection.
    if (judgeBy == "val_loss"):
      # Judge by the negative validation loss so larger is better.
      judgeScore = -valLoss
    elif (judgeBy == "both"):
      # Judge by the sum of the validation Dice and the negative normalized loss.
      judgeScore = valDice - valLoss
    else:
      # Judge by the validation Dice by default.
      judgeScore = valDice
    # Save the best checkpoint when the judge score improves.
    if (judgeScore > bestScore):
      # Update the best judge score.
      bestScore = judgeScore
      # Select the weights to checkpoint (the EMA shadow weights when tracked).
      weightsToSave = emaTracker.module if (emaTracker is not None) else model
      # Save the best model state through the HMB saver.
      SaveModel(weightsToSave, filename=checkpointPath)
      # Report the saved best checkpoint.
      fprint(f"Best model checkpoint saved to {checkpointPath} (judge score: {judgeScore:.4f}).")
    # Save the periodic checkpoint when the SaveEvery window closes.
    if ((saveEvery is not None) and (((epoch + 1) % int(saveEvery)) == 0)):
      # Assemble the resumable checkpoint payload.
      payload = {"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                 "history"   : history, "bestScore": bestScore}
      # Save the resumable checkpoint payload.
      torch.save(payload, lastCheckpointPath)
      # Report the saved periodic checkpoint.
      fprint(f"Periodic checkpoint saved to {lastCheckpointPath}.")
    # Evaluate the early stopping criterion on the same unified judge score.
    if (earlyStopper(judgeScore)):
      # Report the triggered early stopping.
      fprint(f"Early stopping triggered at epoch {epoch + 1}.")
      # Break the training epoch loop.
      break
  # Save the final resumable checkpoint at the end of the training.
  payload = {"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
             "epoch"     : (startEpoch + len(history["train_loss"]) - 1), "history": history, "bestScore": bestScore}
  # Save the final resumable checkpoint payload.
  torch.save(payload, lastCheckpointPath)
  # Assemble the run configuration dictionary of the experiment.
  configs = {
    "ModelCheckpointPath": checkpointPath,
    "LastCheckpointPath" : lastCheckpointPath,
    "ModelName"          : modelName,
    "TaskMode"           : taskMode,
    "NumClasses"         : numClasses,
    "ImageSize"          : imageSize,
    "OptimizerName"      : optimizerName,
    "LossFunction"       : lossFunction,
    "LearningRate"       : learningRate,
    "NumEpochs"          : numEpochs,
    "JudgeBy"            : judgeBy,
    "PosWeightConfig"    : posWeightConfig,
    "ForegroundFraction" : float(foregroundFraction),
  }
  # Return the trained model, the history, and the run configs.
  return model, history, configs


# Run the complete training and evaluation pipeline of one experiment.
def RunCompletePipeline(
  dataDir: str,
  outputDir: str,
  modelName: str,
  numEpochs: int = 500,
  batchSize: int = 16,
  imageSize: int = 256,
  learningRate: float = 0.0001,
  devicePref: str = "auto",
  patience: int = 25,
  optimizerName: str = "AdamW",
  weightDecay: float = 0.0001,
  lossFunction: str = "Dice",
  schedulerName: str = "None",
  inputChannels: int = 3,
  baseChannels: int = 64,
  depth: int = 4,
  upMode: str = "transpose",
  norm: str = "batch",
  dropout: float = 0.0,
  useAmp: bool = False,
  accumulationSteps: int = 1,
  useEma: bool = False,
  useAugmentation: bool = True,
  geometricProbability: float = 0.5,
  photometricProbability: float = 0.3,
  maxGradNorm: Optional[float] = None,
  saveEvery: Optional[int] = None,
  resumeFromCheckpoint: bool = False,
  judgeBy: str = "val_dice",
  posWeight: Any = "Auto",
  maxPredictionExports: Optional[int] = 25,
  overlayAlpha: float = 0.45,
  numDatasetSamples: int = 10,
  numClasses: Optional[int] = None,
  numWorkers: int = 2,
  splitRatio: Optional[tuple] = (0.8, 0.1, 0.1),
  splitSeed: int = 1337,
  dpi: int = 720,
) -> Dict[str, Any]:
  # Report the pipeline initialization banner.
  fprint("Starting Advanced Vision Architecture Segmentation and Analysis Pipeline")
  # Resolve the computation device from the preference.
  if (devicePref == "auto"):
    # Use CUDA when available and fall back to the CPU.
    device = "cuda" if (torch.cuda.is_available()) else "cpu"
  else:
    # Use the explicitly configured device.
    device = devicePref
  # Report the resolved computation device.
  fprint(f"Using device: {device}")
  # Report the dataset root directory.
  fprint(f"Data Directory: {dataDir}")
  # Report the experiment output directory.
  fprint(f"Output Directory: {outputDir}")
  # Create the experiment output directory structure.
  Path(outputDir).mkdir(parents=True, exist_ok=True)
  # Validate that the image size is divisible by the encoder downsampling factor.
  if ((imageSize % MODEL_DIVISIBILITY) != 0):
    # Raise an explicit error for the incompatible image size.
    raise ValueError(
      f"ImageSize must be divisible by {MODEL_DIVISIBILITY} for the U-Net family encoders (got {imageSize}).")
  # Instantiate the unified segmentation data pipeline.
  pipeline = PyTorchSegmentationDataPipeline(
    dataDir=dataDir,
    batchSize=batchSize,
    imageSize=imageSize,
    inputChannels=inputChannels,
    numClasses=numClasses,
    useAugmentation=useAugmentation,
    geometricProbability=geometricProbability,
    photometricProbability=photometricProbability,
    numWorkers=numWorkers,
    splitRatio=splitRatio,
    splitSeed=splitSeed,
  )
  # Collect the available split loaders into the histogram dictionary.
  availableLoaders = {}
  # Register the training loader when it exists.
  if (pipeline.train is not None):
    # Add the training loader to the dictionary.
    availableLoaders["Train"] = pipeline.train
  # Register the validation loader or fall back to the testing loader.
  if (pipeline.val is not None):
    # Add the validation loader to the dictionary.
    availableLoaders["Val"] = pipeline.val
  else:
    # Report the missing validation loader.
    fprint("Warning: Validation loader not found. Using the testing loader for validation.")
    # Alias the testing loader as the validation loader.
    pipeline.val = pipeline.test
    # Add the aliased loader to the dictionary.
    availableLoaders["Val"] = pipeline.val
  # Register the testing loader when it exists.
  if (pipeline.test is not None):
    # Add the testing loader to the dictionary.
    availableLoaders["Test"] = pipeline.test
  else:
    # Report the missing testing loader and alias the validation loader.
    fprint("Warning: Test loader not found. Using the validation loader for testing.")
    # Alias the validation loader as the testing loader.
    pipeline.test = pipeline.val
    # Add the aliased loader to the dictionary.
    availableLoaders["Test"] = pipeline.test
  # Plot the pixel-class histograms of every split.
  PlotMaskClassHistograms(
    dataLoaders=availableLoaders,
    classNames=pipeline.classNames,
    classLabels=pipeline.classLabels,
    outputDir=outputDir,
  )
  # Export the image/mask/class-map sample sheet of the training data.
  VisualizeDatasetSamples(
    dataPipeline=pipeline,
    outputDir=outputDir,
    numSamples=numDatasetSamples,
    dpi=dpi,
  )
  # Train the segmentation model of the current experiment.
  trainedModel, history, configs = CreateFitSegmentationModel(
    trainLoader=pipeline.train,
    valLoader=pipeline.val,
    modelName=modelName,
    numClasses=pipeline.numClasses,
    taskMode=pipeline.taskMode,
    classLabels=pipeline.classLabels,
    numEpochs=numEpochs,
    learningRate=learningRate,
    device=device,
    outputDir=outputDir,
    patience=patience,
    imageSize=imageSize,
    optimizerName=optimizerName,
    weightDecay=weightDecay,
    lossFunction=lossFunction,
    schedulerName=schedulerName,
    inputChannels=inputChannels,
    baseChannels=baseChannels,
    depth=depth,
    upMode=upMode,
    norm=norm,
    dropout=dropout,
    useAmp=useAmp,
    accumulationSteps=accumulationSteps,
    useEma=useEma,
    maxGradNorm=maxGradNorm,
    saveEvery=saveEvery,
    resumeFromCheckpoint=resumeFromCheckpoint,
    judgeBy=judgeBy,
    posWeightConfig=posWeight,
    foregroundFraction=pipeline.foregroundFraction,
  )
  # Report the completed training and the best checkpoint path.
  fprint(f"Training complete. Best model saved to {configs['ModelCheckpointPath']}")
  # Save the training history JSON next to the checkpoint.
  with open(Path(outputDir) / "TrainingHistory.json", "w") as historyFile:
    # Dump the history dictionary into the JSON file.
    json.dump(history, historyFile, indent=4, cls=NumpyEncoder)
  # Plot and save the training history figures through the HMB plotter.
  HistoryPlotter(
    history=history,
    title="Training History",
    metrics=("loss",),
    xLabel="Epochs",
    fontSize=14,
    save=True,
    savePath=str(Path(outputDir) / "TrainingHistory.pdf"),
    dpi=dpi,
    display=False,
    figSize=(14, 5),
    returnFig=False,
    smooth=True,
  )
  # Plot the Dice and IoU curves of the training history.
  HistoryPlotter(
    history=history,
    title="Segmentation Metric History",
    metrics=("dice",),
    xLabel="Epochs",
    fontSize=14,
    save=True,
    savePath=str(Path(outputDir) / "TrainingHistoryDice.pdf"),
    dpi=dpi,
    display=False,
    figSize=(14, 5),
    returnFig=False,
    smooth=True,
  )
  # Reload the best checkpoint into the trained model for the split evaluations.
  trainedModel = LoadModel(trainedModel, filename=configs["ModelCheckpointPath"], device=device)
  # Evaluate the reloaded model on every available split.
  for loader, prefix in zip([pipeline.test, pipeline.val, pipeline.train], ["Test", "Val", "Train"]):
    # Skip the unavailable loader slots.
    if (loader is not None):
      # Run the split evaluation with the full artifact exports.
      EvaluateSegmentationModel(
        model=trainedModel,
        dataLoader=loader,
        outputDir=outputDir,
        savePlots=True,
        classNames=pipeline.classNames,
        classLabels=pipeline.classLabels,
        taskMode=pipeline.taskMode,
        numClasses=pipeline.numClasses,
        prefix=prefix,
        device=device,
        maxPredictionExports=maxPredictionExports,
        overlayAlpha=overlayAlpha,
        dpi=dpi,
      )
  # Report the completion of the experiment pipeline.
  fprint(f"Pipeline Complete | Results saved to {outputDir}")
  # Shut down the data pipeline workers.
  pipeline.Shutdown()
  # Return the run configuration dictionary.
  return configs


# Execute the experiment grid of the segmentation pipeline from the configuration.
if (__name__ == "__main__"):
  # Apply the publication-quality matplotlib defaults.
  UpdateMatplotlibSettings()

  # Initialize the argument parser for the command-line interface.
  parser = argparse.ArgumentParser(description="U-Net Family Image Segmentation")
  # Add the configuration file argument of the pipeline.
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
  # Extract the batch size of the experiment grid.
  batchSize = config.get("BatchSize", 16)
  # Extract the model names of the experiment grid.
  modelNames = config.get("ModelName", "UNet")
  # Extract the trial seeds of the experiment grid.
  seeds = config.get("Seeds", [42])
  # Extract the optimizers of the experiment grid.
  optimizers = config.get("Optimizer", "AdamW")
  # Extract the loss functions of the experiment grid.
  lossFunctions = config.get("LossFunction", "Dice")
  # Extract the dataset split settings of the optional section.
  dataSplitConfig = config.get("DataSplit", {}) or {}
  # Extract the split ratio tuple from the split section.
  splitRatio = tuple(dataSplitConfig.get("Ratio", [0.8, 0.1, 0.1]))
  # Extract the split seed from the split section.
  splitSeed = int(dataSplitConfig.get("Seed", 1337))
  # Normalize the grid lists to the list form.
  if (isinstance(modelNames, str)):
    # Convert a single model name to the list form.
    modelNames = [modelNames]
  # Normalize the optimizers to the list form.
  if (isinstance(optimizers, str)):
    # Convert a single optimizer to the list form.
    optimizers = [optimizers]
  # Normalize the loss functions to the list form.
  if (isinstance(lossFunctions, str)):
    # Convert a single loss to the list form.
    lossFunctions = [lossFunctions]
  # Normalize the seeds to the list form.
  if (isinstance(seeds, int)):
    # Convert a single seed to the list form.
    seeds = [seeds]
  # Validate every configured model name against the architecture registry.
  for modelName in modelNames:
    # Resolve the model name and raise on any unsupported architecture.
    ResolveModelName(modelName)
  # Iterate over every model of the experiment grid.
  for modelName in modelNames:
    # Iterate over every optimizer of the experiment grid.
    for optimizerName in optimizers:
      # Iterate over every loss function of the experiment grid.
      for lossFunction in lossFunctions:
        # Iterate over every trial seed of the experiment grid.
        for seed in seeds:
          # Seed every random generator for the complete reproducibility of the trial.
          SeedEverything(seed)
          # Empty the CUDA cache before the new experiment when a GPU is present.
          if (torch.cuda.is_available()):
            # Empty the CUDA allocator cache.
            torch.cuda.empty_cache()
          # Collect the unreachable garbage before the new experiment.
          gc.collect()
          # Construct the experiment name from the grid factors.
          experimentName = f"Seg-{modelName}-{optimizerName}-{batchSize}-{lossFunction}"
          # Construct the per-seed output directory of the experiment.
          currentOutputDir = str(Path(baseOutputDir) / experimentName / f"Seed-{seed}")
          # Print the experiment separator banner.
          fprint(f"\n{'=' * 60}")
          # Report the starting experiment and seed.
          fprint(f"Starting Experiment: {experimentName} | Seed: {seed}")
          # Report the experiment output directory.
          fprint(f"Output Directory: {currentOutputDir}")
          # Print the closing separator line of the banner.
          fprint(f"{'=' * 60}\n")
          # Wrap the experiment execution in the continuation guard.
          try:
            # Execute the complete pipeline with the resolved configuration.
            RunCompletePipeline(
              dataDir=config.get("DataDir", "./Data"),
              outputDir=currentOutputDir,
              modelName=modelName,
              numEpochs=config.get("NumEpochs", 500),
              batchSize=batchSize,
              imageSize=config.get("ImageSize", 256),
              learningRate=config.get("LearningRate", 1e-4),
              devicePref=config.get("Device", "auto"),
              patience=config.get("Patience", 25),
              optimizerName=optimizerName,
              weightDecay=config.get("WeightDecay", 1e-4),
              lossFunction=lossFunction,
              schedulerName=config.get("Scheduler", "None"),
              inputChannels=config.get("InputChannels", 3),
              baseChannels=config.get("BaseChannels", 64),
              depth=config.get("Depth", 4),
              upMode=config.get("UpMode", "transpose"),
              norm=config.get("Norm", "batch"),
              dropout=config.get("Dropout", 0.0),
              useAmp=config.get("UseAmp", False),
              accumulationSteps=config.get("AccumulationSteps", 1),
              useEma=config.get("UseEma", False),
              useAugmentation=config.get("UseAugmentation", True),
              geometricProbability=config.get("GeometricProbability", 0.5),
              photometricProbability=config.get("PhotometricProbability", 0.3),
              maxGradNorm=config.get("MaxGradNorm", None),
              saveEvery=config.get("SaveEvery", None),
              resumeFromCheckpoint=config.get("ResumeFromCheckpoint", False),
              judgeBy=config.get("JudgeBy", "val_dice"),
              posWeight=config.get("PosWeight", "Auto"),
              maxPredictionExports=config.get("MaxPredictionExports", 25),
              overlayAlpha=config.get("OverlayAlpha", 0.45),
              numDatasetSamples=config.get("NumDatasetSamples", 10),
              numClasses=config.get("NumClasses", None),
              numWorkers=config.get("NumWorkers", 2),
              splitRatio=splitRatio,
              splitSeed=splitSeed,
              dpi=config.get("Visualization", {}).get("Dpi", 720) if (
                isinstance(config.get("Visualization"), dict)) else 720,
            )
            # Create the configuration copy of the finished run.
            configCopy = dict(config)
            # Record the effective output directory in the copy.
            configCopy["OutputDir"] = currentOutputDir
            # Record the effective model name in the copy.
            configCopy["ModelName"] = modelName
            # Record the effective optimizer in the copy.
            configCopy["Optimizer"] = optimizerName
            # Record the effective loss function in the copy.
            configCopy["LossFunction"] = lossFunction
            # Record the effective trial seed in the copy.
            configCopy["Seed"] = seed
            # Dump the effective configuration next to the artifacts.
            with open(Path(currentOutputDir) / "ConfigUsed.yaml", "w") as configFile:
              # Write the configuration copy into the YAML file.
              yaml.dump(configCopy, configFile)
          # Catch every exception of the experiment execution.
          except Exception as experimentError:
            # Report the failed experiment.
            fprint(f"ERROR in experiment {experimentName} with seed {seed}: {experimentError}")
            # Import the traceback module for the detailed error report.
            import traceback

            # Print the full traceback of the failure.
            traceback.print_exc()
            # Report the continuation to the next experiment.
            fprint("Continuing to the next experiment...")
            # Continue to the next grid combination.
            continue
  # Print the final completion banner of the grid.
  fprint("\n" + "=" * 60)
  # Report the completion of every experiment.
  fprint("All experiments completed.")

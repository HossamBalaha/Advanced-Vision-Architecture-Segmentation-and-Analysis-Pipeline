# ==============================================================================
# ALTERNATIVE PHASE 2 - TOP-K FUSION STUDY (PROBABILITY-MAP FUSION).
# ==============================================================================
# An alternative-approach study standing outside the numbered analysis sequence of the segmentation pipeline: it fuses the probability maps of the top-K members of a finished model-zoo study (resolved from Fusion.ZooFolder or the newest UNet-ModelZoo_<Timestamp> folder) with the six configured mechanisms.
# The mechanisms are SoftVoting (a grid-searched weighted arithmetic mean of the member probability maps), HardVoting (a per-pixel majority vote of the member argmax maps with summed-probability tie-breaks), GeometricMean (the mean of the log-probabilities with consensus sharpening), RankBorda (a Borda count over each member per-pixel class ranking), Stacking (a 1x1-convolution meta-learner over the stacked member probability channels), and SEAttention (a learned Squeeze-and-Excitation gate over the concatenated member probabilities).
# Every learned mechanism fits on the members Val probability maps and every mechanism is evaluated once on the held-out Test probability maps with the full Phase1 evaluation bundle, the learned parameters, the fit trajectory, and its own resource profile.
# The study closes with the aggregated comparison (FusionComparison.csv and the bootstrap confidence intervals of the Test Mean Dice), the sample-level McNemar-style pairwise tests against the best individual member, the member agreement matrix, the summary JSON, and the interpretation text.
# The mechanisms and the study engine are defined inside this file; the frozen engine helpers (the model factory, the shared data pipeline, the prediction conversion, the per-sample metrics, and the evaluation exporter) are imported from the Phase1 pipeline, and the command line carries only the optional --config path.
# ==============================================================================

# Import the argparse module for command-line interface.
import argparse
# Import the csv module for the tabular artifacts of the study.
import csv
# Import the gc module for releasing the rebuilt member models.
import gc
# Import the json module for the summary and parameter artifacts.
import json
# Import the numpy module for the fused probability array operations.
import numpy as np
# Import the torch module for the trainable fusion mechanisms.
import torch
# Import the torch neural-network module for the mechanism definitions.
import torch.nn
# Import the yaml module for parsing the member configuration echoes.
import yaml
# Import the datetime module for the timestamped study folder name.
from datetime import datetime
# Import the reproducibility helper of the HMB package.
from HMB.Initializations import SeedEverything
# Import the console printing helper of the HMB package.
from HMB.LoggingHelper import fprint
# Import the matplotlib publication style helper of the HMB package.
from HMB.PlotsHelper import UpdateMatplotlibSettings
# Import the checkpoint loading helper of the HMB package.
from HMB.PyTorchHelper import LoadModel
# Import the background resource monitor of the HMB package.
from HMB.ResourceMonitorHelper import ResourceMonitor
# Import the serialization helpers of the HMB package.
from HMB.SerializationHelper import NumpyEncoder, ReadJsonFile, ReadProjectConfig
# Import the statistical helpers of the HMB package.
from HMB.StatisticalAnalysisHelper import BootstrapConfidenceInterval, McnemarTest
# Import the pyplot module from matplotlib.
from matplotlib import pyplot as plt
# Import the Path module for filesystem paths.
from pathlib import Path
# Import the tqdm module for progress bars.
from tqdm import tqdm
# Import the typing constructs used in the signatures.
from typing import Any, Dict, List, Optional, Tuple
# Import the frozen engine helpers of the Phase1 pipeline.
from Phase1_PyTorchUNetSegmentationPipeline import (  # Import the shared segmentation engine of the repository.
  BuildSegmentationLoss,
  BuildSegmentationModel,
  ComputePredictionFromLogits,
  ComputeSampleMetrics,
  EvaluateSegmentationModel,
  PyTorchSegmentationDataPipeline,
)

# Define the timestamped name prefix of the fusion study folder.
STUDY_FOLDER_PREFIX = "UNet-ModelZoo-Fusion"
# Define the glob pattern of the model-zoo study folders under the results root.
ZOO_FOLDER_GLOB = "UNet-ModelZoo_*"
# Define the hard cap of the per-mechanism bootstrap resample count.
BOOTSTRAP_SAMPLE_CAP = 2000
# Define the minimum bootstrap resample count accepted by the HMB helper.
BOOTSTRAP_SAMPLE_FLOOR = 100
# Define the sample-level metric keys supported by the weight search.
SAMPLE_METRIC_KEYS = ("Dice", "IoU", "F1", "PixelAccuracy")


# Repair the stringified confusion counters for the frozen Phase1 evaluation loop.


# Resolve the root directory receiving the alternative study folders.
def ResolveStudyResultsRoot(config: Dict[str, Any]) -> str:
  # Resolve the optional project section of the configuration.
  projectConfig = config.get("Project", {}) or {}
  # Prefer the explicitly configured results root when present.
  if (projectConfig.get("ResultsRoot")):
    # Return the configured results root as a string.
    return str(projectConfig["ResultsRoot"])
  # Fall back to the parent directory of the configured output directory.
  return str(Path(str(config.get("OutputDir", "Results"))).parent)


# Resolve the shared statistics seed of the bootstrap procedures.
def ResolveStatisticsSeed(config: Dict[str, Any]) -> int:
  # Resolve the configured trial seed list of the pipeline.
  seeds = config.get("Seeds", [42])
  # Normalize a single integer seed to the list form.
  if (isinstance(seeds, int)):
    # Wrap the scalar seed into the list form.
    seeds = [seeds]
  # Return the first configured seed or the default seed.
  return int(seeds[0]) if (len(seeds) > 0) else 42


# Resolve the computation device from the configured preference.
def ResolveDevice(config: Dict[str, Any]) -> str:
  # Resolve the configured device preference.
  devicePreference = str(config.get("Device", "auto"))
  # Map the automatic preference onto the available hardware.
  if (devicePreference == "auto"):
    # Use CUDA when available and fall back to the CPU.
    return "cuda" if (torch.cuda.is_available()) else "cpu"
  # Return the explicitly configured device.
  return devicePreference


# Create the timestamped fusion study folder under the results root.
def MakeStudyFolder(resultsRoot: str) -> str:
  # Resolve the results root path.
  rootPath = Path(resultsRoot)
  # Create the results root when it does not exist yet.
  rootPath.mkdir(parents=True, exist_ok=True)
  # Compose the timestamped study folder name.
  studyName = f"{STUDY_FOLDER_PREFIX}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
  # Resolve the study folder path.
  studyPath = rootPath / studyName
  # Create the study folder.
  studyPath.mkdir(parents=True, exist_ok=True)
  # Return the created study folder path.
  return str(studyPath)


# Resolve the finished model-zoo study folder feeding the fusion study.
def ResolveZooFolder(config: Dict[str, Any], resultsRoot: str) -> str:
  # Resolve the fusion configuration section.
  fusionConfig = config.get("Fusion", {}) or {}
  # Resolve the configured zoo folder override.
  configuredFolder = fusionConfig.get("ZooFolder", None)
  # Validate and return the explicitly configured folder when present.
  if (configuredFolder):
    # Fail loudly when the configured folder does not exist.
    if (not Path(str(configuredFolder)).is_dir()):
      # Raise the actionable configuration error.
      raise FileNotFoundError(
        f"The configured Fusion.ZooFolder \"{configuredFolder}\" does not exist; point it at a finished model-zoo study folder or leave it null for the automatic discovery.")
    # Return the configured zoo folder.
    return str(configuredFolder)
  # Collect every model-zoo study folder under the results root.
  zooCandidates = []
  # Iterate over every glob match of the results root.
  for candidate in Path(resultsRoot).glob(ZOO_FOLDER_GLOB):
    # Skip the fusion study folders of earlier runs of this phase.
    if (STUDY_FOLDER_PREFIX in candidate.name):
      # Continue to the next candidate.
      continue
    # Collect the candidate when it is a directory.
    if (candidate.is_dir()):
      # Append the candidate folder.
      zooCandidates.append(candidate)
  # Sort the candidates by name so the timestamp suffix defines the order.
  zooCandidates = sorted(zooCandidates, key=lambda candidate: candidate.name)
  # Fail loudly when no finished zoo folder was discovered.
  if (not zooCandidates):
    # Raise the actionable discovery error.
    raise FileNotFoundError(
      f"No \"{ZOO_FOLDER_GLOB}\" study folder was found under \"{resultsRoot}\"; run AltPhase1_ModelZooIndividualExperiments first or set Fusion.ZooFolder.")
  # Report the automatic discovery of the newest zoo folder.
  fprint(f"Automatically resolved the model-zoo study folder: {zooCandidates[-1]} (newest of {len(zooCandidates)})")
  # Return the newest discovered zoo folder.
  return str(zooCandidates[-1])


# Resolve one scalar configuration value that may arrive as a single-entry list.
def ResolveScalarConfigValue(value: Any, fallback: Any = None) -> Any:
  # Unwrap a single-entry list into its scalar member.
  if (isinstance(value, (list, tuple))):
    # Return the first member of a non-empty list.
    if (len(value) > 0):
      # Return the first list member.
      return value[0]
    # Return the fallback for an empty list.
    return fallback
  # Fall back on null and empty-string values.
  if ((value is None) or ((isinstance(value, str)) and (value.strip() == ""))):
    # Return the fallback value.
    return fallback
  # Return the scalar value as it is.
  return value


# Read the persisted top-K member selection of the zoo study.
def ReadTopKSelection(zooFolder: str) -> Optional[List[str]]:
  # Iterate over the candidate file names of the persisted selection.
  for fileName in ("TopKSelection.json", "TopModels.json"):
    # Iterate over the candidate parent folders of the artifact.
    for baseName in ("", "Aggregated"):
      # Resolve the candidate artifact path.
      candidatePath = Path(zooFolder) / baseName / fileName
      # Continue to the next candidate when the file is missing.
      if (not candidatePath.is_file()):
        # Continue to the next candidate path.
        continue
      # Parse the selection artifact.
      payload = ReadJsonFile(str(candidatePath))
      # Initialize the raw selection entries.
      entries = None
      # Accept a bare JSON list as the selection payload.
      if (isinstance(payload, list)):
        # Use the bare list directly.
        entries = payload
      # Scan the dictionary keys of a structured payload.
      elif (isinstance(payload, dict)):
        # Iterate over the known selection keys in precedence order.
        for key in ("TopMembers", "TopModels", "Members", "SelectedMembers", "TopKSelection", "Models", "TopK"):
          # Accept the first key carrying a list value.
          if (isinstance(payload.get(key), list)):
            # Use the first list-valued selection key.
            entries = payload[key]
            # Stop scanning the keys.
            break
      # Normalize the resolved entries to the non-empty name list.
      if (entries):
        # Strip and keep the non-empty entries.
        names = [str(entry).strip() for entry in entries if (str(entry).strip())]
        # Return the resolved selection when it carries members.
        if (names):
          # Report the resolved selection source.
          fprint(f"Fusion members resolved from the model-zoo selection artifact: {candidatePath.name}")
          # Return the resolved member names.
          return names
  # Signal that no persisted selection was usable.
  return None


# Read the persisted model-zoo ranking order from the ranking CSV artifacts.
def ReadZooRankingOrder(zooFolder: str) -> Optional[List[str]]:
  # Allocate the ranking CSV candidate collector.
  candidateFiles = []
  # Iterate over the candidate parent folders of the artifact.
  for baseName in ("", "Aggregated"):
    # Resolve the base folder path.
    basePath = Path(zooFolder) / baseName
    # Continue to the next base folder when it is missing.
    if (not basePath.is_dir()):
      # Continue to the next base folder.
      continue
    # Collect every CSV file with a ranking-style name.
    for csvPath in sorted(basePath.glob("*.csv")):
      # Keep the candidate when its name mentions a ranking.
      if ("ranking" in csvPath.name.lower()):
        # Append the ranking CSV candidate.
        candidateFiles.append(csvPath)
  # Prefer the canonical ranking file names over ad-hoc names.
  candidateFiles = sorted(candidateFiles,
                          key=lambda item: (0 if (item.name.lower() == "modelzooranking.csv") else 1, item.name))
  # Signal the absence of any ranking artifact.
  if (not candidateFiles):
    # Return the unavailable marker.
    return None
  # Read the first ranking candidate into a row table.
  with open(candidateFiles[0], "r", newline="") as csvFile:
    # Create the plain CSV reader.
    csvReader = csv.reader(csvFile)
    # Materialize the header and data rows.
    rows = list(csvReader)
  # Signal the unusability of an empty table.
  if (len(rows) < 2):
    # Return the unavailable marker.
    return None
  # Resolve the header row of the table.
  header = [str(column).strip().lower() for column in rows[0]]
  # Resolve the member name column with a default of the first column.
  nameColumnIdx = 0
  # Iterate over the header columns to find the member name column.
  for columnIdx, columnName in enumerate(header):
    # Match the known member name column spellings.
    if (columnName in ("member", "members", "model", "models", "modelname", "membername", "experimentname", "runname",
                       "name")):
      # Use the matched member name column.
      nameColumnIdx = columnIdx
      # Stop scanning the header.
      break
  # Resolve the optional rank column of the table.
  rankColumnIdx = None
  # Iterate over the header columns to find the rank column.
  for columnIdx, columnName in enumerate(header):
    # Match the rank column spelling.
    if (columnName == "rank"):
      # Use the matched rank column.
      rankColumnIdx = columnIdx
      # Stop scanning the header.
      break
  # Allocate the ordered member entry collector.
  entries = []
  # Iterate over the data rows of the table.
  for row in rows[1:]:
    # Skip the rows shorter than the name column.
    if (len(row) <= nameColumnIdx):
      # Continue to the next row.
      continue
    # Resolve the stripped member name of the row.
    memberValue = str(row[nameColumnIdx]).strip()
    # Skip the empty member cells.
    if (not memberValue):
      # Continue to the next row.
      continue
    # Resolve the rank value or keep the file order.
    rankValue = len(entries)
    # Parse the rank column when it exists and carries an integer.
    if ((rankColumnIdx is not None) and (len(row) > rankColumnIdx) and (
      row[rankColumnIdx].strip().lstrip("-").isdigit())):
      # Use the parsed rank value.
      rankValue = int(row[rankColumnIdx].strip())
    # Append the rank and name pair.
    entries.append((rankValue, memberValue))
  # Sort the entries by the rank column when it exists.
  if (rankColumnIdx is not None):
    # Sort the entries by the parsed rank values.
    entries = sorted(entries, key=lambda item: item[0])
  # Extract the ordered member names.
  names = [memberValue for (_, memberValue) in entries]
  # Return the resolved ranking order.
  return names if (names) else None


# Check that one member folder carries the artifacts required for the rebuild.
def MemberHasRebuildArtifacts(memberFolder: str) -> bool:
  # Resolve the member folder path.
  folderPath = Path(memberFolder)
  # Require the effective configuration echo of the member run.
  if (not (folderPath / "ConfigUsed.yaml").is_file()):
    # Signal the missing configuration echo.
    return False
  # Require the best checkpoint of the member run.
  if (not (folderPath / "BestModelCheckpoint.pth").is_file()):
    # Signal the missing checkpoint.
    return False
  # Signal that the member can be rebuilt.
  return True


# Discover every member folder of the zoo that carries split prediction artifacts.
def DiscoverMemberFolders(zooFolder: str) -> List[str]:
  # Allocate the discovered member name collector.
  discovered = []
  # Iterate over the sorted children of the zoo folder.
  for child in sorted(Path(zooFolder).iterdir()):
    # Skip the non-directory children.
    if (not child.is_dir()):
      # Continue to the next child.
      continue
    # Skip the aggregate folder of the zoo study.
    if (child.name.lower() == "aggregated"):
      # Continue to the next child.
      continue
    # Resolve the validation and test evaluation artifacts of the member.
    valMetricsPath = child / "Val" / "ValEvaluationMetrics.json"
    # Resolve the test evaluation artifact of the member.
    testMetricsPath = child / "Test" / "TestEvaluationMetrics.json"
    # Collect the member when it carries either split artifact.
    if (valMetricsPath.is_file() or testMetricsPath.is_file()):
      # Append the discovered member folder name.
      discovered.append(child.name)
  # Return the discovered member folder names.
  return discovered


# Map one resolved member entry onto an existing member folder of the zoo.
def ResolveMemberFolderName(zooFolder: str, entry: str) -> Optional[str]:
  # Accept the entry when it names an existing member folder directly.
  if ((Path(zooFolder) / entry).is_dir()):
    # Return the direct folder name.
    return entry
  # Accept the prefixed folder name of a bare model name entry.
  if ((Path(zooFolder) / f"UNet-{entry}").is_dir()):
    # Return the prefixed folder name.
    return f"UNet-{entry}"
  # Fall back to the suffix match over the member folders.
  for child in sorted(Path(zooFolder).iterdir()):
    # Match the directories ending with the entry name.
    if (child.is_dir() and child.name.endswith(f"-{entry}")):
      # Return the suffix-matched folder name.
      return child.name
  # Signal that the entry maps to no member folder.
  return None


# Resolve the fusion members in the configured precedence order.
def ResolveFusionMembers(zooFolder: str, fusionConfig: Dict[str, Any], modelZooConfig: Dict[str, Any]) -> List[str]:
  # Normalize the configured member override list.
  configuredMembers = [str(name).strip() for name in (fusionConfig.get("Members") or []) if (str(name).strip())]
  # Handle the explicit member override with hard validation.
  if (configuredMembers):
    # Allocate the resolved override folder names.
    resolvedOverride = []
    # Iterate over every configured member entry.
    for entry in configuredMembers:
      # Map the entry onto an existing member folder.
      folderName = ResolveMemberFolderName(zooFolder, entry)
      # Fail loudly when the configured member cannot be resolved.
      if (folderName is None):
        # Raise the actionable member resolution error.
        raise FileNotFoundError(
          f"The configured fusion member \"{entry}\" does not match any member folder inside \"{zooFolder}\".")
      # Fail loudly when the resolved member cannot be rebuilt.
      if (not MemberHasRebuildArtifacts(str(Path(zooFolder) / folderName))):
        # Raise the actionable missing-artifact error.
        raise FileNotFoundError(
          f"The fusion member \"{folderName}\" carries no ConfigUsed.yaml and BestModelCheckpoint.pth inside \"{zooFolder}\".")
      # Append the resolved member folder name.
      resolvedOverride.append(folderName)
    # Report the configured member resolution.
    fprint(f"Fusion members resolved from the Fusion.Members configuration: {resolvedOverride}")
    # Return the resolved override members.
    return resolvedOverride
  # Try the persisted top-K selection of the zoo study first.
  topSelection = ReadTopKSelection(zooFolder)
  # Map the persisted selection onto usable member folders.
  if (topSelection):
    # Allocate the selection-resolved member collector.
    selectionMembers = []
    # Iterate over the persisted selection entries.
    for entry in topSelection:
      # Map the entry onto an existing member folder.
      folderName = ResolveMemberFolderName(zooFolder, entry)
      # Warn and skip the unresolvable selection entries.
      if (folderName is None):
        # Report the skipped selection entry.
        fprint(f"Warning: the zoo selection entry \"{entry}\" matches no member folder and is skipped.")
        # Continue to the next entry.
        continue
      # Warn and skip the members without rebuild artifacts.
      if (not MemberHasRebuildArtifacts(str(Path(zooFolder) / folderName))):
        # Report the skipped member.
        fprint(f"Warning: the zoo member \"{folderName}\" carries no rebuild artifacts and is skipped.")
        # Continue to the next entry.
        continue
      # Append the usable selection member.
      selectionMembers.append(folderName)
    # Return the selection members when at least one is usable.
    if (selectionMembers):
      # Report the selection resolution.
      fprint(f"Fusion members resolved from the zoo top-K selection: {selectionMembers}")
      # Return the resolved selection members.
      return selectionMembers
  # Fall back to the persisted ranking order with the configured top-K clamp.
  rankingOrder = ReadZooRankingOrder(zooFolder)
  # Map the ranking order onto usable member folders.
  if (rankingOrder):
    # Resolve the configured top-K of the model-zoo section.
    configuredTopK = int(ResolveScalarConfigValue(modelZooConfig.get("TopK"), 3) or 3)
    # Clamp the top-K to the available ranking entries.
    topK = max(1, min(configuredTopK, len(rankingOrder)))
    # Allocate the ranking-resolved member collector.
    rankingMembers = []
    # Iterate over the first top-K entries of the ranking order.
    for entry in rankingOrder[:topK]:
      # Map the entry onto an existing member folder.
      folderName = ResolveMemberFolderName(zooFolder, entry)
      # Warn and skip the unresolvable ranking entries.
      if (folderName is None):
        # Report the skipped ranking entry.
        fprint(f"Warning: the zoo ranking entry \"{entry}\" matches no member folder and is skipped.")
        # Continue to the next entry.
        continue
      # Warn and skip the members without rebuild artifacts.
      if (not MemberHasRebuildArtifacts(str(Path(zooFolder) / folderName))):
        # Report the skipped member.
        fprint(f"Warning: the zoo member \"{folderName}\" carries no rebuild artifacts and is skipped.")
        # Continue to the next entry.
        continue
      # Append the usable ranking member.
      rankingMembers.append(folderName)
    # Return the ranking members when at least one is usable.
    if (rankingMembers):
      # Report the ranking resolution with the clamped top-K.
      fprint(
        f"Fusion members resolved from the zoo ranking order (TopK {topK} of {len(rankingOrder)}): {rankingMembers}")
      # Return the resolved ranking members.
      return rankingMembers
  # Fall back to the discovery of member folders carrying split artifacts.
  discovered = DiscoverMemberFolders(zooFolder)
  # Filter the discovered members to the rebuildable ones.
  discoveredMembers = []
  # Iterate over every discovered member folder name.
  for folderName in discovered:
    # Warn and skip the members without rebuild artifacts.
    if (not MemberHasRebuildArtifacts(str(Path(zooFolder) / folderName))):
      # Report the skipped member.
      fprint(f"Warning: the discovered member \"{folderName}\" carries no rebuild artifacts and is skipped.")
      # Continue to the next member.
      continue
    # Append the usable discovered member.
    discoveredMembers.append(folderName)
  # Fail loudly when every resolution path failed.
  if (not discoveredMembers):
    # Raise the actionable empty-member error.
    raise RuntimeError(
      f"No fusion members could be resolved inside \"{zooFolder}\"; the fusion requires member folders carrying Val or Test evaluation artifacts plus ConfigUsed.yaml and BestModelCheckpoint.pth.")
  # Report the discovery fallback.
  fprint(f"Fusion members resolved by member-folder discovery: {discoveredMembers}")
  # Return the discovered members.
  return discoveredMembers


# Load the effective configuration echo of one member run.
def LoadMemberConfig(memberFolder: str) -> Dict[str, Any]:
  # Resolve the configuration echo path of the member.
  configPath = Path(memberFolder) / "ConfigUsed.yaml"
  # Fail loudly when the configuration echo is missing.
  if (not configPath.is_file()):
    # Raise the actionable missing-configuration error.
    raise FileNotFoundError(f"The member folder \"{memberFolder}\" carries no ConfigUsed.yaml.")
  # Open the configuration echo for reading.
  with open(configPath, "r") as configFile:
    # Parse the YAML configuration echo.
    memberConfig = yaml.safe_load(configFile)
  # Normalize a missing or null payload to the empty dictionary.
  return memberConfig if (isinstance(memberConfig, dict)) else {}


# Load the shared class configuration from the members evaluation artifacts.
def LoadSharedClassConfig(zooFolder: str, memberNames: List[str]) -> Optional[Dict[str, Any]]:
  # Iterate over every fusion member in order.
  for memberName in memberNames:
    # Resolve the test evaluation metrics path of the member.
    metricsPath = Path(zooFolder) / memberName / "Test" / "TestEvaluationMetrics.json"
    # Continue to the next member when the artifact is missing.
    if (not metricsPath.is_file()):
      # Try the validation artifact instead.
      metricsPath = Path(zooFolder) / memberName / "Val" / "ValEvaluationMetrics.json"
      # Continue to the next member when the fallback is missing too.
      if (not metricsPath.is_file()):
        # Continue to the next member.
        continue
    # Load the member evaluation metrics.
    metrics = ReadJsonFile(str(metricsPath))
    # Continue to the next member when the artifact is not a dictionary.
    if (not isinstance(metrics, dict)):
      # Continue to the next member.
      continue
    # Resolve the required class configuration fields.
    classNames = metrics.get("ClassNames")
    # Resolve the class label list.
    classLabels = metrics.get("ClassLabels")
    # Resolve the task mode.
    taskMode = metrics.get("TaskMode")
    # Resolve the model channel count.
    numClasses = metrics.get("NumClasses")
    # Return the shared class configuration when every field is present.
    if ((classNames is not None) and (classLabels is not None) and (taskMode is not None) and (numClasses is not None)):
      # Assemble the shared class configuration dictionary.
      return {"ClassNames": [str(name) for name in classNames], "ClassLabels": [int(label) for label in classLabels],
              "TaskMode"  : str(taskMode), "ModelNumClasses": int(numClasses)}
  # Signal that no member carried the class configuration.
  return None


# Build the shared evaluation data pipeline of the fusion study.
def BuildFusionDataPipeline(config: Dict[str, Any], memberConfig: Dict[str, Any]) -> PyTorchSegmentationDataPipeline:
  # Resolve the dataset root preferring the member training echo.
  dataDir = str(ResolveScalarConfigValue(memberConfig.get("DataDir"), config.get("DataDir", "./Data")))
  # Resolve the image size preferring the member training echo.
  imageSize = int(ResolveScalarConfigValue(memberConfig.get("ImageSize"), config.get("ImageSize", 256)) or 256)
  # Resolve the input channel count preferring the member training echo.
  inputChannels = int(ResolveScalarConfigValue(memberConfig.get("InputChannels"), config.get("InputChannels", 3)) or 3)
  # Resolve the configured class count preferring the member training echo.
  numClassesConfig = ResolveScalarConfigValue(memberConfig.get("NumClasses"), config.get("NumClasses", None))
  # Resolve the streaming batch size from the study configuration.
  batchSize = int(ResolveScalarConfigValue(config.get("BatchSize"), 4) or 4)
  # Resolve the loader worker count from the study configuration.
  numWorkers = int(ResolveScalarConfigValue(config.get("NumWorkers"), 2) or 0)
  # Resolve the split settings preferring the member training echo.
  dataSplitConfig = memberConfig.get("DataSplit") or config.get("DataSplit") or {}
  # Resolve the split ratio tuple.
  splitRatio = tuple(dataSplitConfig.get("Ratio", [0.8, 0.1, 0.1]))
  # Resolve the split seed.
  splitSeed = int(ResolveScalarConfigValue(dataSplitConfig.get("Seed"), 1337) or 1337)
  # Instantiate the shared data pipeline without any augmentation.
  pipeline = PyTorchSegmentationDataPipeline(
    dataDir=dataDir,
    batchSize=batchSize,
    imageSize=imageSize,
    inputChannels=inputChannels,
    numClasses=numClassesConfig,
    useAugmentation=False,
    numWorkers=numWorkers,
    splitRatio=splitRatio,
    splitSeed=splitSeed,
  )
  # Return the shared data pipeline.
  return pipeline


# Resolve and validate the canonical class configuration of the fusion inputs.
def ResolveCanonicalClassConfig(sharedClassConfig: Optional[Dict[str, Any]],
                                pipeline: PyTorchSegmentationDataPipeline) -> Dict[str, Any]:
  # Start from the freshly resolved pipeline class configuration.
  classNames = list(pipeline.classNames)
  # Start from the pipeline class label list.
  classLabels = list(pipeline.classLabels)
  # Start from the pipeline task mode.
  taskMode = str(pipeline.taskMode)
  # Start from the pipeline model channel count.
  modelNumClasses = int(pipeline.numClasses)
  # Cross-check the member evaluation artifacts when they are available.
  if (sharedClassConfig is not None):
    # Fail loudly when the recorded task mode disagrees with the pipeline.
    if (str(sharedClassConfig["TaskMode"]) != taskMode):
      # Raise the actionable class-configuration mismatch.
      raise RuntimeError(
        f"The members recorded the task mode \"{sharedClassConfig['TaskMode']}\" but the shared data pipeline resolved \"{taskMode}\"; the fusion inputs would be invalid.")
    # Fail loudly when the recorded channel count disagrees with the pipeline.
    if (int(sharedClassConfig["ModelNumClasses"]) != modelNumClasses):
      # Raise the actionable channel-count mismatch.
      raise RuntimeError(
        f"The members recorded {int(sharedClassConfig['ModelNumClasses'])} model channels but the shared data pipeline resolved {modelNumClasses}; the member checkpoints cannot be rebuilt consistently.")
    # Fail loudly when the recorded class labels disagree with the pipeline.
    if ([int(label) for label in sharedClassConfig["ClassLabels"]] != classLabels):
      # Raise the actionable class-label mismatch.
      raise RuntimeError(
        f"The members recorded the class labels {sharedClassConfig['ClassLabels']} but the shared data pipeline resolved {classLabels}; the fusion inputs would be invalid.")
    # Prefer the recorded class names of the member evaluation artifacts.
    classNames = list(sharedClassConfig["ClassNames"])
  # Resolve the canonical probability channel count (two channels for the binary task).
  numChannels = 2 if (taskMode == "binary") else modelNumClasses
  # Assemble the canonical class configuration dictionary.
  return {"ClassNames"     : classNames, "ClassLabels": classLabels, "TaskMode": taskMode,
          "ModelNumClasses": modelNumClasses, "NumChannels": numChannels}


# Rebuild one member model and load its best checkpoint.
def RebuildMemberModel(memberFolder: str, memberConfig: Dict[str, Any], config: Dict[str, Any], modelNumClasses: int,
                       device: str) -> torch.nn.Module:
  # Resolve the architecture name preferring the member training echo.
  modelName = str(ResolveScalarConfigValue(memberConfig.get("ModelName"), config.get("ModelName", "UNet")))
  # Resolve the input channel count preferring the member training echo.
  inputChannels = int(ResolveScalarConfigValue(memberConfig.get("InputChannels"), config.get("InputChannels", 3)) or 3)
  # Resolve the base channel count preferring the member training echo.
  baseChannels = int(ResolveScalarConfigValue(memberConfig.get("BaseChannels"), config.get("BaseChannels", 64)) or 64)
  # Resolve the encoder depth preferring the member training echo.
  depth = int(ResolveScalarConfigValue(memberConfig.get("Depth"), config.get("Depth", 4)) or 4)
  # Resolve the upsampling mode preferring the member training echo.
  upMode = str(ResolveScalarConfigValue(memberConfig.get("UpMode"), config.get("UpMode", "transpose")))
  # Resolve the normalization type preferring the member training echo.
  norm = str(ResolveScalarConfigValue(memberConfig.get("Norm"), config.get("Norm", "batch")))
  # Resolve the dropout rate preferring the member training echo.
  dropout = float(ResolveScalarConfigValue(memberConfig.get("Dropout"), config.get("Dropout", 0.0)) or 0.0)
  # Rebuild the architecture through the frozen Phase1 factory.
  model = BuildSegmentationModel(modelName, inputChannels, modelNumClasses, baseChannels, depth, upMode, norm, dropout)
  # Resolve the best checkpoint path of the member.
  checkpointPath = Path(memberFolder) / "BestModelCheckpoint.pth"
  # Fail loudly when the checkpoint file is missing.
  if (not checkpointPath.is_file()):
    # Raise the actionable missing-checkpoint error.
    raise FileNotFoundError(f"The member folder \"{memberFolder}\" carries no BestModelCheckpoint.pth.")
  # Load the best checkpoint weights into the rebuilt architecture.
  model = LoadModel(model, filename=str(checkpointPath), device=device)
  # Fail loudly when the checkpoint could not be loaded.
  if (model is None):
    # Raise the actionable checkpoint-loading error.
    raise RuntimeError(f"The best checkpoint of the member folder \"{memberFolder}\" could not be loaded.")
  # Return the rebuilt and loaded member model.
  return model


# Stream one split once for one member and cache its probability maps.
def StreamMemberSplitPredictions(model: torch.nn.Module, dataLoader: torch.utils.data.DataLoader, taskMode: str,
                                 device: str, memberName: str, splitName: str) -> Tuple[np.ndarray, np.ndarray]:
  # Switch the member model into evaluation mode.
  model.eval()
  # Allocate the probability map chunks of the split.
  probabilityChunks = []
  # Allocate the ground-truth label map chunks of the split.
  gtChunks = []
  # Disable the gradient computation of the streaming pass.
  with torch.no_grad():
    # Stream the split once with a progress bar.
    for inputs, masks in tqdm(dataLoader, desc=f"Streaming {memberName} [{splitName}]", leave=False):
      # Move the input batch to the target device.
      inputs = inputs.to(device)
      # Run the forward pass of the member model.
      logits = model(inputs)
      # Convert the logits into the canonical probability and label maps.
      probabilities, labelMaps = ComputePredictionFromLogits(logits, taskMode)
      # Cache the probability maps of the batch.
      probabilityChunks.append(probabilities)
      # Cache the ground-truth label maps of the batch.
      gtChunks.append(masks.numpy())
  # Concatenate the probability chunks along the sample axis.
  probabilities = np.concatenate(probabilityChunks, axis=0)
  # Concatenate the ground-truth chunks along the sample axis.
  gtMaps = np.concatenate(gtChunks, axis=0)
  # Return the streamed probability maps and the ground-truth label maps.
  return probabilities, gtMaps


# Derive the fused label maps from canonical probability maps.
def ComputeLabelMapsFromProbabilities(probabilities: np.ndarray) -> np.ndarray:
  # Take the per-pixel argmax over the canonical class channel axis.
  return np.argmax(probabilities, axis=1).astype(np.int64)


# Compute the per-sample metric blocks of label maps against reference maps.
def ComputeSplitSampleMetrics(labelMaps: np.ndarray, referenceMaps: np.ndarray, classLabels: List[int],
                              taskMode: str) -> List[Dict[str, float]]:
  # Allocate the per-sample metric block collector.
  sampleMetrics = []
  # Iterate over every sample of the label map stack.
  for sampleIdx in range(labelMaps.shape[0]):
    # Compute the Phase1 per-sample metric block of the current pair.
    sampleMetrics.append(ComputeSampleMetrics(labelMaps[sampleIdx], referenceMaps[sampleIdx], classLabels, taskMode))
  # Return the per-sample metric blocks.
  return sampleMetrics


# Average one metric over the per-sample metric blocks.
def MeanSplitMetric(sampleMetrics: List[Dict[str, float]], metricName: str) -> float:
  # Collect the finite values of the requested metric.
  values = []
  # Iterate over every per-sample metric block.
  for block in sampleMetrics:
    # Resolve the metric value of the current block.
    value = block.get(metricName, float("nan"))
    # Keep the finite metric values only.
    if (np.isfinite(value)):
      # Append the finite value.
      values.append(float(value))
  # Return zero for a fully empty or non-finite metric set.
  if (len(values) == 0):
    # Return the degenerate zero score.
    return 0.0
  # Return the arithmetic mean of the finite values.
  return float(np.mean(values))


# Resolve the sample-level metric key of the SoftVoting weight search.
def ResolveStatMetricKey(config: Dict[str, Any]) -> str:
  # Resolve the configured statistic metric name.
  statMetric = str(ResolveScalarConfigValue(config.get("StatMetric"), "Dice") or "Dice")
  # Fall back to the default Dice metric for unsupported names.
  if (statMetric not in SAMPLE_METRIC_KEYS):
    # Report the unsupported metric name.
    fprint(f"Warning: the StatMetric \"{statMetric}\" is not a supported sample metric; falling back to Dice.")
    # Use the default Dice metric.
    return "Dice"
  # Return the validated metric name.
  return statMetric


# Enumerate every integer composition of the level count into member parts.
def EnumerateSimplexCompositions(memberCount: int, levelCount: int) -> List[Tuple[int, ...]]:
  # Return the single trivial composition for one member.
  if (memberCount == 1):
    # Give the full mass to the single member.
    return [(levelCount,)]
  # Allocate the composition collector.
  compositions = []
  # Iterate the first member mass over every feasible level.
  for firstMass in range(levelCount, -1, -1):
    # Recursively enumerate the remaining members of the composition.
    for remainder in EnumerateSimplexCompositions(memberCount - 1, levelCount - firstMass):
      # Prepend the first member mass to the remainder composition.
      compositions.append((firstMass,) + remainder)
  # Return every enumerated composition.
  return compositions


# Define the adapter replaying cached fused probability maps through the logits contract.
class FusedProbabilityAdapter(torch.nn.Module):
  '''
  Adapter serving cached fused probability maps to the Phase1 evaluator.

  The Phase1 evaluation helper streams a data loader through the model and
  converts the returned logits with ComputePredictionFromLogits; the adapter
  replays the cached fused canonical probability maps of one split in the
  deterministic loader order (the evaluation loaders never shuffle) by
  emitting log-probabilities, which the helper converts back into exactly the
  fused probabilities and label maps of the mechanism.
  '''

  # Initialize the adapter with the fused probability maps of one split.
  def __init__(self, fusedProbabilities: np.ndarray, taskMode: str) -> None:
    # Call the parent neural network module constructor.
    super(FusedProbabilityAdapter, self).__init__()
    # Store the fused canonical probability maps of the split.
    self.fusedProbabilities = np.asarray(fusedProbabilities, dtype=np.float32)
    # Store the segmentation task mode of the logits conversion.
    self.taskMode = str(taskMode)
    # Initialize the deterministic replay cursor.
    self.cursor = 0

  # Reset the replay cursor before a new evaluation pass.
  def Reset(self) -> None:
    # Move the cursor back to the first cached sample.
    self.cursor = 0

  # Replay the next cached batch as logits for the evaluation helper.
  def forward(self, inputs: torch.Tensor) -> torch.Tensor:
    # Resolve the batch size of the incoming image batch.
    batchSize = int(inputs.shape[0])
    # Resolve the exclusive end of the replay slice.
    endIdx = self.cursor + batchSize
    # Guard against a replay overrun of the cached split.
    if (endIdx > self.fusedProbabilities.shape[0]):
      # Raise the actionable misalignment error.
      raise RuntimeError(
        "The fused probability replay cursor overran the cached split; the evaluation loader order diverged from the cache.")
    # Slice the cached fused probabilities of the batch.
    chunk = self.fusedProbabilities[self.cursor:endIdx]
    # Advance the replay cursor.
    self.cursor = endIdx
    # Convert the canonical probabilities back into the logits of the task mode.
    if (self.taskMode == "binary"):
      # Clip the foreground probabilities away from the degenerate ends.
      foreground = np.clip(chunk[:, 1, :, :], 1e-12, 1.0 - 1e-12)
      # Return the foreground logits on the single binary channel.
      return torch.from_numpy(np.log(foreground / (1.0 - foreground))[:, None, :, :].astype(np.float32))
    # Return the log-probabilities which the softmax converts back exactly.
    return torch.from_numpy(np.log(np.clip(chunk, 1e-12, 1.0)).astype(np.float32))


# Define the base class of the probability-map fusion mechanisms.
class FusionMechanism:
  '''
  Base class defining the shared probability-map fusion contract.

  Every mechanism receives the member probability stack of one split as a
  (M, N, C, H, W) float32 array (M members, N samples, C canonical class
  channels, H and W the spatial dimensions) together with the integer
  ground-truth label maps, fits its parameters on the validation stack, and
  predicts the fused canonical probability maps of any later stack.
  '''

  # Declare the human-readable mechanism name overridden by the subclasses.
  Name = "FusionMechanism"

  # Initialize the shared fusion mechanism state.
  def __init__(self, memberNames: List[str], numChannels: int, modelNumClasses: int, taskMode: str,
               classLabels: List[int], fusionConfig: Dict[str, Any], statMetricKey: str, device: str) -> None:
    # Persist the ordered member display names.
    self.memberNames = list(memberNames)
    # Persist the canonical probability channel count (two for the binary task).
    self.numChannels = int(numChannels)
    # Persist the model channel count consumed by the loss registry.
    self.modelNumClasses = int(modelNumClasses)
    # Persist the segmentation task mode.
    self.taskMode = str(taskMode)
    # Persist the positive class label list.
    self.classLabels = list(classLabels)
    # Persist the Fusion configuration section.
    self.fusionConfig = dict(fusionConfig or {})
    # Persist the sample-level metric key of the weight search.
    self.statMetricKey = str(statMetricKey)
    # Persist the training device of the trainable mechanisms.
    self.device = str(device)
    # Resolve the fused member count.
    self.numMembers = len(self.memberNames)
    # Initialize the fit trajectory record list.
    self.fitHistory = []
    # Initialize the trainable flag overridden by the trainable subclasses.
    self.trainable = False

  # Validate one member probability stack and resolve its dimensions.
  def ValidateStack(self, probabilityStack: np.ndarray) -> Tuple[np.ndarray, int, int, int]:
    # Convert the stack to the canonical float32 array.
    stack = np.asarray(probabilityStack, dtype=np.float32)
    # Fail loudly on a stack with an unexpected rank.
    if (stack.ndim != 5):
      # Raise the actionable shape error.
      raise ValueError(f"Expected a (M, N, C, H, W) probability stack; received the shape {stack.shape}.")
    # Unpack the member, sample, channel, and spatial dimensions.
    (memberCount, sampleCount, channelCount, height, width) = stack.shape
    # Fail loudly on a member count mismatch.
    if (memberCount != self.numMembers):
      # Raise the actionable member-count error.
      raise ValueError(
        f"The probability stack carries {memberCount} members but {self.numMembers} members are configured.")
    # Fail loudly on a channel count mismatch.
    if (channelCount != self.numChannels):
      # Raise the actionable channel-count error.
      raise ValueError(
        f"The probability stack carries {channelCount} channels but the canonical layout needs {self.numChannels}.")
    # Return the validated stack and its sample and spatial dimensions.
    return stack, int(sampleCount), int(height), int(width)

  # Build the member-major feature tensor consumed by the trainable mechanisms.
  def BuildFeatureTensor(self, probabilityStack: np.ndarray) -> torch.Tensor:
    # Validate the stack and resolve its dimensions.
    stack, sampleCount, height, width = self.ValidateStack(probabilityStack)
    # Reorder the stack into the sample-major (N, M, C, H, W) layout.
    sampleMajor = stack.transpose(1, 0, 2, 3, 4)
    # Collapse the member and channel axes into the member-major channel axis.
    features = sampleMajor.reshape(sampleCount, self.numMembers * self.numChannels, height, width)
    # Convert the features into a contiguous float32 tensor.
    return torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32))

  # Compute the mean per-sample Dice of fused probabilities against ground truth.
  def ComputeMeanDice(self, fusedProbabilities: np.ndarray, groundTruthMaps: np.ndarray) -> float:
    # Derive the fused label maps from the canonical probabilities.
    labelMaps = ComputeLabelMapsFromProbabilities(fusedProbabilities)
    # Compute the per-sample metric blocks against the ground truth.
    sampleMetrics = ComputeSplitSampleMetrics(labelMaps, groundTruthMaps, self.classLabels, self.taskMode)
    # Return the mean per-sample Dice of the split.
    return MeanSplitMetric(sampleMetrics, "Dice")

  # Convert fused probabilities into the loss input of the registry objective.
  def ProbabilitiesToLossInput(self, fusedProbabilities: torch.Tensor) -> torch.Tensor:
    # Stabilize the logarithm of the fused probabilities.
    logProbabilities = torch.log(fusedProbabilities.clamp(min=1e-12))
    # Return the foreground logit difference for the binary task.
    if (self.taskMode == "binary"):
      # Return the foreground minus background log-probability channel.
      return logProbabilities[:, 1:2, :, :] - logProbabilities[:, 0:1, :, :]
    # Return the log-probabilities as the multi-class logits.
    return logProbabilities

  # Raise the base-class contract error for the validation fit.
  def Fit(self, probabilityStack: np.ndarray, groundTruthMaps: np.ndarray) -> None:
    # Raise the contract error of the abstract fit.
    raise NotImplementedError("FusionMechanism subclasses must implement Fit.")

  # Raise the base-class contract error for the fusion prediction.
  def Predict(self, probabilityStack: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    # Raise the contract error of the abstract prediction.
    raise NotImplementedError("FusionMechanism subclasses must implement Predict.")

  # Return the empty parameter dictionary of a parameter-free mechanism.
  def GetParameters(self) -> Dict[str, Any]:
    # Return the empty default parameter dictionary.
    return {}


# Define the grid-searched weighted arithmetic-mean fusion mechanism.
class SoftVotingFusion(FusionMechanism):
  '''
  Weighted arithmetic-mean fusion with validation-optimized member weights.

  The member weights live on the probability simplex and are resolved by a
  deterministic grid search over every integer composition of the grid level
  count, maximizing the mean sample-level metric (StatMetric, computed per
  sample by the Phase1 metric block on the argmax of the fused probabilities)
  with the proximity to the uniform weighting as the tie-breaker; a
  WeightGridStep of zero disables the search and keeps the uniform weighting.
  '''

  # Declare the human-readable mechanism name.
  Name = "SoftVoting"

  # Grid-search the simplex weights that maximize the validation metric.
  def Fit(self, probabilityStack: np.ndarray, groundTruthMaps: np.ndarray) -> None:
    # Validate the stack and resolve its dimensions.
    stack, sampleCount, height, width = self.ValidateStack(probabilityStack)
    # Resolve the uniform reference weights of the search.
    uniformWeights = np.full(self.numMembers, 1.0 / max(self.numMembers, 1), dtype=np.float32)
    # Resolve the simplex grid step of the configuration.
    gridStep = float(ResolveScalarConfigValue(self.fusionConfig.get("WeightGridStep"), 0.05) or 0.0)
    # Allocate the candidate weight vectors.
    candidates = []
    # Enumerate the simplex grid when the step is usable.
    if ((gridStep > 0.0) and (gridStep <= 1.0)):
      # Resolve the integer level count of the grid.
      levelCount = max(int(round(1.0 / gridStep)), 1)
      # Iterate over every integer composition of the level count.
      for composition in EnumerateSimplexCompositions(self.numMembers, levelCount):
        # Convert the composition into the normalized weight vector.
        candidates.append(np.asarray(composition, dtype=np.float32) / float(levelCount))
    else:
      # Fall back to the single uniform weighting candidate.
      candidates.append(uniformWeights.copy())
    # Initialize the best score and weight trackers.
    bestScore = None
    # Initialize the best weight vector with the uniform fallback.
    bestWeights = uniformWeights.copy()
    # Initialize the best per-sample metric blocks.
    bestMetrics = []
    # Iterate over every candidate weight vector with a progress bar.
    for weights in tqdm(candidates, desc=f"SoftVoting weight grid ({len(candidates)})", leave=False):
      # Fuse the member probability maps with the candidate weights.
      fused = np.tensordot(weights, stack, axes=1)
      # Derive the fused label maps of the candidate.
      labelMaps = ComputeLabelMapsFromProbabilities(fused)
      # Compute the per-sample metric blocks of the candidate.
      sampleMetrics = ComputeSplitSampleMetrics(labelMaps, groundTruthMaps, self.classLabels, self.taskMode)
      # Resolve the mean sample-level metric of the candidate.
      meanMetric = MeanSplitMetric(sampleMetrics, self.statMetricKey)
      # Resolve the uniformity deviation of the candidate as the tie-breaker.
      deviation = float(np.max(np.abs(weights - uniformWeights)))
      # Assemble the sortable score tuple.
      score = (meanMetric, -deviation)
      # Keep the candidate when it strictly improves the score.
      if ((bestScore is None) or (score > bestScore)):
        # Store the improved score tuple.
        bestScore = score
        # Store the improved weight vector.
        bestWeights = weights.astype(np.float32)
        # Store the improved per-sample metric blocks.
        bestMetrics = sampleMetrics
    # Persist the resolved simplex weights.
    self.weights = bestWeights
    # Persist the searched candidate count.
    self.searchedCandidates = len(candidates)
    # Persist the best validation metric of the search.
    self.bestSearchMetric = float(bestScore[0]) if (bestScore is not None) else 0.0
    # Resolve the canonical mean validation Dice of the best weighting.
    valDice = MeanSplitMetric(bestMetrics, "Dice")
    # Record the single fit trajectory point of the grid search.
    self.fitHistory.append({"Epoch": 1, "Loss": "", "ValDice": valDice})
    # Report the resolved weights and the search size.
    fprint(
      f"SoftVoting: selected weights {[round(float(value), 4) for value in self.weights]} over {len(candidates)} simplex candidates (validation {self.statMetricKey} = {self.bestSearchMetric:.4f}).")

  # Fuse the stack with the resolved simplex weights.
  def Predict(self, probabilityStack: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    # Validate the stack and resolve its dimensions.
    stack, sampleCount, height, width = self.ValidateStack(probabilityStack)
    # Fuse the member probability maps with the learned weights.
    fused = np.tensordot(self.weights, stack, axes=1)
    # Renormalize the fused pixels to guard against rounding drift.
    fused = fused / np.maximum(fused.sum(axis=1, keepdims=True), 1e-12)
    # Return the fused probabilities without a label map override.
    return fused.astype(np.float32), None

  # Expose the resolved member weights and the search summary.
  def GetParameters(self) -> Dict[str, Any]:
    # Assemble the member name to weight mapping.
    weightMap = {memberName: float(weight) for (memberName, weight) in zip(self.memberNames, self.weights)}
    # Return the weight mapping and the search summary.
    return {"Weights"           : weightMap, "SearchMetric": self.statMetricKey,
            "WeightGridStep"    : float(ResolveScalarConfigValue(self.fusionConfig.get("WeightGridStep"), 0.05) or 0.0),
            "SearchedCandidates": int(self.searchedCandidates), "ValSearchMetric": float(self.bestSearchMetric)}


# Define the per-pixel majority-vote fusion mechanism.
class HardVotingFusion(FusionMechanism):
  '''
  Per-pixel majority-vote fusion over the member argmax maps.

  Every member votes per pixel for its argmax class; the fused label map is
  the majority class with ties broken by the highest summed member
  probability. The reported fused probabilities blend the per-pixel vote
  share with the member mean probability and force the majority class to
  dominate every pixel, so the downstream Phase1 conversion reproduces the
  vote outcome exactly.
  '''

  # Declare the human-readable mechanism name.
  Name = "HardVoting"

  # Record the validation agreement statistics of the vote.
  def Fit(self, probabilityStack: np.ndarray, groundTruthMaps: np.ndarray) -> None:
    # Validate the stack and resolve its dimensions.
    stack, sampleCount, height, width = self.ValidateStack(probabilityStack)
    # Resolve the member argmax maps of the validation stack.
    memberMaps = stack.argmax(axis=2)
    # Compute the unanimous pixel rate of the members.
    unanimousRate = float(np.mean(np.all(memberMaps == memberMaps[0:1], axis=0)))
    # Fuse the validation stack once for the summary statistics.
    fusedProbs, fusedMaps = self.Predict(probabilityStack)
    # Compute the per-sample metric blocks of the vote outcome.
    sampleMetrics = ComputeSplitSampleMetrics(fusedMaps, groundTruthMaps, self.classLabels, self.taskMode)
    # Persist the unanimous pixel rate for the parameter report.
    self.unanimousPixelRate = unanimousRate
    # Record the single fit trajectory point of the vote.
    self.fitHistory.append({"Epoch": 1, "Loss": "", "ValDice": MeanSplitMetric(sampleMetrics, "Dice")})
    # Report the unanimous agreement rate.
    fprint(f"HardVoting: unanimous member argmax agreement on {unanimousRate:.2%} of the validation pixels.")

  # Fuse the stack through the per-pixel majority vote.
  def Predict(self, probabilityStack: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    # Validate the stack and resolve its dimensions.
    stack, sampleCount, height, width = self.ValidateStack(probabilityStack)
    # Allocate the per-pixel vote counter over the class channels.
    votes = np.zeros((sampleCount, self.numChannels, height, width), dtype=np.float32)
    # Accumulate every member argmax vote per pixel.
    for memberIdx in range(self.numMembers):
      # Resolve the member argmax maps of the stack.
      memberMaps = stack[memberIdx].argmax(axis=1)
      # Add one vote per pixel into the matching class channel.
      for classIdx in range(self.numChannels):
        # Accumulate the vote count of the current class channel.
        votes[:, classIdx, :, :] += (memberMaps == classIdx).astype(np.float32)
    # Resolve the mean member probabilities for the tie-breaker.
    meanProbabilities = stack.mean(axis=0)
    # Break the vote ties by the highest summed member probability.
    voteScores = votes + (0.5 * meanProbabilities)
    # Resolve the fused majority label maps.
    fusedMaps = voteScores.argmax(axis=1).astype(np.int64)
    # Blend the per-pixel vote share with the member mean probability.
    fused = (0.5 * (votes / max(self.numMembers, 1))) + (0.5 * meanProbabilities)
    # Resolve the pixel coordinate index vectors of the scatter.
    rowIndices = np.arange(sampleCount)[:, None, None]
    # Resolve the height index vector of the scatter.
    heightIndices = np.arange(height)[None, :, None]
    # Resolve the width index vector of the scatter.
    widthIndices = np.arange(width)[None, None, :]
    # Force the majority class probability to dominate every pixel.
    fused[rowIndices, fusedMaps, heightIndices, widthIndices] = np.maximum(
      fused[rowIndices, fusedMaps, heightIndices, widthIndices], 1.0 - 1e-6)
    # Renormalize the fused pixels back into a proper simplex.
    fused = fused / np.maximum(fused.sum(axis=1, keepdims=True), 1e-12)
    # Resolve the pixels where the blend disagrees with the vote winner.
    mismatch = (fused.argmax(axis=1) != fusedMaps)
    # Repair the rare degenerate pixels with an exact one-hot assignment.
    if (mismatch.any()):
      # Collect the mismatching pixel coordinates.
      mismatchPixels = np.argwhere(mismatch)
      # Resolve the row index vector of the repairs.
      repairRows = mismatchPixels[:, 0]
      # Resolve the height index vector of the repairs.
      repairHeights = mismatchPixels[:, 1]
      # Resolve the width index vector of the repairs.
      repairWidths = mismatchPixels[:, 2]
      # Resolve the winning class of every repaired pixel.
      repairClasses = fusedMaps[repairRows, repairHeights, repairWidths]
      # Zero the repaired pixel rows of the blend.
      fused[repairRows, :, repairHeights, repairWidths] = 0.0
      # Write the one-hot winner into every repaired pixel row.
      fused[repairRows, repairClasses, repairHeights, repairWidths] = 1.0
    # Return the fused probabilities and the majority label maps.
    return fused.astype(np.float32), fusedMaps

  # Report the tie-breaking rule and the agreement statistics.
  def GetParameters(self) -> Dict[str, Any]:
    # Return the tie-breaker documentation and the unanimous rate.
    return {"TieBreaker"        : "highest summed member probability per pixel",
            "UnanimousPixelRate": float(getattr(self, "unanimousPixelRate", float("nan")))}


# Define the geometric-mean fusion mechanism in the log-probability space.
class GeometricMeanFusion(FusionMechanism):
  '''
  Geometric-mean fusion computed in the log-probability space.

  The fused probability is proportional to the exponential of the mean of the
  member log-probabilities, which sharpens consensus pixels and dampens
  outlier members that assign near-zero probability to a consensus class.
  '''

  # Declare the human-readable mechanism name.
  Name = "GeometricMean"

  # Record the uniform-weight validation statistics of the log-space fusion.
  def Fit(self, probabilityStack: np.ndarray, groundTruthMaps: np.ndarray) -> None:
    # Fuse the validation stack once for the summary statistics.
    fusedProbs, _ = self.Predict(probabilityStack)
    # Compute the per-sample metric blocks of the fused validation maps.
    sampleMetrics = ComputeSplitSampleMetrics(ComputeLabelMapsFromProbabilities(fusedProbs), groundTruthMaps,
                                              self.classLabels, self.taskMode)
    # Record the single fit trajectory point of the parameter-free fusion.
    self.fitHistory.append({"Epoch": 1, "Loss": "", "ValDice": MeanSplitMetric(sampleMetrics, "Dice")})
    # Report the completed no-op fit.
    fprint(
      f"GeometricMean: uniform log-space fusion configured (validation Dice = {self.fitHistory[0]['ValDice']:.4f}).")

  # Fuse the stack through the mean of the member log-probabilities.
  def Predict(self, probabilityStack: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    # Validate the stack and resolve its dimensions.
    stack, sampleCount, height, width = self.ValidateStack(probabilityStack)
    # Clamp the probabilities away from zero for the logarithm.
    clamped = np.clip(stack, 1e-12, 1.0)
    # Average the log-probabilities over the members.
    logMean = np.log(clamped).mean(axis=0)
    # Exponentiate the stabilized log-mean back into the probability domain.
    fused = np.exp(logMean - logMean.max(axis=1, keepdims=True))
    # Renormalize the fused pixels into a proper simplex.
    fused = fused / np.maximum(fused.sum(axis=1, keepdims=True), 1e-12)
    # Return the fused probabilities without a label map override.
    return fused.astype(np.float32), None

  # Report the uniform weighting of the geometric mean.
  def GetParameters(self) -> Dict[str, Any]:
    # Resolve the uniform member weight.
    uniformWeight = 1.0 / max(self.numMembers, 1)
    # Map every member name to the uniform weight.
    return {"Weights": {memberName: uniformWeight for memberName in self.memberNames}}


# Define the Borda-count rank fusion mechanism over the member class rankings.
class RankBordaFusion(FusionMechanism):
  '''
  Borda-count rank fusion over the per-member per-pixel class rankings.

  Every member ranks the class channels by probability at every pixel; class
  c earns (C - rank) Borda points per member. The normalized per-pixel point
  totals form the fused probabilities, which keeps the mechanism robust to
  member calibration differences because only the ordinal information fuses.
  '''

  # Declare the human-readable mechanism name.
  Name = "RankBorda"

  # Record the rank-fusion validation statistics.
  def Fit(self, probabilityStack: np.ndarray, groundTruthMaps: np.ndarray) -> None:
    # Fuse the validation stack once for the summary statistics.
    fusedProbs, _ = self.Predict(probabilityStack)
    # Compute the per-sample metric blocks of the fused validation maps.
    sampleMetrics = ComputeSplitSampleMetrics(ComputeLabelMapsFromProbabilities(fusedProbs), groundTruthMaps,
                                              self.classLabels, self.taskMode)
    # Record the single fit trajectory point of the parameter-free fusion.
    self.fitHistory.append({"Epoch": 1, "Loss": "", "ValDice": MeanSplitMetric(sampleMetrics, "Dice")})
    # Report the completed no-op fit.
    fprint(f"RankBorda: Borda rank fusion configured (validation Dice = {self.fitHistory[0]['ValDice']:.4f}).")

  # Fuse the stack through the per-member Borda point totals.
  def Predict(self, probabilityStack: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    # Validate the stack and resolve its dimensions.
    stack, sampleCount, height, width = self.ValidateStack(probabilityStack)
    # Allocate the per-pixel Borda point accumulator.
    points = np.zeros((sampleCount, self.numChannels, height, width), dtype=np.float32)
    # Resolve the pixel coordinate index vectors of the rank scatter.
    sampleIndices = np.arange(sampleCount)[:, None, None, None]
    # Resolve the height index vector of the rank scatter.
    heightIndices = np.arange(height)[None, None, :, None]
    # Resolve the width index vector of the rank scatter.
    widthIndices = np.arange(width)[None, None, None, :]
    # Iterate over every member of the stack.
    for memberIdx in range(self.numMembers):
      # Resolve the descending class order per pixel of the member.
      order = np.argsort(-stack[memberIdx], axis=1, kind="stable")
      # Allocate the rank position array of the member.
      ranks = np.empty_like(order)
      # Scatter the rank positions into the rank array.
      ranks[sampleIndices, order, heightIndices, widthIndices] = np.arange(self.numChannels)[
        None, :, None, None].astype(np.int64)
      # Accumulate the Borda points of the member (the top rank earns C points).
      points += (self.numChannels - ranks).astype(np.float32)
    # Normalize the point totals into a per-pixel probability simplex.
    fused = points / np.maximum(points.sum(axis=1, keepdims=True), 1e-12)
    # Return the fused probabilities without a label map override.
    return fused.astype(np.float32), None

  # Report the Borda scoring rule of the mechanism.
  def GetParameters(self) -> Dict[str, Any]:
    # Return the scoring rule documentation.
    return {"Scoring": "class c earns (C - rank) Borda points per member per pixel"}


# Define the 1x1-convolution stacking meta-learner over the member channels.
class StackingFusion(FusionMechanism):
  '''
  Stacking fusion through a per-pixel 1x1-convolution meta-learner.

  The meta-learner is a plain torch nn.Conv2d(members x channels, channels,
  kernel_size=1) over the stacked member-major probability channels: every
  output class score is a per-pixel linear combination of all member class
  probabilities, so the stacker can re-weight members per class and per
  pixel. It is trained on the validation split with the CrossEntropy
  objective of the Phase1 loss registry on the integer label maps (the
  multi-class head consumes the raw conv scores; the binary head consumes
  the foreground-minus-background score difference).
  '''

  # Declare the human-readable mechanism name.
  Name = "Stacking"

  # Train the 1x1-convolution meta-learner on the validation stack.
  def Fit(self, probabilityStack: np.ndarray, groundTruthMaps: np.ndarray) -> None:
    # Validate the stack and resolve its dimensions.
    stack, sampleCount, height, width = self.ValidateStack(probabilityStack)
    # Resolve the stacking hyperparameter section.
    hyperConfig = self.fusionConfig.get("Stacking", {}) or {}
    # Resolve the training epochs of the stacker.
    epochs = int(ResolveScalarConfigValue(hyperConfig.get("Epochs"), 40) or 40)
    # Resolve the learning rate of the stacker.
    learningRate = float(ResolveScalarConfigValue(hyperConfig.get("LearningRate"), 0.01) or 0.01)
    # Resolve the weight decay of the stacker.
    weightDecay = float(ResolveScalarConfigValue(hyperConfig.get("WeightDecay"), 0.0001) or 0.0)
    # Resolve the minibatch size of the stacker.
    batchSize = int(ResolveScalarConfigValue(hyperConfig.get("BatchSize"), 8) or 8)
    # Resolve the deterministic training seed of the stacker.
    seed = int(ResolveScalarConfigValue(hyperConfig.get("Seed"), 42) or 42)
    # Seed every generator for the deterministic stacker fit.
    SeedEverything(seed)
    # Build the member-major validation feature tensor.
    featureTensor = self.BuildFeatureTensor(stack)
    # Convert the ground-truth label maps into the target tensor.
    targetTensor = torch.from_numpy(np.asarray(groundTruthMaps, dtype=np.int64))
    # Instantiate the 1x1-convolution meta-learner over the member channels.
    self.conv = torch.nn.Conv2d(self.numMembers * self.numChannels, self.numChannels, kernel_size=1).to(self.device)
    # Resolve the CrossEntropy objective of the Phase1 loss registry.
    criterion = BuildSegmentationLoss("CrossEntropy", self.modelNumClasses, self.taskMode)
    # Build the AdamW optimizer with the configured settings.
    optimizer = torch.optim.AdamW(self.conv.parameters(), lr=learningRate, weight_decay=weightDecay)
    # Reset the fit trajectory before the epoch loop.
    self.fitHistory = []
    # Mark the mechanism as trainable for the parameter report.
    self.trainable = True
    # Iterate over the stacking training epochs with a progress bar.
    for epoch in tqdm(range(epochs), desc=f"Fitting Stacking ({epochs} epochs)", leave=False):
      # Resolve the deterministic epoch permutation of the samples.
      permutation = torch.randperm(sampleCount)
      # Initialize the epoch loss accumulator.
      lossSum = 0.0
      # Initialize the epoch sample counter.
      sampleCounter = 0
      # Iterate over the shuffled minibatches of the epoch.
      for startIdx in range(0, sampleCount, batchSize):
        # Slice the batch indices of the current minibatch.
        batchIndices = permutation[startIdx:(startIdx + batchSize)]
        # Slice the batch features.
        batchFeatures = featureTensor[batchIndices].to(self.device)
        # Slice the batch targets.
        batchTargets = targetTensor[batchIndices].to(self.device)
        # Run the per-pixel convolution over the stacked member channels.
        scores = self.conv(batchFeatures)
        # Convert the scores into the loss input of the registry objective.
        lossInput = self.ScoresToLossInput(scores)
        # Compute the configured CrossEntropy loss on the integer label maps.
        loss = criterion(lossInput, batchTargets)
        # Reset the accumulated gradients.
        optimizer.zero_grad(set_to_none=True)
        # Backpropagate the batch loss.
        loss.backward()
        # Perform one optimizer step.
        optimizer.step()
        # Accumulate the batch-weighted loss.
        lossSum += float(loss.item()) * len(batchIndices)
        # Accumulate the consumed sample count.
        sampleCounter += len(batchIndices)
      # Fuse the full validation stack once per epoch for the trajectory.
      with torch.no_grad():
        # Resolve the epoch fused validation probabilities.
        fusedValidation = self.ScoresToProbabilities(self.conv(featureTensor.to(self.device)))
      # Derive the epoch fused validation label maps.
      valLabelMaps = fusedValidation.argmax(dim=1).cpu().numpy()
      # Compute the per-sample metric blocks of the epoch.
      valMetrics = ComputeSplitSampleMetrics(valLabelMaps, groundTruthMaps, self.classLabels, self.taskMode)
      # Record the epoch trajectory point.
      self.fitHistory.append(
        {"Epoch": epoch + 1, "Loss": lossSum / max(sampleCounter, 1), "ValDice": MeanSplitMetric(valMetrics, "Dice")})
    # Switch the stacker into evaluation mode for the downstream inference.
    self.conv.eval()
    # Report the completed stacker fit.
    fprint(
      f"Stacking: 1x1-convolution meta-learner trained for {epochs} epochs (final validation Dice = {self.fitHistory[-1]['ValDice']:.4f}).")

  # Convert the conv scores into the loss input of the registry objective.
  def ScoresToLossInput(self, scores: torch.Tensor) -> torch.Tensor:
    # Return the foreground score difference for the binary task.
    if (self.taskMode == "binary"):
      # Return the foreground minus background score channel.
      return scores[:, 1:2, :, :] - scores[:, 0:1, :, :]
    # Return the raw multi-class scores as the logits.
    return scores

  # Convert the conv scores into canonical fused probabilities.
  def ScoresToProbabilities(self, scores: torch.Tensor) -> torch.Tensor:
    # Stabilize the softmax by subtracting the per-pixel maximum.
    shifted = scores - scores.max(dim=1, keepdim=True).values
    # Exponentiate the shifted scores.
    exponentials = torch.exp(shifted)
    # Normalize the exponentials into the per-pixel class probabilities.
    return exponentials / exponentials.sum(dim=1, keepdim=True).clamp(min=1e-12)

  # Fuse the stack through the trained 1x1-convolution meta-learner.
  def Predict(self, probabilityStack: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    # Guard against an unfitted stacker.
    if (not hasattr(self, "conv")):
      # Raise the actionable unfitted-state error.
      raise RuntimeError("StackingFusion.Predict was called before Fit.")
    # Validate the stack and resolve its dimensions.
    stack, sampleCount, height, width = self.ValidateStack(probabilityStack)
    # Build the member-major prediction feature tensor.
    featureTensor = self.BuildFeatureTensor(stack)
    # Run the per-pixel convolution under the inference mode.
    with torch.no_grad():
      # Resolve the raw conv scores of the split.
      scores = self.conv(featureTensor.to(self.device))
      # Convert the scores into the canonical fused probabilities.
      fused = self.ScoresToProbabilities(scores)
    # Return the fused probabilities without a label map override.
    return fused.cpu().numpy().astype(np.float32), None

  # Expose the convolution architecture and the learned weight norms.
  def GetParameters(self) -> Dict[str, Any]:
    # Guard against an unfitted stacker.
    if (not hasattr(self, "conv")):
      # Return the empty parameter dictionary.
      return {}
    # Resolve the learned convolution weights in the (out, in) layout.
    weights = self.conv.weight.detach().cpu().numpy().reshape(self.numChannels, self.numMembers * self.numChannels)
    # Resolve the learned convolution bias.
    bias = self.conv.bias.detach().cpu().numpy()
    # Allocate the per-member weight block norm mapping.
    memberNorms = {}
    # Iterate over every member of the stack.
    for (memberIdx, memberName) in enumerate(self.memberNames):
      # Slice the member channel block of the weight matrix.
      block = weights[:, (memberIdx * self.numChannels):((memberIdx + 1) * self.numChannels)]
      # Store the L2 norm of the member channel block.
      memberNorms[memberName] = float(np.linalg.norm(block))
    # Return the architecture and the learned norm summary.
    return {"Architecture": "nn.Conv2d(members x channels, channels, kernel_size=1)",
            "InChannels"  : int(self.numMembers * self.numChannels), "OutChannels": int(self.numChannels),
            "KernelSize"  : 1, "WeightL2Norm": float(np.linalg.norm(weights)),
            "BiasL2Norm"  : float(np.linalg.norm(bias)), "PerMemberWeightL2Norm": memberNorms,
            "FinalValDice": float(self.fitHistory[-1]["ValDice"]) if (self.fitHistory) else float("nan")}


# Define the Squeeze-and-Excitation attention gate over the member channels.
class SEAttentionGate(torch.nn.Module):
  '''
  Squeeze-and-Excitation gate over the stacked member probability channels.

  The stacked member-major probability channels (M x C) are squeezed by the
  global average pool over the spatial dimensions; the bottleneck multilayer
  perceptron with a sigmoid output produces one gate per member and class
  channel; the gated channels are summed over the members and renormalized
  into the fused per-pixel class probabilities.
  '''

  # Initialize the excitation bottleneck over the member class channels.
  def __init__(self, numMembers: int, numChannels: int, hiddenReduction: int) -> None:
    # Call the parent neural network module constructor.
    super(SEAttentionGate, self).__init__()
    # Persist the member count for the forward reshape.
    self.numMembers = int(numMembers)
    # Persist the class channel count for the forward reshape.
    self.numChannels = int(numChannels)
    # Resolve the total member-class channel count.
    channelCount = self.numMembers * self.numChannels
    # Resolve the bottleneck width with a minimum of one unit.
    hiddenUnits = max(channelCount // max(hiddenReduction, 1), 1)
    # Create the squeeze-and-excitation bottleneck gate.
    self.excitation = torch.nn.Sequential(
      torch.nn.Linear(channelCount, hiddenUnits),
      torch.nn.ReLU(inplace=True),
      torch.nn.Linear(hiddenUnits, channelCount),
      torch.nn.Sigmoid(),
    )
    # Persist the resolved bottleneck width for the reports.
    self.hiddenUnits = int(hiddenUnits)

  # Gate the member channels and aggregate them into fused probabilities.
  def forward(self, features: torch.Tensor) -> torch.Tensor:
    # Resolve the batch size of the feature tensor.
    batchSize = int(features.shape[0])
    # Resolve the spatial dimensions of the feature tensor.
    height = int(features.shape[2])
    # Resolve the spatial width of the feature tensor.
    width = int(features.shape[3])
    # Squeeze the member channels by the global average pool.
    descriptor = features.mean(dim=(2, 3))
    # Resolve the sigmoid channel gates through the excitation path.
    gates = self.excitation(descriptor)
    # Re-scale every member-class channel by its gate.
    gated = features * gates.unsqueeze(-1).unsqueeze(-1)
    # Aggregate the gated channels over the members.
    aggregated = gated.reshape(batchSize, self.numMembers, self.numChannels, height, width).sum(dim=1)
    # Renormalize the aggregated pixels into valid probabilities.
    return aggregated / aggregated.sum(dim=1, keepdim=True).clamp(min=1e-12)


# Define the learned Squeeze-and-Excitation attention fusion mechanism.
class SEAttentionFusion(FusionMechanism):
  '''
  Learned Squeeze-and-Excitation attention fusion of the member probabilities.

  The mechanism trains one SEAttentionGate on the validation stack with the
  CrossEntropy objective of the Phase1 loss registry applied to the log of
  the gated fused probabilities against the integer label maps; the learned
  gates re-scale every member class probability channel before the weighted
  member sum, so the fusion attends over members and classes instead of
  using fixed weights.
  '''

  # Declare the human-readable mechanism name.
  Name = "SEAttention"

  # Train the SE attention gate on the validation stack.
  def Fit(self, probabilityStack: np.ndarray, groundTruthMaps: np.ndarray) -> None:
    # Validate the stack and resolve its dimensions.
    stack, sampleCount, height, width = self.ValidateStack(probabilityStack)
    # Resolve the SE-attention hyperparameter section.
    hyperConfig = self.fusionConfig.get("SEAttention", {}) or {}
    # Resolve the bottleneck reduction ratio of the gate.
    hiddenReduction = int(ResolveScalarConfigValue(hyperConfig.get("HiddenReduction"), 4) or 4)
    # Resolve the training epochs of the gate.
    epochs = int(ResolveScalarConfigValue(hyperConfig.get("Epochs"), 200) or 200)
    # Resolve the learning rate of the gate.
    learningRate = float(ResolveScalarConfigValue(hyperConfig.get("LearningRate"), 0.01) or 0.01)
    # Resolve the weight decay of the gate.
    weightDecay = float(ResolveScalarConfigValue(hyperConfig.get("WeightDecay"), 0.0001) or 0.0)
    # Resolve the minibatch size of the gate.
    batchSize = int(ResolveScalarConfigValue(hyperConfig.get("BatchSize"), 256) or 256)
    # Resolve the deterministic training seed of the gate.
    seed = int(ResolveScalarConfigValue(hyperConfig.get("Seed"), 42) or 42)
    # Seed every generator for the deterministic gate fit.
    SeedEverything(seed)
    # Build the member-major validation feature tensor.
    featureTensor = self.BuildFeatureTensor(stack)
    # Convert the ground-truth label maps into the target tensor.
    targetTensor = torch.from_numpy(np.asarray(groundTruthMaps, dtype=np.int64))
    # Instantiate the squeeze-and-excitation gate over the member channels.
    self.gate = SEAttentionGate(self.numMembers, self.numChannels, hiddenReduction).to(self.device)
    # Resolve the CrossEntropy objective of the Phase1 loss registry.
    criterion = BuildSegmentationLoss("CrossEntropy", self.modelNumClasses, self.taskMode)
    # Build the AdamW optimizer with the configured settings.
    optimizer = torch.optim.AdamW(self.gate.parameters(), lr=learningRate, weight_decay=weightDecay)
    # Cache the validation feature tensor for the gate reporting.
    self.validationFeatureTensor = featureTensor
    # Reset the fit trajectory before the epoch loop.
    self.fitHistory = []
    # Mark the mechanism as trainable for the parameter report.
    self.trainable = True
    # Iterate over the gate training epochs with a progress bar.
    for epoch in tqdm(range(epochs), desc=f"Fitting SEAttention ({epochs} epochs)", leave=False):
      # Resolve the deterministic epoch permutation of the samples.
      permutation = torch.randperm(sampleCount)
      # Initialize the epoch loss accumulator.
      lossSum = 0.0
      # Initialize the epoch sample counter.
      sampleCounter = 0
      # Iterate over the shuffled minibatches of the epoch.
      for startIdx in range(0, sampleCount, batchSize):
        # Slice the batch indices of the current minibatch.
        batchIndices = permutation[startIdx:(startIdx + batchSize)]
        # Slice the batch features.
        batchFeatures = featureTensor[batchIndices].to(self.device)
        # Slice the batch targets.
        batchTargets = targetTensor[batchIndices].to(self.device)
        # Resolve the gated fused batch probabilities.
        fused = self.gate(batchFeatures)
        # Convert the fused probabilities into the loss input.
        lossInput = self.ProbabilitiesToLossInput(fused)
        # Compute the configured CrossEntropy loss on the integer label maps.
        loss = criterion(lossInput, batchTargets)
        # Reset the accumulated gradients.
        optimizer.zero_grad(set_to_none=True)
        # Backpropagate the batch loss.
        loss.backward()
        # Perform one optimizer step.
        optimizer.step()
        # Accumulate the batch-weighted loss.
        lossSum += float(loss.item()) * len(batchIndices)
        # Accumulate the consumed sample count.
        sampleCounter += len(batchIndices)
      # Fuse the full validation stack once per epoch for the trajectory.
      with torch.no_grad():
        # Resolve the epoch fused validation probabilities.
        fusedValidation = self.gate(featureTensor.to(self.device))
      # Derive the epoch fused validation label maps.
      valLabelMaps = fusedValidation.argmax(dim=1).cpu().numpy()
      # Compute the per-sample metric blocks of the epoch.
      valMetrics = ComputeSplitSampleMetrics(valLabelMaps, groundTruthMaps, self.classLabels, self.taskMode)
      # Record the epoch trajectory point.
      self.fitHistory.append(
        {"Epoch": epoch + 1, "Loss": lossSum / max(sampleCounter, 1), "ValDice": MeanSplitMetric(valMetrics, "Dice")})
    # Switch the gate into evaluation mode for the downstream inference.
    self.gate.eval()
    # Report the completed gate fit.
    fprint(
      f"SEAttention: squeeze-and-excitation gate trained for {epochs} epochs (final validation Dice = {self.fitHistory[-1]['ValDice']:.4f}).")

  # Fuse the stack through the trained SE attention gate.
  def Predict(self, probabilityStack: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    # Guard against an unfitted gate.
    if (not hasattr(self, "gate")):
      # Raise the actionable unfitted-state error.
      raise RuntimeError("SEAttentionFusion.Predict was called before Fit.")
    # Validate the stack and resolve its dimensions.
    stack, sampleCount, height, width = self.ValidateStack(probabilityStack)
    # Build the member-major prediction feature tensor.
    featureTensor = self.BuildFeatureTensor(stack)
    # Run the gated fusion under the inference mode.
    with torch.no_grad():
      # Resolve the gated fused probabilities of the split.
      fused = self.gate(featureTensor.to(self.device))
    # Return the fused probabilities without a label map override.
    return fused.cpu().numpy().astype(np.float32), None

  # Expose the gate architecture and the mean learned gates per member.
  def GetParameters(self) -> Dict[str, Any]:
    # Guard against an unfitted gate.
    if (not hasattr(self, "gate")):
      # Return the empty parameter dictionary.
      return {}
    # Guard against a missing cached validation feature tensor.
    if (not hasattr(self, "validationFeatureTensor")):
      # Return the empty parameter dictionary.
      return {}
    # Resolve the mean gates over the validation samples under inference mode.
    with torch.no_grad():
      # Squeeze the cached validation features into the descriptor matrix.
      descriptor = self.validationFeatureTensor.to(self.device).mean(dim=(2, 3))
      # Run the excitation path on the validation descriptors.
      gates = self.gate.excitation(descriptor).cpu().numpy()
    # Reshape the gates into the (N, M, C) member-class layout.
    gateTensor = gates.reshape(-1, self.numMembers, self.numChannels)
    # Average the gates over the validation samples.
    meanGates = gateTensor.mean(axis=0)
    # Allocate the member-keyed mean gate dictionary.
    gateDictionary = {}
    # Iterate over every member of the stack.
    for (memberIdx, memberName) in enumerate(self.memberNames):
      # Map every class channel to its mean gate value.
      gateDictionary[memberName] = {str(classIdx): round(float(meanGates[memberIdx, classIdx]), 6) for classIdx in
                                    range(self.numChannels)}
    # Return the architecture and the mean gate summary.
    return {"Architecture": "global average pool -> Linear -> ReLU -> Linear -> Sigmoid gate -> weighted member sum",
            "HiddenUnits" : int(self.gate.hiddenUnits), "MeanGates": gateDictionary,
            "FinalValDice": float(self.fitHistory[-1]["ValDice"]) if (self.fitHistory) else float("nan")}


# List every supported fusion mechanism name of the study.
def ListSupportedMechanisms() -> List[str]:
  # Return the six configured mechanism names in their canonical order.
  return ["SoftVoting", "HardVoting", "GeometricMean", "RankBorda", "Stacking", "SEAttention"]


# Construct one fusion mechanism by its configured name.
def BuildFusionMechanism(mechanismName: str, memberNames: List[str], numChannels: int, modelNumClasses: int,
                         taskMode: str, classLabels: List[int], fusionConfig: Dict[str, Any], statMetricKey: str,
                         device: str) -> FusionMechanism:
  # Map every supported mechanism name to its constructor.
  mechanismMap = {
    "SoftVoting"   : SoftVotingFusion,
    "HardVoting"   : HardVotingFusion,
    "GeometricMean": GeometricMeanFusion,
    "RankBorda"    : RankBordaFusion,
    "Stacking"     : StackingFusion,
    "SEAttention"  : SEAttentionFusion,
  }
  # Fail loudly on an unknown mechanism name.
  if (mechanismName not in mechanismMap):
    # Raise the actionable mechanism error.
    raise ValueError(
      f"Unknown fusion mechanism \"{mechanismName}\". Available: {', '.join(ListSupportedMechanisms())}.")
  # Construct the requested mechanism with the shared arguments.
  return mechanismMap[mechanismName](memberNames, numChannels, modelNumClasses, taskMode, classLabels, fusionConfig,
                                     statMetricKey, device)


# Write the fit trajectory CSV of one mechanism.
def WriteFitTrajectoryCsv(filePath: str, fitHistory: List[Dict[str, Any]]) -> None:
  # Open the trajectory CSV for writing.
  with open(filePath, "w", newline="") as csvFile:
    # Create the CSV writer of the trajectory table.
    csvWriter = csv.writer(csvFile)
    # Write the header row of the trajectory table.
    csvWriter.writerow(["Epoch", "Loss", "ValDice"])
    # Iterate over every trajectory record.
    for record in fitHistory:
      # Write the trajectory row aligned with the header.
      csvWriter.writerow([record.get("Epoch", ""), record.get("Loss", ""), record.get("ValDice", "")])


# Write the learned fusion parameters JSON of one mechanism.
def WriteLearnedFusionParametersJson(filePath: str, mechanismName: str, mechanism: FusionMechanism) -> None:
  # Resolve the learned parameter dictionary of the mechanism.
  parameters = mechanism.GetParameters()
  # Resolve the final validation Dice of the trajectory.
  finalValDice = float(mechanism.fitHistory[-1]["ValDice"]) if (mechanism.fitHistory) else float("nan")
  # Assemble the parameter payload with the CamelCase keys.
  payload = {"Mechanism": mechanismName, "Trainable": bool(mechanism.trainable),
             "FitEpochs": int(len(mechanism.fitHistory)), "FinalValDice": finalValDice, "Parameters": parameters}
  # Open the parameter JSON for writing.
  with open(filePath, "w") as jsonFile:
    # Dump the payload with the numpy-safe encoder.
    json.dump(payload, jsonFile, indent=4, cls=NumpyEncoder)


# Read the per-sample Dice column of one exported detailed predictions table.
def ReadPerSampleDiceFromDetailedCsv(filePath: str) -> List[float]:
  # Allocate the index and dice pair collector.
  rows = []
  # Open the detailed predictions table for reading.
  with open(filePath, "r", newline="") as csvFile:
    # Create the dictionary CSV reader.
    csvReader = csv.DictReader(csvFile)
    # Iterate over every per-sample record of the table.
    for row in csvReader:
      # Collect the sample index and its Dice value.
      rows.append((int(row["Index"]), float(row["Dice"])))
  # Sort the rows by the sample index to restore the loader order.
  rows = sorted(rows, key=lambda item: item[0])
  # Return the ordered per-sample Dice values.
  return [diceValue for (_, diceValue) in rows]


# Compute the pairwise member agreement matrix of the argmax label maps.
def ComputeMemberAgreementMatrix(memberLabelMaps: np.ndarray, classLabels: List[int], taskMode: str) -> np.ndarray:
  # Resolve the member count of the label map stack.
  memberCount = int(memberLabelMaps.shape[0])
  # Allocate the symmetric agreement matrix.
  agreementMatrix = np.zeros((memberCount, memberCount), dtype=np.float64)
  # Iterate over the upper triangle of the member pairs.
  for rowIdx in range(memberCount):
    # Iterate over the column members of the upper triangle.
    for colIdx in range(rowIdx, memberCount):
      # Compute the per-sample metric blocks of the member pair.
      sampleMetrics = ComputeSplitSampleMetrics(memberLabelMaps[rowIdx], memberLabelMaps[colIdx], classLabels, taskMode)
      # Resolve the mean per-sample pixel IoU agreement of the pair.
      agreementValue = MeanSplitMetric(sampleMetrics, "IoU")
      # Store the agreement value symmetrically.
      agreementMatrix[rowIdx, colIdx] = agreementValue
      # Mirror the agreement value into the lower triangle.
      agreementMatrix[colIdx, rowIdx] = agreementValue
  # Return the member agreement matrix.
  return agreementMatrix


# Build one sample-level pairwise comparison record against the best member.
def BuildPairwiseComparisonRecord(mechanismName: str, mechanismSampleDice: List[float], bestMemberName: str,
                                  bestMemberSampleDice: List[float], pairwiseBootstrapSamples: int, alpha: float,
                                  statisticsSeed: int) -> Dict[str, Any]:
  # Convert the mechanism per-sample Dice values into an array.
  mechanismArray = np.asarray(mechanismSampleDice, dtype=np.float64)
  # Convert the member per-sample Dice values into an array.
  memberArray = np.asarray(bestMemberSampleDice, dtype=np.float64)
  # Fail loudly on a misaligned sample count.
  if (mechanismArray.shape != memberArray.shape):
    # Raise the actionable alignment error.
    raise ValueError(
      f"The mechanism \"{mechanismName}\" exported {mechanismArray.size} Test samples but the best member carries {memberArray.size}; the paired comparison requires identical samples.")
  # Resolve the binarized per-sample correctness of the mechanism.
  mechanismCorrect = (mechanismArray >= 0.5).astype(int).tolist()
  # Resolve the binarized per-sample correctness of the best member.
  memberCorrect = (memberArray >= 0.5).astype(int).tolist()
  # Build the all-ones target so the helper correctness rule reduces to the correctness indicators.
  onesVector = np.ones(len(memberArray), dtype=int).tolist()
  # Run the sample-level McNemar test on the paired correctness vectors.
  mcnemarRecord = McnemarTest(onesVector, mechanismCorrect, memberCorrect)
  # Resolve the paired per-sample Dice differences.
  differences = mechanismArray - memberArray
  # Bootstrap the mean Dice delta over the shared samples.
  deltaInterval = BootstrapConfidenceInterval(differences.tolist(), nBoot=pairwiseBootstrapSamples, alpha=alpha,
                                              seed=statisticsSeed)
  # Resolve whether the delta interval excludes zero.
  intervalExcludesZero = bool((deltaInterval["low"] > 0.0) or (deltaInterval["high"] < 0.0))
  # Assemble the pairwise comparison record with the CamelCase keys.
  return {
    "Mechanism"               : mechanismName,
    "BestMember"              : bestMemberName,
    "MechanismTestMeanDice"   : float(np.mean(mechanismArray)),
    "BestMemberTestMeanDice"  : float(np.mean(memberArray)),
    "DiceDelta"               : float(deltaInterval["estimate"]),
    "DiceDeltaCiLow"          : float(deltaInterval["low"]),
    "DiceDeltaCiHigh"         : float(deltaInterval["high"]),
    "DiceDeltaCiExcludesZero" : intervalExcludesZero,
    "McNemarChi2"             : float(mcnemarRecord["chi2"]),
    "McNemarPValue"           : float(mcnemarRecord["pValue"]),
    "MechanismCorrectSamples" : int(sum(mechanismCorrect)),
    "BestMemberCorrectSamples": int(sum(memberCorrect)),
    "MechanismOnlyCorrect"    : int(np.sum((np.asarray(mechanismCorrect) == 1) & (np.asarray(memberCorrect) == 0))),
    "BestMemberOnlyCorrect"   : int(np.sum((np.asarray(mechanismCorrect) == 0) & (np.asarray(memberCorrect) == 1))),
    "PairedBootstrapSamples"  : int(deltaInterval["nBoot"]),
  }


# Write the aggregated mechanism comparison CSV of the study.
def WriteFusionComparisonCsv(filePath: str, mechanismRecords: List[Dict[str, Any]]) -> None:
  # Open the comparison CSV for writing.
  with open(filePath, "w", newline="") as csvFile:
    # Create the CSV writer of the comparison table.
    csvWriter = csv.writer(csvFile)
    # Write the header row of the comparison table.
    csvWriter.writerow(
      ["Mechanism", "TestMeanDice", "TestMeanIoU", "TestWeightedF1", "TestMeanBoundaryF1", "TestMeanDiceCiLow",
       "TestMeanDiceCiHigh", "TestMeanDiceBootstrapSamples"])
    # Iterate over every successful mechanism record.
    for record in mechanismRecords:
      # Write the comparison row of the current mechanism.
      csvWriter.writerow([record["Mechanism"], record["TestMeanDice"], record["TestMeanIoU"], record["TestWeightedF1"],
                          record["TestMeanBoundaryF1"], record["TestMeanDiceCiLow"], record["TestMeanDiceCiHigh"],
                          record["TestMeanDiceBootstrapSamples"]])


# Plot the mechanism comparison bar chart with the bootstrap whiskers.
def PlotFusionComparisonFigure(filePath: str, mechanismRecords: List[Dict[str, Any]], bestMemberName: str,
                               bestMemberTestMeanDice: float, dpi: int) -> None:
  # Resolve the mechanism names of the bar chart.
  names = [record["Mechanism"] for record in mechanismRecords]
  # Resolve the Test Mean Dice values of the mechanisms.
  means = [float(record["TestMeanDice"]) for record in mechanismRecords]
  # Resolve the lower whisker lengths of the intervals.
  lowerErrors = [max(float(record["TestMeanDice"]) - float(record["TestMeanDiceCiLow"]), 0.0) for record in
                 mechanismRecords]
  # Resolve the upper whisker lengths of the intervals.
  upperErrors = [max(float(record["TestMeanDiceCiHigh"]) - float(record["TestMeanDice"]), 0.0) for record in
                 mechanismRecords]
  # Resolve the index of the best mechanism by the Test Mean Dice.
  bestIdx = int(np.argmax(means))
  # Allocate the bar colors highlighting the best mechanism.
  colors = ["#4C72B0" if (barIdx != bestIdx) else "#55A868" for barIdx in range(len(names))]
  # Create the comparison figure and axes.
  figure, axes = plt.subplots(figsize=(max(6.0, 1.8 * len(names)), 5.0))
  # Draw the mechanism bars with the confidence whiskers.
  axes.bar(names, means, yerr=[lowerErrors, upperErrors], capsize=5, color=colors, edgecolor="#222222")
  # Draw the reference line of the best individual member.
  axes.axhline(bestMemberTestMeanDice, color="#C44E52", linestyle="--", linewidth=1.5,
               label=f"Best member: {bestMemberName}")
  # Annotate the reference line with the member score.
  axes.text(0.995, bestMemberTestMeanDice, f" {bestMemberTestMeanDice:.4f}", color="#C44E52", fontsize=9, ha="right",
            va="bottom", transform=axes.get_yaxis_transform())
  # Label the vertical axis with the compared metric.
  axes.set_ylabel("Test Mean Dice")
  # Title the comparison figure.
  axes.set_title("Top-K Fusion Mechanism Comparison (Test Split, Bootstrap 95% CI Whiskers)")
  # Rotate the mechanism tick labels for readability.
  axes.tick_params(axis="x", rotation=30)
  # Keep the vertical axis clean of negative Dice values.
  axes.set_ylim(bottom=0.0)
  # Render the reference line legend.
  axes.legend(loc="best")
  # Keep the layout tight around the bars.
  figure.tight_layout()
  # Save the comparison figure with the configured resolution.
  figure.savefig(filePath, dpi=dpi, bbox_inches="tight")
  # Close the figure after saving.
  plt.close(figure)


# Write the pairwise comparison CSV of every mechanism against the best member.
def WritePairwiseVsBestMemberCsv(filePath: str, pairwiseRecords: List[Dict[str, Any]]) -> None:
  # Open the pairwise CSV for writing.
  with open(filePath, "w", newline="") as csvFile:
    # Create the CSV writer of the pairwise table.
    csvWriter = csv.writer(csvFile)
    # Write the header row of the pairwise table.
    csvWriter.writerow(
      ["Mechanism", "BestMember", "MechanismTestMeanDice", "BestMemberTestMeanDice", "DiceDelta", "DiceDeltaCiLow",
       "DiceDeltaCiHigh", "DiceDeltaCiExcludesZero", "McNemarChi2", "McNemarPValue", "MechanismCorrectSamples",
       "BestMemberCorrectSamples", "MechanismOnlyCorrect", "BestMemberOnlyCorrect", "PairedBootstrapSamples"])
    # Iterate over every pairwise comparison record.
    for record in pairwiseRecords:
      # Write the pairwise row of the current mechanism.
      csvWriter.writerow(
        [record["Mechanism"], record["BestMember"], record["MechanismTestMeanDice"], record["BestMemberTestMeanDice"],
         record["DiceDelta"], record["DiceDeltaCiLow"], record["DiceDeltaCiHigh"], record["DiceDeltaCiExcludesZero"],
         record["McNemarChi2"], record["McNemarPValue"], record["MechanismCorrectSamples"],
         record["BestMemberCorrectSamples"], record["MechanismOnlyCorrect"], record["BestMemberOnlyCorrect"],
         record["PairedBootstrapSamples"]])


# Write the member agreement matrix CSV of the study.
def WriteMemberAgreementMatrixCsv(filePath: str, agreementMatrix: np.ndarray, memberNames: List[str]) -> None:
  # Open the agreement CSV for writing.
  with open(filePath, "w", newline="") as csvFile:
    # Create the CSV writer of the agreement table.
    csvWriter = csv.writer(csvFile)
    # Write the header row with the member name columns.
    csvWriter.writerow([""] + list(memberNames))
    # Iterate over the agreement matrix rows.
    for (rowIdx, memberName) in enumerate(memberNames):
      # Write the matrix row with its member name header.
      csvWriter.writerow([memberName] + [round(float(value), 6) for value in agreementMatrix[rowIdx]])


# Plot the member agreement matrix heatmap of the argmax maps.
def PlotMemberAgreementMatrixFigure(filePath: str, agreementMatrix: np.ndarray, memberNames: List[str],
                                    dpi: int) -> None:
  # Create the agreement heatmap figure and axes.
  figure, axes = plt.subplots(figsize=(max(6.0, 1.2 * len(memberNames)), max(5.0, 1.0 * len(memberNames))))
  # Render the agreement matrix with the fixed zero-to-one scale.
  image = axes.imshow(np.asarray(agreementMatrix, dtype=np.float64), vmin=0.0, vmax=1.0, cmap="viridis")
  # Annotate every agreement cell with its value.
  for rowIdx in range(len(memberNames)):
    # Iterate over the column members of the matrix.
    for colIdx in range(len(memberNames)):
      # Write the agreement value into the current cell.
      axes.text(colIdx, rowIdx, f"{float(agreementMatrix[rowIdx, colIdx]):.3f}", ha="center", va="center", fontsize=9,
                color="#FFFFFF")
  # Set the member name ticks on both axes.
  axes.set_xticks(range(len(memberNames)))
  # Set the column member tick labels.
  axes.set_xticklabels(memberNames, rotation=30, ha="right")
  # Set the row tick positions.
  axes.set_yticks(range(len(memberNames)))
  # Set the row member tick labels.
  axes.set_yticklabels(memberNames)
  # Title the agreement heatmap.
  axes.set_title("Member Agreement Matrix (Mean Per-Sample Pixel IoU of the Argmax Maps, Test Split)")
  # Attach the colorbar with the agreement scale.
  colorbar = figure.colorbar(image, ax=axes, fraction=0.046, pad=0.04)
  # Label the colorbar with the agreement metric.
  colorbar.set_label("Mean per-sample pixel IoU")
  # Keep the layout tight around the heatmap.
  figure.tight_layout()
  # Save the agreement figure with the configured resolution.
  figure.savefig(filePath, dpi=dpi, bbox_inches="tight")
  # Close the figure after saving.
  plt.close(figure)


# Write the plain-text interpretation summary of the fusion study.
def WriteInterpretationFile(filePath: str, context: Dict[str, Any]) -> None:
  # Allocate the interpretation line collector.
  lines = []
  # Append the interpretation title.
  lines.append("TOP-K FUSION STUDY - INTERPRETATION")
  # Append the separator banner.
  lines.append("=" * 70)
  # Append the empty spacing line.
  lines.append("")
  # Append the overview section header.
  lines.append("OVERVIEW")
  # Describe the fused inputs of the study.
  lines.append(
    f"This study fused the probability maps of the top-K members of the model-zoo study located at \"{context['ZooFolder']}\".")
  # List the resolved fusion members.
  lines.append(f"Fusion members: {', '.join(context['MemberNames'])}.")
  # List the evaluated mechanisms.
  lines.append(f"Fusion mechanisms: {', '.join(context['Mechanisms'])}.")
  # Describe the fit and evaluation protocol.
  lines.append(
    "Every learned mechanism was fitted on the members Val probability maps and every mechanism was evaluated once on the held-out Test probability maps with the full Phase1 evaluation bundle (prefix Test), its learned parameters, its fit trajectory, and its own resource profile.")
  # Point at the study artifacts.
  lines.append(f"The study artifacts live in \"{context['FusionFolder']}\".")
  # Append the empty spacing line.
  lines.append("")
  # Append the comparison section header.
  lines.append("MECHANISM COMPARISON (TEST SPLIT)")
  # Iterate over every successful mechanism record.
  for record in context["MechanismRecords"]:
    # Report the mechanism headline metrics with the bootstrap interval.
    lines.append(
      f"- {record['Mechanism']}: TestMeanDice = {record['TestMeanDice']:.4f} (95% CI {record['TestMeanDiceCiLow']:.4f} to {record['TestMeanDiceCiHigh']:.4f}), TestMeanIoU = {record['TestMeanIoU']:.4f}, TestWeightedF1 = {record['TestWeightedF1']:.4f}, TestMeanBoundaryF1 = {record['TestMeanBoundaryF1']}.")
  # Report the best mechanism resolution.
  lines.append(
    f"The best mechanism by Test Mean Dice is {context['BestMechanismName']} ({context['BestMechanismTestMeanDice']:.4f}).")
  # Append the empty spacing line.
  lines.append("")
  # Append the best-member section header.
  lines.append("BEST MECHANISM VERSUS BEST INDIVIDUAL MEMBER")
  # Report the best individual member resolution.
  lines.append(
    f"The best individual member is {context['BestMemberName']} (Test Mean Dice = {context['BestMemberTestMeanDice']:.4f}).")
  # Report the pairwise evidence of the best mechanism when it exists.
  if (context["BestPairwiseRecord"] is not None):
    # Resolve the best mechanism pairwise record.
    bestPairwise = context["BestPairwiseRecord"]
    # Report the paired Dice delta with its interval.
    lines.append(
      f"The best mechanism {context['BestMechanismName']} achieves a paired mean Dice delta of {bestPairwise['DiceDelta']:+.4f} (95% CI {bestPairwise['DiceDeltaCiLow']:.4f} to {bestPairwise['DiceDeltaCiHigh']:.4f}; paired bootstrap with {bestPairwise['PairedBootstrapSamples']} resamples over the shared Test samples), so the interval {'excludes' if (bestPairwise['DiceDeltaCiExcludesZero']) else 'contains'} zero.")
    # Report the sample-level McNemar evidence.
    lines.append(
      f"The sample-level McNemar comparison (correct = per-sample Dice >= 0.5) gives chi2 = {bestPairwise['McNemarChi2']:.4f}, p = {bestPairwise['McNemarPValue']:.4f}, with {bestPairwise['MechanismOnlyCorrect']} mechanism-only correct samples and {bestPairwise['BestMemberOnlyCorrect']} member-only correct samples.")
  # Report the overall verdict.
  lines.append(
    f"Overall the best mechanism {'beats' if (context['BestMechanismBeatsBestMember']) else 'does not beat'} the best individual member by Test Mean Dice.")
  # Append the empty spacing line.
  lines.append("")
  # Append the agreement section header.
  lines.append("MEMBER AGREEMENT")
  # Report the diagonal and off-diagonal agreement summary.
  lines.append(
    f"The mean per-sample pixel IoU agreement between the member argmax maps on the Test split is shown in MemberAgreementMatrix.csv and MemberAgreementMatrix.png; the matrix diagonal is {context['AgreementDiagonal']:.4f} and the off-diagonal pairs range from {context['AgreementMinOffDiagonal']:.4f} to {context['AgreementMaxOffDiagonal']:.4f}.")
  # Interpret the agreement range.
  lines.append(
    "Low off-diagonal agreement indicates complementary members, which typically benefits the learned fusion mechanisms; near-perfect agreement leaves little headroom over the best individual member.")
  # Append the empty spacing line.
  lines.append("")
  # Append the method notes section header.
  lines.append("METHOD NOTES")
  # Describe the weight search of the SoftVoting mechanism.
  lines.append(
    f"- The SoftVoting weights were searched on the Val split over the probability simplex grid with step {context['WeightGridStep']} ({context['SoftVotingCandidates']} candidates), maximizing the mean per-sample {context['StatMetricKey']} computed by the Phase1 sample metric block on the argmax of the fused probabilities.")
  # Describe the bootstrap cap of the comparison intervals.
  lines.append(
    f"- The bootstrap confidence intervals of the Test Mean Dice use min(BootstrapSamples, {context['BootstrapCap']}) resamples: the configured {context['BootstrapRequested']} resamples were capped at {context['BootstrapUsed']} to keep the pure-Python HMB bootstrap loop tractable over many mechanisms (the helper also enforces a floor of {context['BootstrapFloor']} resamples).")
  # Describe the McNemar adaptation of the segmentation study.
  lines.append(
    f"- The classification companion study compares pixel-level McNemar pairings; this segmentation study replaces it with a sample-level McNemar test on the binarized per-sample correctness (Dice >= 0.5) for tractability, and quantifies the effect size with a paired bootstrap of the per-sample Dice delta ({context['PairwiseBootstrapSamples']} resamples, seed {context['StatisticsSeed']}).")
  # Describe the skipped AURC column.
  lines.append(
    "- The AURC (area under the risk-coverage curve) column of the classification comparison is intentionally skipped here because the segmentation evaluation bundle defines no coverage axis.")
  # Describe the resource profiles.
  lines.append(
    "- Every mechanism owns its resource profile (ResourceLog.csv and ResourceProfile.json) recorded by the HMB ResourceMonitor inside its mechanism folder, with the Fit and Evaluation phase timings.")
  # Append the empty spacing line.
  lines.append("")
  # Append the failures section header.
  lines.append("FAILURES")
  # Report the failed mechanisms or the clean run.
  if (context["FailedMechanisms"]):
    # Iterate over every failed mechanism record.
    for failure in context["FailedMechanisms"]:
      # Report the failed mechanism and its error.
      lines.append(f"- {failure['Mechanism']}: {failure['Error']}")
  else:
    # Report the clean completion of every mechanism.
    lines.append("- Every configured mechanism completed successfully.")
  # Open the interpretation file for writing.
  with open(filePath, "w") as textFile:
    # Write the joined interpretation lines.
    textFile.write("\n".join(lines) + "\n")


# Execute the complete top-K fusion study over the resolved members.
def RunTopKFusionStudy(config: Dict[str, Any]) -> Dict[str, Any]:
  # Resolve the fusion configuration section.
  fusionConfig = config.get("Fusion", {}) or {}
  # Resolve the model-zoo configuration section.
  modelZooConfig = config.get("ModelZoo", {}) or {}
  # Resolve the resource monitoring configuration section.
  resourceConfig = config.get("ResourceMonitoring", {}) or {}
  # Resolve the statistical validation configuration section.
  statisticsConfig = config.get("StatisticalValidation", {}) or {}
  # Resolve the visualization configuration section.
  visualizationConfig = config.get("Visualization", {}) or {}
  # Resolve the study results root.
  resultsRoot = ResolveStudyResultsRoot(config)
  # Resolve the shared statistics seed.
  statisticsSeed = ResolveStatisticsSeed(config)
  # Resolve the computation device.
  device = ResolveDevice(config)
  # Resolve the sample-level metric of the weight search.
  statMetricKey = ResolveStatMetricKey(config)
  # Resolve the configured mechanism list with the full default set.
  mechanisms = [str(name).strip() for name in (fusionConfig.get("Mechanisms") or ListSupportedMechanisms()) if
                (str(name).strip())]
  # Validate every requested mechanism name against the registry.
  for mechanismName in mechanisms:
    # Fail loudly on an unknown mechanism name.
    if (mechanismName not in ListSupportedMechanisms()):
      # Raise the actionable mechanism error.
      raise ValueError(
        f"Unknown fusion mechanism \"{mechanismName}\". Available: {', '.join(ListSupportedMechanisms())}.")
  # Create the timestamped fusion study folder.
  fusionFolder = MakeStudyFolder(resultsRoot)
  # Resolve the finished model-zoo study folder.
  zooFolder = ResolveZooFolder(config, resultsRoot)
  # Resolve the fusion members in the configured precedence order.
  memberNames = ResolveFusionMembers(zooFolder, fusionConfig, modelZooConfig)
  # Print the study banner.
  fprint("=" * 60)
  # Print the study title.
  fprint("Top-K Fusion Study (probability-map fusion)")
  # Print the resolved zoo folder.
  fprint(f"Zoo Folder: {zooFolder}")
  # Print the resolved fusion members.
  fprint(f"Members: {memberNames}")
  # Print the resolved mechanisms.
  fprint(f"Mechanisms: {mechanisms}")
  # Print the resolved device.
  fprint(f"Device: {device}")
  # Print the study output folder.
  fprint(f"Fusion Folder: {fusionFolder}")
  # Print the closing banner line.
  fprint("=" * 60)
  # Load the effective configuration echo of every member.
  memberConfigs = {memberName: LoadMemberConfig(str(Path(zooFolder) / memberName)) for memberName in memberNames}
  # Build the shared evaluation data pipeline from the first member echo.
  pipeline = BuildFusionDataPipeline(config, memberConfigs[memberNames[0]])
  # Wrap the study body so the loader workers always shut down.
  try:
    # Fail loudly when either evaluation split is unavailable.
    if ((pipeline.val is None) or (pipeline.test is None)):
      # Raise the actionable missing-split error.
      raise RuntimeError(
        "The fusion study requires both the Val and the Test splits; the shared data pipeline resolved an empty evaluation loader.")
    # Load the shared class configuration from the member evaluation artifacts.
    sharedClassConfig = LoadSharedClassConfig(zooFolder, memberNames)
    # Resolve and validate the canonical class configuration of the fusion inputs.
    classConfig = ResolveCanonicalClassConfig(sharedClassConfig, pipeline)
    # Resolve the canonical class names.
    classNames = classConfig["ClassNames"]
    # Resolve the canonical class labels.
    classLabels = classConfig["ClassLabels"]
    # Resolve the canonical task mode.
    taskMode = classConfig["TaskMode"]
    # Resolve the canonical model channel count.
    modelNumClasses = classConfig["ModelNumClasses"]
    # Resolve the canonical probability channel count.
    numChannels = classConfig["NumChannels"]
    # Report the canonical class configuration.
    fprint(
      f"Fusion task mode: {taskMode} | Classes: {classNames} | Labels: {classLabels} | Model channels: {modelNumClasses} | Canonical channels: {numChannels}")
    # Allocate the per-member and per-split probability cache.
    probabilityCache = {}
    # Initialize the ground-truth cache of the two splits.
    groundTruthCache = {"Val": None, "Test": None}
    # Allocate the surviving member name list.
    survivingMembers = []
    # Iterate over every fusion member for the one-pass streaming.
    for memberName in memberNames:
      # Wrap the member rebuild and streaming in the continuation guard.
      try:
        # Resolve the member folder path.
        memberFolder = str(Path(zooFolder) / memberName)
        # Rebuild the member model and load its best checkpoint.
        memberModel = RebuildMemberModel(memberFolder, memberConfigs[memberName], config, modelNumClasses, device)
        # Stream the two evaluation splits once for the current member.
        for splitName in ("Val", "Test"):
          # Select the loader of the current split.
          splitLoader = pipeline.val if (splitName == "Val") else pipeline.test
          # Stream the split and cache the probability maps of the member.
          probabilities, gtMaps = StreamMemberSplitPredictions(memberModel, splitLoader, taskMode, device, memberName,
                                                               splitName)
          # Fail loudly on a canonical channel count mismatch of the stream.
          if (int(probabilities.shape[1]) != numChannels):
            # Raise the actionable channel mismatch.
            raise RuntimeError(
              f"The member \"{memberName}\" streamed {int(probabilities.shape[1])} probability channels but the canonical layout needs {numChannels}.")
          # Cache the streamed probability maps.
          probabilityCache[(memberName, splitName)] = probabilities
          # Adopt the ground truth from the first streamed member.
          if (groundTruthCache[splitName] is None):
            # Cache the ground-truth label maps of the split.
            groundTruthCache[splitName] = gtMaps
          else:
            # Fail loudly when the ground truth diverges across the members.
            if (not np.array_equal(groundTruthCache[splitName], gtMaps)):
              # Raise the actionable ground-truth misalignment error.
              raise RuntimeError(
                f"The ground-truth label maps of the {splitName} split diverged while streaming the member \"{memberName}\"; the loaders are misaligned.")
        # Release the rebuilt member model.
        del memberModel
        # Collect the unreachable model objects.
        gc.collect()
        # Keep the successfully streamed member.
        survivingMembers.append(memberName)
        # Report the completed member streaming.
        fprint(
          f"Streamed the Val and Test probability maps of the member \"{memberName}\" (Val: {probabilityCache[(memberName, 'Val')].shape[0]} samples, Test: {probabilityCache[(memberName, 'Test')].shape[0]} samples).")
      # Catch every exception of the member streaming.
      except Exception as memberError:
        # Report the failed member and continue the study.
        fprint(f"ERROR while streaming the member \"{memberName}\": {memberError}")
        # Report the continuation to the next member.
        fprint("Continuing with the remaining members...")
        # Release the partially streamed member data.
        for splitName in ("Val", "Test"):
          # Drop the partial cache entry when present.
          probabilityCache.pop((memberName, splitName), None)
    # Fail loudly when no member survived the streaming.
    if (not survivingMembers):
      # Raise the actionable empty-member error.
      raise RuntimeError("Every fusion member failed to rebuild or stream; nothing can be fused.")
    # Warn about the degenerate single-member fusion.
    if (len(survivingMembers) < 2):
      # Report the degenerate fusion warning.
      fprint(f"Warning: only {len(survivingMembers)} member survived; the fusion degenerates to the single member.")
    # Adopt the surviving members as the final member list.
    memberNames = survivingMembers
    # Assemble the member-major validation probability stack.
    stackVal = np.stack([probabilityCache[(memberName, "Val")] for memberName in memberNames], axis=0)
    # Assemble the member-major test probability stack.
    stackTest = np.stack([probabilityCache[(memberName, "Test")] for memberName in memberNames], axis=0)
    # Resolve the cached ground-truth label maps of the two splits.
    gtVal = groundTruthCache["Val"]
    # Resolve the test ground-truth label maps.
    gtTest = groundTruthCache["Test"]
    # NOTE: the stacks are cached fully in memory; the footprint scales as members x samples x channels x H x W x 4 bytes, which is negligible for the 64x64 smoke images but should be reworked into on-disk caching for very large image studies.
    # Derive the member test argmax label maps from the cached probabilities.
    memberTestLabelMaps = stackTest.argmax(axis=2).astype(np.int64)
    # Allocate the per-member per-sample Test Dice lists.
    memberSampleDice = {}
    # Iterate over every member for the standalone test metrics.
    for (memberIdx, memberName) in enumerate(memberNames):
      # Compute the per-sample metric blocks of the member test maps.
      sampleMetrics = ComputeSplitSampleMetrics(memberTestLabelMaps[memberIdx], gtTest, classLabels, taskMode)
      # Store the per-sample Dice list of the member.
      memberSampleDice[memberName] = [float(block["Dice"]) for block in sampleMetrics]
      # Report the standalone member test summary.
      fprint(f"Member \"{memberName}\": Test MeanDice = {float(np.mean(memberSampleDice[memberName])):.4f}.")
    # Resolve the best individual member by the mean per-sample Test Dice.
    bestMemberName = max(memberNames, key=lambda name: float(np.mean(memberSampleDice[name])))
    # Resolve the best member per-sample Test Dice list.
    bestMemberSampleDice = memberSampleDice[bestMemberName]
    # Resolve the best member mean Test Dice.
    bestMemberTestMeanDice = float(np.mean(bestMemberSampleDice))
    # Report the best individual member resolution.
    fprint(f"Best individual member by Test MeanDice: {bestMemberName} ({bestMemberTestMeanDice:.4f}).")
    # Resolve the resource monitoring toggle.
    resourceMonitoringEnabled = bool(resourceConfig.get("Enabled", True))
    # Resolve the bootstrap settings with the documented cap.
    bootstrapRequested = int(ResolveScalarConfigValue(statisticsConfig.get("BootstrapSamples"), 10000) or 10000)
    # Clamp the bootstrap resample count to the cap and the helper floor.
    bootstrapUsed = max(BOOTSTRAP_SAMPLE_FLOOR, min(bootstrapRequested, BOOTSTRAP_SAMPLE_CAP))
    # Resolve the bootstrap error rate from the confidence level.
    alpha = 1.0 - float(ResolveScalarConfigValue(statisticsConfig.get("ConfidenceLevel"), 0.95) or 0.95)
    # Resolve the paired bootstrap resample count with the helper floor.
    pairwiseBootstrapSamples = max(BOOTSTRAP_SAMPLE_FLOOR, int(
      ResolveScalarConfigValue(statisticsConfig.get("PairwiseBootstrapSamples"), 1000) or 1000))
    # Resolve the figure resolution of the aggregate plots.
    dpi = int(ResolveScalarConfigValue(visualizationConfig.get("Dpi"), 720) or 720)
    # Resolve the prediction export limit of the evaluation bundle.
    maxPredictionExports = ResolveScalarConfigValue(config.get("MaxPredictionExports"), 25)
    # Resolve the overlay alpha of the evaluation bundle.
    overlayAlpha = float(ResolveScalarConfigValue(config.get("OverlayAlpha"), 0.45) or 0.45)
    # Seed every generator for the reproducible study execution.
    SeedEverything(statisticsSeed)
    # Allocate the successful mechanism record list.
    mechanismRecords = []
    # Allocate the failed mechanism record list.
    failedMechanisms = []
    # Iterate over every configured fusion mechanism.
    for mechanismName in mechanisms:
      # Print the mechanism startup banner.
      fprint(f"\n{'-' * 60}")
      # Report the mechanism startup.
      fprint(f"Fusion mechanism \"{mechanismName}\": fitting on the Val probability maps of {memberNames}.")
      # Resolve the mechanism artifact folder.
      mechanismFolder = Path(fusionFolder) / f"Fusion-{mechanismName}"
      # Create the mechanism artifact folder.
      mechanismFolder.mkdir(parents=True, exist_ok=True)
      # Initialize the per-mechanism resource monitor.
      resourceMonitor = None
      # Start the monitor when the branch is enabled.
      if (resourceMonitoringEnabled):
        # Construct the monitor writing inside the mechanism folder.
        resourceMonitor = ResourceMonitor(outputDirectory=str(mechanismFolder), config=resourceConfig, logger=None,
                                          label=mechanismName)
        # Start the background sampling thread.
        resourceMonitor.Start()
      # Wrap the whole mechanism execution in the continuation guard.
      try:
        # Construct the fusion mechanism from the registry.
        mechanism = BuildFusionMechanism(mechanismName, memberNames, numChannels, modelNumClasses, taskMode,
                                         classLabels, fusionConfig, statMetricKey, device)
        # Mark the fit phase of the resource monitor.
        if (resourceMonitor is not None):
          # Begin the named fit phase.
          resourceMonitor.BeginPhase("Fit")
        # Fit the mechanism on the validation probability stack.
        mechanism.Fit(stackVal, gtVal)
        # Close the fit phase of the resource monitor.
        if (resourceMonitor is not None):
          # End the named fit phase.
          resourceMonitor.EndPhase("Fit")
        # Mark the evaluation phase of the resource monitor.
        if (resourceMonitor is not None):
          # Begin the named evaluation phase.
          resourceMonitor.BeginPhase("Evaluate")
        # Fuse the held-out test probability stack.
        fusedTestProbs, fusedTestMaps = mechanism.Predict(stackTest)
        # Build the adapter replaying the fused test probability maps.
        adapter = FusedProbabilityAdapter(fusedTestProbs, taskMode)
        # Run the full Phase1 evaluation bundle with the Test prefix.
        testMetrics = EvaluateSegmentationModel(
          model=adapter,
          dataLoader=pipeline.test,
          outputDir=str(mechanismFolder),
          savePlots=True,
          classNames=classNames,
          classLabels=classLabels,
          taskMode=taskMode,
          numClasses=modelNumClasses,
          prefix="Test",
          device=device,
          maxPredictionExports=maxPredictionExports,
          overlayAlpha=overlayAlpha,
          dpi=dpi,
        )
        # Read the per-sample Test Dice values of the exported bundle.
        perSampleDice = ReadPerSampleDiceFromDetailedCsv(str(mechanismFolder / "Test" / "TestDetailedPredictions.csv"))
        # Write the learned fusion parameters artifact.
        WriteLearnedFusionParametersJson(str(mechanismFolder / "LearnedFusionParameters.json"), mechanismName,
                                         mechanism)
        # Write the fit trajectory artifact.
        WriteFitTrajectoryCsv(str(mechanismFolder / "FitTrajectory.csv"), mechanism.fitHistory)
        # Bootstrap the confidence interval of the Test Mean Dice.
        diceInterval = BootstrapConfidenceInterval(perSampleDice, nBoot=bootstrapUsed, alpha=alpha, seed=statisticsSeed)
        # Close the evaluation phase of the resource monitor.
        if (resourceMonitor is not None):
          # End the named evaluation phase.
          resourceMonitor.EndPhase("Evaluate")
        # Assemble the successful mechanism record.
        mechanismRecords.append({
          "Mechanism"                   : mechanismName,
          "TestMeanDice"                : float(testMetrics["MeanDice"]),
          "TestMeanIoU"                 : float(testMetrics["MeanIoU"]),
          "TestWeightedF1"              : float(testMetrics.get("Weighted F1", float("nan"))),
          "TestMeanBoundaryF1"          : float(testMetrics.get("MeanBoundaryF1", float("nan"))),
          "TestMeanDiceCiLow"           : float(diceInterval["low"]),
          "TestMeanDiceCiHigh"          : float(diceInterval["high"]),
          "TestMeanDiceBootstrapSamples": int(diceInterval["nBoot"]),
          "TestSampleDice"              : [float(value) for value in perSampleDice],
        })
        # Report the completed mechanism summary.
        fprint(
          f"Fusion mechanism \"{mechanismName}\": TestMeanDice = {testMetrics['MeanDice']:.4f} (95% CI {diceInterval['low']:.4f} to {diceInterval['high']:.4f}).")
      # Catch every exception of the mechanism execution.
      except Exception as mechanismError:
        # Report the failed mechanism and continue the study.
        fprint(f"ERROR in the fusion mechanism \"{mechanismName}\": {mechanismError}")
        # Import the traceback module for the detailed failure report.
        import traceback
        # Print the full traceback of the failure.
        traceback.print_exc()
        # Record the failure in the failed mechanism list.
        failedMechanisms.append({"Mechanism": mechanismName, "Error": str(mechanismError)})
        # Report the continuation to the next mechanism.
        fprint("Continuing to the next fusion mechanism...")
      # Always stop the resource monitor and persist its profile.
      finally:
        # Stop the monitor and write the profile when it is running.
        if (resourceMonitor is not None):
          # Stop the background sampling thread.
          resourceMonitor.Stop()
          # Persist the integrated resource profile inside the mechanism folder.
          resourceMonitor.WriteProfile()
    # Fail loudly when every mechanism failed.
    if (not mechanismRecords):
      # Write the failure-only summary so the artifacts document the run.
      WriteInterpretationFile(str(Path(fusionFolder) / "Interpretation.txt"),
                              {"ZooFolder"                   : zooFolder, "FusionFolder": fusionFolder,
                               "MemberNames"                 : memberNames, "Mechanisms": mechanisms,
                               "MechanismRecords"            : [], "BestMechanismName": "None",
                               "BestMechanismTestMeanDice"   : float("nan"), "BestMemberName": bestMemberName,
                               "BestMemberTestMeanDice"      : bestMemberTestMeanDice, "BestPairwiseRecord": None,
                               "BestMechanismBeatsBestMember": False, "AgreementDiagonal": 1.0,
                               "AgreementMinOffDiagonal"     : float("nan"), "AgreementMaxOffDiagonal": float("nan"),
                               "WeightGridStep"              : float(
                                 ResolveScalarConfigValue(fusionConfig.get("WeightGridStep"), 0.05) or 0.0),
                               "SoftVotingCandidates"        : 0, "BootstrapRequested": bootstrapRequested,
                               "BootstrapUsed"               : bootstrapUsed, "BootstrapCap": BOOTSTRAP_SAMPLE_CAP,
                               "BootstrapFloor"              : BOOTSTRAP_SAMPLE_FLOOR,
                               "PairwiseBootstrapSamples"    : pairwiseBootstrapSamples, "StatMetricKey": statMetricKey,
                               "StatisticsSeed"              : statisticsSeed, "FailedMechanisms": failedMechanisms})
      # Raise the actionable all-failed error.
      raise RuntimeError(
        f"Every configured fusion mechanism failed inside \"{fusionFolder}\"; see the FailedMechanisms records and the console tracebacks.")
    # Resolve the best mechanism by the Test Mean Dice.
    bestMechanismRecord = max(mechanismRecords, key=lambda record: record["TestMeanDice"])
    # Resolve the best mechanism name.
    bestMechanismName = bestMechanismRecord["Mechanism"]
    # Resolve the best mechanism Test Mean Dice.
    bestMechanismTestMeanDice = float(bestMechanismRecord["TestMeanDice"])
    # Write the aggregated mechanism comparison CSV.
    WriteFusionComparisonCsv(str(Path(fusionFolder) / "FusionComparison.csv"), mechanismRecords)
    # Plot the aggregated mechanism comparison figure.
    PlotFusionComparisonFigure(str(Path(fusionFolder) / "FusionComparison.png"), mechanismRecords, bestMemberName,
                               bestMemberTestMeanDice, dpi)
    # Allocate the pairwise comparison record list.
    pairwiseRecords = []
    # Iterate over every successful mechanism for the pairwise tests.
    for record in mechanismRecords:
      # Build the sample-level comparison against the best individual member.
      pairwiseRecords.append(
        BuildPairwiseComparisonRecord(record["Mechanism"], record["TestSampleDice"], bestMemberName,
                                      bestMemberSampleDice, pairwiseBootstrapSamples, alpha, statisticsSeed))
    # Write the pairwise comparison CSV of the study.
    WritePairwiseVsBestMemberCsv(str(Path(fusionFolder) / "PairwiseVsBestMember.csv"), pairwiseRecords)
    # Resolve the pairwise record of the best mechanism.
    bestPairwiseRecord = next((record for record in pairwiseRecords if (record["Mechanism"] == bestMechanismName)),
                              None)
    # Compute the member agreement matrix of the test argmax maps.
    agreementMatrix = ComputeMemberAgreementMatrix(memberTestLabelMaps, classLabels, taskMode)
    # Write the member agreement matrix CSV.
    WriteMemberAgreementMatrixCsv(str(Path(fusionFolder) / "MemberAgreementMatrix.csv"), agreementMatrix, memberNames)
    # Plot the member agreement matrix heatmap.
    PlotMemberAgreementMatrixFigure(str(Path(fusionFolder) / "MemberAgreementMatrix.png"), agreementMatrix, memberNames,
                                    dpi)
    # Resolve the off-diagonal agreement values of the matrix.
    offDiagonalValues = [float(agreementMatrix[rowIdx, colIdx]) for rowIdx in range(len(memberNames)) for colIdx in
                         range(len(memberNames)) if (rowIdx != colIdx)]
    # Assemble the complete fusion study summary.
    summary = {
      "FusionFolder"                 : str(fusionFolder),
      "ZooFolder"                    : str(zooFolder),
      "Members"                      : list(memberNames),
      "Mechanisms"                   : list(mechanisms),
      "TaskMode"                     : taskMode,
      "ClassNames"                   : list(classNames),
      "ClassLabels"                  : list(classLabels),
      "StatMetric"                   : statMetricKey,
      "StatisticsSeed"               : int(statisticsSeed),
      "MemberTestMeanDice"           : {memberName: float(np.mean(memberSampleDice[memberName])) for memberName in
                                        memberNames},
      "BestMember"                   : bestMemberName,
      "BestMemberTestMeanDice"       : bestMemberTestMeanDice,
      "BestMechanism"                : bestMechanismName,
      "BestMechanismTestMeanDice"    : bestMechanismTestMeanDice,
      "BestMechanismBeatsBestMember" : bool(bestMechanismTestMeanDice > bestMemberTestMeanDice),
      "BestMechanismVersusBestMember": bestPairwiseRecord,
      "MechanismRecords"             : [{key: value for (key, value) in record.items() if (key != "TestSampleDice")} for
                                        record in mechanismRecords],
      "PairwiseVsBestMember"         : pairwiseRecords,
      "MemberAgreementMatrix"        : agreementMatrix.tolist(),
      "FailedMechanisms"             : failedMechanisms,
      "BootstrapSamplesRequested"    : int(bootstrapRequested),
      "BootstrapSamplesUsed"         : int(bootstrapUsed),
      "BootstrapSampleCap"           : int(BOOTSTRAP_SAMPLE_CAP),
      "PairwiseBootstrapSamples"     : int(pairwiseBootstrapSamples),
      "ResourceMonitoringEnabled"    : bool(resourceMonitoringEnabled),
    }
    # Write the fusion study summary JSON.
    with open(Path(fusionFolder) / "FusionSummary.json", "w") as jsonFile:
      # Dump the summary with the numpy-safe encoder.
      json.dump(summary, jsonFile, indent=4, cls=NumpyEncoder)
    # Resolve the SoftVoting candidate count for the interpretation.
    softVotingCandidates = 0
    # Resolve the searched candidate count from the successful record when present.
    softVotingParametersPath = Path(fusionFolder) / "Fusion-SoftVoting" / "LearnedFusionParameters.json"
    # Read the SoftVoting parameter artifact when it exists.
    if (softVotingParametersPath.is_file()):
      # Load the SoftVoting parameter payload.
      softVotingPayload = ReadJsonFile(str(softVotingParametersPath))
      # Resolve the searched candidate count from the parameters.
      softVotingCandidates = int(softVotingPayload.get("Parameters", {}).get("SearchedCandidates", 0))
    # Write the plain-text interpretation of the study.
    WriteInterpretationFile(str(Path(fusionFolder) / "Interpretation.txt"), {
      "ZooFolder"                   : zooFolder,
      "FusionFolder"                : fusionFolder,
      "MemberNames"                 : memberNames,
      "Mechanisms"                  : mechanisms,
      "MechanismRecords"            : mechanismRecords,
      "BestMechanismName"           : bestMechanismName,
      "BestMechanismTestMeanDice"   : bestMechanismTestMeanDice,
      "BestMemberName"              : bestMemberName,
      "BestMemberTestMeanDice"      : bestMemberTestMeanDice,
      "BestPairwiseRecord"          : bestPairwiseRecord,
      "BestMechanismBeatsBestMember": bool(bestMechanismTestMeanDice > bestMemberTestMeanDice),
      "AgreementDiagonal"           : float(np.mean(np.diag(agreementMatrix))) if (len(memberNames) > 0) else float(
        "nan"),
      "AgreementMinOffDiagonal"     : float(np.min(offDiagonalValues)) if (offDiagonalValues) else float("nan"),
      "AgreementMaxOffDiagonal"     : float(np.max(offDiagonalValues)) if (offDiagonalValues) else float("nan"),
      "WeightGridStep"              : float(ResolveScalarConfigValue(fusionConfig.get("WeightGridStep"), 0.05) or 0.0),
      "SoftVotingCandidates"        : softVotingCandidates,
      "BootstrapRequested"          : bootstrapRequested,
      "BootstrapUsed"               : bootstrapUsed,
      "BootstrapCap"                : BOOTSTRAP_SAMPLE_CAP,
      "BootstrapFloor"              : BOOTSTRAP_SAMPLE_FLOOR,
      "PairwiseBootstrapSamples"    : pairwiseBootstrapSamples,
      "StatMetricKey"               : statMetricKey,
      "StatisticsSeed"              : statisticsSeed,
      "FailedMechanisms"            : failedMechanisms,
    })
    # Report the completion of the fusion study.
    fprint(
      f"\nFusion study complete: {len(mechanismRecords)} of {len(mechanisms)} mechanism(s) evaluated in \"{fusionFolder}\".")
    # Report the best mechanism resolution.
    fprint(
      f"Best fusion mechanism: {bestMechanismName} ({bestMechanismTestMeanDice:.4f}) {'beats' if (bestMechanismTestMeanDice > bestMemberTestMeanDice) else 'does not beat'} the best member {bestMemberName} ({bestMemberTestMeanDice:.4f}).")
    # Return the complete fusion study summary.
    return summary
  # Always shut down the loader workers of the shared pipeline.
  finally:
    # Shut down the data pipeline workers.
    pipeline.Shutdown()


# Execute the alternative Phase2 fusion study entry point.
if (__name__ == "__main__"):
  # Apply the publication-quality matplotlib defaults.
  UpdateMatplotlibSettings()

  # Initialize the argument parser for the command-line interface.
  parser = argparse.ArgumentParser(
    description="AltPhase2 - Top-K Fusion Study: fuses the probability maps of the top-K model-zoo members with the configured mechanisms (SoftVoting, HardVoting, GeometricMean, RankBorda, Stacking, and SEAttention), each with the full Phase1 evaluation bundle on the Test split, the learned parameters, the fit trajectory, and its own resource profile, followed by the aggregated comparison with the bootstrap confidence intervals, the sample-level McNemar-style pairwise tests against the best individual member, and the member agreement matrix.")
  # Add the configuration file argument of the study.
  parser.add_argument(
    "--config",
    type=str,
    default="config.pytorch.yaml",
    help="Path to the YAML or JSON configuration file",
  )
  # Parse the command-line arguments into the namespace object.
  args = parser.parse_args()
  # Load the configuration from the requested file.
  config = ReadProjectConfig(args.config)
  # Print the phase startup banner.
  fprint("Starting the alternative Phase2 top-K fusion study (probability-map fusion).")
  # Print the configuration path.
  fprint(f"Config: {Path(args.config)}")
  # Execute the complete fusion study over the resolved members.
  summary = RunTopKFusionStudy(config)
  # Print the final completion banner.
  fprint("=" * 60)
  # Print the fusion study artifacts location.
  fprint(f"Fusion study artifacts: {summary['FusionFolder']}")
  # Print the completion line.
  fprint("Fusion study complete.")

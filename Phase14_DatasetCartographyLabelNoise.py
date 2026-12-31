# ===============================================================================
# PHASE 14 - DATASET CARTOGRAPHY AND LABEL-NOISE AUDIT.
# ===============================================================================
# Sample-level cartography of the reference experiment driven entirely by the exported per-sample prediction tables.
# The reference experiment is resolved exactly like the other analysis phases through RawResults.csv and the StatMetric key.
# No model is rebuilt: the phase reads the <Split>DetailedPredictions.csv table of every Seed-* folder of the experiment and aligns the rows by SampleName.
# Every sample is mapped onto the cartography plane with the cross-seed mean Dice as the confidence axis and the cross-seed Dice standard deviation as the variability axis.
# The plane is partitioned into the canonical learnability regions: EasyToLearn (mean Dice >= HighDice with a spread below StdThreshold), HardToLearn (mean Dice < LowDice with a spread below StdThreshold), Ambiguous (spread >= StdThreshold), and Borderline (the remainder).
# The phase additionally audits the dataset for suspected label noise: a sample is a candidate when at least MinAgreement of the seed runs score it below LowDice while its mean foreground probability stays >= 0.5, the confident-but-wrong signature of a mislabeled mask.
# The candidates are sorted by the failing-seed agreement in descending order and capped at TopCandidates.
# A single-seed experiment is supported as a documented fallback: the variability axis degenerates to zero, the regions are still resolved from the mean Dice alone, and a candidate requires the single seed to fail.
# All knobs come from the optional DatasetCartography section of config.pytorch.yaml, and every key defaults to a sensible value so the section can be omitted entirely.

# Import the argparse module for command-line interface.
import argparse  # Command-line parsing for the configuration path.
# Import the json module for the summary serialization.
import json  # JSON serialization of the cartography summary.
# Import the matplotlib plotting interface.
import matplotlib.pyplot as plt  # Figure rendering of the cartography artifacts.
# Import the numpy module for the numerical array operations.
import numpy as np  # Array statistics of the cross-seed axes.
# Import the pandas module for the tabular outputs.
import pandas  # DataFrame export of the per-sample tables.
# Import the console printing helper of the HMB package.
from HMB.LoggingHelper import fprint  # Console reporting of every phase step.
# Import the matplotlib publication style helper of the HMB package.
from HMB.PlotsHelper import UpdateMatplotlibSettings  # Publication-quality figure style.
# Import the configuration reader and the numpy-aware JSON encoder of the HMB package.
from HMB.SerializationHelper import NumpyEncoder, ReadProjectConfig  # Config parsing and JSON encoding.
# Import the pathlib module for filesystem paths.
from pathlib import Path  # Filesystem path handling of the artifacts.
# Import the tqdm module for the table-loading progress bar.
from tqdm import tqdm  # Progress bar of the per-seed table loading.

# Define the canonical learnability-region order shared by the table, figures, and summary.
REGION_ORDER = ["EasyToLearn", "Borderline", "HardToLearn", "Ambiguous"]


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


# Collect the per-seed detailed prediction tables of the experiment.
def CollectSeedTables(experimentDir, splitFolderName):
  '''
  Collect every seed run carrying the detailed prediction table of the target split.
  '''
  # Initialize the collector of the usable seed tables.
  seedTables = []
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
    # Resolve the detailed prediction table of the target split.
    tablePath = entry / splitFolderName / f"{splitFolderName}DetailedPredictions.csv"
    # Skip the seed run when the detailed table is missing.
    if (not tablePath.is_file()):
      # Report the skip reason.
      fprint(f"Skipping {entry.name}: the {splitFolderName} detailed predictions are missing at {tablePath}.")
      # Continue to the next entry.
      continue
    # Append the usable seed table bundle.
    seedTables.append({"Name": entry.name, "TablePath": tablePath})
  # Return the usable seed tables and the discovered candidate names.
  return seedTables, candidateNames


# Load one detailed prediction table into a sample-keyed lookup.
def LoadSeedTable(tableBundle):
  '''
  Load the per-sample Dice and foreground probability rows of one seed table.
  '''
  # Read the detailed prediction table into a DataFrame.
  tableFrame = pandas.read_csv(tableBundle["TablePath"])
  # Raise the explicit missing-column failure.
  for requiredColumn in ["SampleName", "Dice", "MeanForegroundProbability"]:
    # Fail loudly when a required column is absent from the table.
    if (requiredColumn not in tableFrame.columns):
      # Raise the explicit column failure of the malformed table.
      raise ValueError(f"The table {tableBundle['TablePath']} misses the required column \"{requiredColumn}\".")
  # Initialize the sample-keyed lookup of the seed table.
  sampleLookup = {}
  # Iterate over every exported prediction row.
  for _, row in tableFrame.iterrows():
    # Store the Dice and the foreground probability of the sample under its name.
    sampleLookup[str(row["SampleName"])] = {"Dice"                     : float(row["Dice"]),
                                            "MeanForegroundProbability": float(row["MeanForegroundProbability"])}
  # Report the loaded table to the console.
  fprint(f"Loaded {len(sampleLookup)} sample row(s) from {tableBundle['TablePath']}")
  # Return the sample-keyed lookup of the seed table.
  return sampleLookup


# Resolve the learnability region of one sample of the cartography plane.
def ResolveCartographyRegion(meanDice, stdDice, highDice, lowDice, stdThreshold):
  '''
  Resolve the learnability region of one sample from its mean Dice and Dice spread.
  '''
  # Flag the ambiguous region when the cross-seed spread reaches the threshold.
  if (stdDice >= stdThreshold):
    # Return the ambiguous region label.
    return "Ambiguous"
  # Flag the easy-to-learn region when the mean Dice reaches the high boundary.
  if (meanDice >= highDice):
    # Return the easy-to-learn region label.
    return "EasyToLearn"
  # Flag the hard-to-learn region when the mean Dice stays below the low boundary.
  if (meanDice < lowDice):
    # Return the hard-to-learn region label.
    return "HardToLearn"
  # Return the borderline region label for the remaining samples.
  return "Borderline"


# Plot the cartography plane of the mean-versus-spread Dice landscape.
def PlotCartographyMap(sampleFrame, highDice, lowDice, stdThreshold, outputDir, dpi):
  '''
  Render the cartography plane with the region colors, boundaries, and candidates.
  '''
  # Define the region colors of the learnability regions.
  regionColors = {"EasyToLearn": "#55A868", "Borderline": "#4C72B0", "HardToLearn": "#C44E52", "Ambiguous": "#CCB974"}
  # Create the cartography figure.
  figure, axis = plt.subplots(figsize=(8.0, 6.0))
  # Iterate over every learnability region in the canonical order.
  for region in REGION_ORDER:
    # Filter the samples of the current region.
    regionFrame = sampleFrame[sampleFrame["Region"] == region]
    # Skip the empty regions.
    if (regionFrame.empty):
      # Continue to the next region.
      continue
    # Draw the scatter of the samples of the region.
    axis.scatter(regionFrame["MeanDice"], regionFrame["StdDice"], s=26, alpha=0.8, color=regionColors[region],
                 edgecolor="black", linewidth=0.3, label=f"{region} (n={len(regionFrame)})")
  # Filter the label-noise candidates of the plane.
  candidateFrame = sampleFrame[sampleFrame["IsCandidate"] == True]
  # Draw the candidate markers when any candidate exists.
  if (not candidateFrame.empty):
    # Draw the confident-but-wrong candidates as black crosses.
    axis.scatter(candidateFrame["MeanDice"], candidateFrame["StdDice"], s=110, marker="X", color="black", linewidth=1.2,
                 label=f"Label-noise candidate (n={len(candidateFrame)})")
  # Draw the vertical boundary of the easy-to-learn region.
  axis.axvline(highDice, color="gray", linestyle="--", lw=1.0, alpha=0.7)
  # Draw the vertical boundary of the hard-to-learn region.
  axis.axvline(lowDice, color="gray", linestyle="--", lw=1.0, alpha=0.7)
  # Draw the horizontal boundary of the ambiguous region.
  axis.axhline(stdThreshold, color="gray", linestyle="--", lw=1.0, alpha=0.7)
  # Resolve the upper spread limit of the axis so the threshold line stays visible.
  spreadMax = float(np.max(sampleFrame["StdDice"].to_numpy())) if (len(sampleFrame) > 0) else 0.0
  # Clamp the y-axis to a readable range around the threshold.
  axis.set_ylim([-0.01, max(0.15, 1.25 * max(spreadMax, stdThreshold))])
  # Set the axis labels and title of the plane.
  axis.set_xlabel("Mean Dice across the seed runs (the confidence axis)")
  # Set the y-axis label of the plane.
  axis.set_ylabel("Standard deviation of the Dice across the seed runs (the variability axis)")
  # Set the title of the plane with the sample count.
  axis.set_title(f"Dataset cartography ({len(sampleFrame)} samples)")
  # Add the region legend.
  axis.legend(loc="upper left", fontsize=8)
  # Add a light grid for readability.
  axis.grid(True, linestyle="--", alpha=0.6)
  # Tighten the layout of the figure.
  figure.tight_layout()
  # Save the figure to the output directory.
  figure.savefig(Path(outputDir) / "CartographyMap.png", dpi=dpi, bbox_inches="tight")
  # Close the figure to free the memory.
  plt.close(figure)
  # Report the completion of the figure.
  fprint(f"Cartography map saved to {outputDir}")


# Plot the learnability-region distribution of the whole split.
def PlotRegionDistribution(regionCounts, numSamples, outputDir, dpi):
  '''
  Render the bar figure of the learnability-region distribution.
  '''
  # Define the region colors of the learnability regions.
  regionColors = ["#55A868", "#4C72B0", "#C44E52", "#CCB974"]
  # Resolve the bar positions of the canonical regions.
  positions = np.arange(len(REGION_ORDER))
  # Resolve the sample counts of the canonical regions.
  counts = [int(regionCounts.get(region, 0)) for region in REGION_ORDER]
  # Create the region distribution figure.
  figure, axis = plt.subplots(figsize=(7.0, 5.0))
  # Draw the region bars with the canonical colors.
  axis.bar(positions, counts, width=0.6, color=regionColors, alpha=0.9, edgecolor="black", linewidth=0.6)
  # Annotate every bar with its count and fraction.
  for position, count in zip(positions, counts):
    # Place the count annotation above the current bar.
    axis.text(position, count + 0.02 * max(max(counts), 1),
              f"n={count} ({(count / numSamples if (numSamples > 0) else 0.0):.1%})", ha="center", va="bottom",
              fontsize=9)
  # Configure the tick positions and labels of the regions.
  axis.set_xticks(positions)
  # Assign the canonical region tick labels.
  axis.set_xticklabels(REGION_ORDER, rotation=20, ha="right")
  # Set the axis labels and title of the figure.
  axis.set_xlabel("Learnability region")
  # Set the y-axis label of the figure.
  axis.set_ylabel("Number of samples")
  # Set the title of the region distribution.
  axis.set_title(f"Learnability-region distribution ({numSamples} samples)")
  # Clamp the y-axis above the tallest bar so the annotations stay visible.
  axis.set_ylim([0.0, max(max(counts), 1) * 1.25])
  # Add a light grid for readability.
  axis.grid(True, axis="y", linestyle="--", alpha=0.6)
  # Tighten the layout of the figure.
  figure.tight_layout()
  # Save the figure to the output directory.
  figure.savefig(Path(outputDir) / "CartographyRegions.png", dpi=dpi, bbox_inches="tight")
  # Close the figure to free the memory.
  plt.close(figure)
  # Report the completion of the figure.
  fprint(f"Region distribution figure saved to {outputDir}")


# Plot the mean Dice per foreground-probability bin of the split.
def PlotConfidenceProfile(sampleFrame, numBins, outputDir, dpi):
  '''
  Render the mean Dice per bin of the mean foreground probability.
  '''
  # Resolve the bin edges of the foreground-probability axis.
  binEdges = np.linspace(0.0, 1.0, int(numBins) + 1)
  # Extract the mean foreground probabilities of the samples.
  probabilityValues = sampleFrame["MeanForegroundProbability"].to_numpy(dtype=np.float64)
  # Extract the mean Dice values of the samples.
  diceValues = sampleFrame["MeanDice"].to_numpy(dtype=np.float64)
  # Restrict the profile to the samples with finite foreground probabilities.
  finiteMask = np.isfinite(probabilityValues)
  # Digitize the finite probabilities into the bins.
  binIndexes = np.digitize(probabilityValues[finiteMask], binEdges) - 1
  # Initialize the profile collectors of the bins.
  binCenters, binMeanDice, binCounts = [], [], []
  # Iterate over every foreground-probability bin.
  for binIndex in range(int(numBins)):
    # Resolve the mask of the samples inside the bin.
    binMask = (binIndexes == binIndex)
    # Skip the empty bins.
    if (int(binMask.sum()) == 0):
      # Continue to the next bin.
      continue
    # Append the bin center.
    binCenters.append(0.5 * (binEdges[binIndex] + binEdges[binIndex + 1]))
    # Append the mean Dice of the bin.
    binMeanDice.append(float(np.mean(diceValues[finiteMask][binMask])))
    # Append the sample count of the bin.
    binCounts.append(int(binMask.sum()))
  # Create the confidence profile figure.
  figure, axis = plt.subplots(figsize=(7.5, 5.2))
  # Draw the mean Dice bars of the populated bins.
  axis.bar(binCenters, binMeanDice, width=(1.0 / max(int(numBins), 1)) * 0.9, color="#4C72B0", alpha=0.85,
           edgecolor="black", linewidth=0.5)
  # Draw the overall mean Dice reference line.
  axis.axhline(float(np.nanmean(diceValues)) if (np.any(np.isfinite(diceValues))) else 0.0, linestyle="--",
               color="black", lw=1.2, alpha=0.7, label="Overall mean Dice")
  # Annotate every bar with its sample count.
  for center, meanDice, count in zip(binCenters, binMeanDice, binCounts):
    # Place the sample count annotation above the bar.
    axis.text(center, meanDice + 0.015, f"n={count}", ha="center", va="bottom", fontsize=7)
  # Set the axis labels and title of the profile.
  axis.set_xlabel("Mean foreground probability across the seed runs (binned)")
  # Set the y-axis label of the profile.
  axis.set_ylabel("Mean Dice of the bin")
  # Set the title of the correctness profile.
  axis.set_title("Mean Dice per foreground-probability bin")
  # Clamp the axes to their meaningful ranges.
  axis.set_xlim([0.0, 1.0])
  # Clamp the y-axis to the unit interval with a small headroom.
  axis.set_ylim([0.0, 1.08])
  # Add the legend of the reference line.
  axis.legend(loc="best", fontsize=8)
  # Add a light grid for readability.
  axis.grid(True, axis="y", linestyle="--", alpha=0.6)
  # Tighten the layout of the figure.
  figure.tight_layout()
  # Save the figure to the output directory.
  figure.savefig(Path(outputDir) / "ConfidenceProfile.png", dpi=dpi, bbox_inches="tight")
  # Close the figure to free the memory.
  plt.close(figure)
  # Report the completion of the figure.
  fprint(f"Confidence profile saved to {outputDir}")


# Define the main entry point of the phase.
def Main():
  # Initialize the argument parser of the phase.
  parser = argparse.ArgumentParser(description="Dataset Cartography and Label-Noise Audit")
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
  # Resolve the target split of the cartography analysis.
  splitName = str(config.get("TargetSplit", "test"))
  # Normalize the split folder name of the target split.
  splitFolderName = splitName.lower().capitalize()
  # Report the split being analyzed.
  fprint(f"Using split \"{splitFolderName}\" for the dataset cartography analysis.")
  # Resolve the ranking metric of the reference experiment.
  statMetric = str(config.get("StatMetric", "Dice"))
  # Report the ranking metric being used.
  fprint(f"Using StatMetric \"{statMetric}\" for the reference experiment ranking.")
  # Extract the dataset cartography configuration section.
  cartographyConfig = config.get("DatasetCartography", {}) if (
    isinstance(config.get("DatasetCartography"), dict)) else {}
  # Read the mean-Dice boundary of the easy-to-learn region.
  highDice = float(cartographyConfig.get("HighDice", 0.9))
  # Read the mean-Dice boundary of the hard-to-learn region.
  lowDice = float(cartographyConfig.get("LowDice", 0.5))
  # Read the Dice-spread boundary of the ambiguous region.
  stdThreshold = float(cartographyConfig.get("StdThreshold", 0.1))
  # Read the minimum failing-seed agreement of the label-noise candidates.
  minAgreement = float(cartographyConfig.get("MinAgreement", 0.8))
  # Read the number of exported label-noise candidates.
  topCandidates = int(cartographyConfig.get("TopCandidates", 25))
  # Read the number of foreground-probability bins of the correctness profile.
  diceBins = int(cartographyConfig.get("DiceBins", 10))
  # Read the figure resolution of the exported figures.
  figureDpi = int(cartographyConfig.get("Dpi", 720))
  # Resolve the reference experiment of the analysis.
  experimentDir, bestRecord = ResolveReferenceExperiment(baseOutputDir, splitFolderName, statMetric)
  # Collect the per-seed detailed prediction tables of the experiment.
  seedTables, candidateNames = CollectSeedTables(experimentDir, splitFolderName)
  # Guard the absolute minimum of one usable seed table.
  if (len(seedTables) == 0):
    # Fail loudly because the cartography cannot run without a per-sample table.
    raise RuntimeError(
      f"No seed run of \"{experimentDir}\" carries the {splitFolderName}DetailedPredictions.csv table; discovered seed folders: {candidateNames if (len(candidateNames) > 0) else 'none'}.")
  # Report the usable seed tables of the analysis.
  fprint(f"Usable seed tables of the analysis: {[table['Name'] for table in seedTables]}")
  # Warn about the degenerate variability axis of a single-seed experiment.
  if (len(seedTables) == 1):
    # Report the single-seed fallback warning of the variability axis.
    fprint(
      f"WARNING: Only one seed table was found ({seedTables[0]['Name']}); the variability axis degenerates to zero, the ambiguous region stays empty, and a label-noise candidate requires the single seed to fail.")
  # Initialize the collector of the per-seed sample lookups.
  seedLookups = []
  # Iterate over every usable seed table with a progress bar.
  for tableBundle in tqdm(seedTables, desc="Loading seed tables", leave=False):
    # Load the sample-keyed lookup of the current seed table.
    seedLookups.append(LoadSeedTable(tableBundle))
  # Resolve the aligned sample-name list from the first seed table.
  sampleNames = list(seedLookups[0].keys())
  # Validate the identical sample sets of every seed table.
  for tableIdx, lookup in enumerate(seedLookups):
    # Compare the sorted sample-name sets of the current table against the first.
    if (sorted(lookup.keys()) != sorted(sampleNames)):
      # Fail loudly because the cartography requires the aligned sample set.
      raise RuntimeError(
        f"The seed table {seedTables[tableIdx]['Name']} covers a different sample set than {seedTables[0]['Name']}; the cartography analysis requires the identical aligned samples.")
  # Initialize the per-sample row collector of the cartography table.
  sampleRows = []
  # Iterate over every aligned sample of the split.
  for sampleName in sampleNames:
    # Collect the per-seed Dice values of the sample.
    diceAcrossSeeds = [lookup[sampleName]["Dice"] for lookup in seedLookups]
    # Collect the per-seed foreground probabilities of the sample.
    probabilityAcrossSeeds = [lookup[sampleName]["MeanForegroundProbability"] for lookup in seedLookups]
    # Compute the cross-seed mean Dice (the confidence axis).
    meanDice = float(np.mean(diceAcrossSeeds))
    # Compute the cross-seed population standard deviation of the Dice (the variability axis, degenerate to zero for a single seed).
    stdDice = float(np.std(diceAcrossSeeds))
    # Resolve the finite foreground probabilities of the sample.
    finiteProbabilities = [value for value in probabilityAcrossSeeds if (np.isfinite(value))]
    # Compute the cross-seed mean foreground probability of the sample.
    meanProbability = float(np.mean(finiteProbabilities)) if (len(finiteProbabilities) > 0) else float("nan")
    # Compute the failing-seed agreement (the fraction of seeds scoring below LowDice).
    failureAgreement = float(np.mean([value < lowDice for value in diceAcrossSeeds]))
    # Resolve the learnability region of the sample.
    region = ResolveCartographyRegion(meanDice, stdDice, highDice, lowDice, stdThreshold)
    # Resolve the label-noise candidate flag through the confident-but-wrong rule.
    isCandidate = (failureAgreement >= minAgreement) and (np.isfinite(meanProbability)) and (meanProbability >= 0.5)
    # Append the per-sample cartography row.
    sampleRows.append(
      {"SampleName"               : sampleName, "MeanDice": meanDice, "StdDice": stdDice,
       "MeanForegroundProbability": meanProbability, "FailureAgreement": failureAgreement, "Region": region,
       "IsCandidate"              : bool(isCandidate)})
  # Convert the per-sample rows into a DataFrame.
  sampleFrame = pandas.DataFrame(sampleRows)
  # Assemble the label-noise candidate rows sorted by the failing-seed agreement.
  candidateRows = sorted([row for row in sampleRows if (row["IsCandidate"])],
                         key=lambda row: (row["FailureAgreement"], row["MeanForegroundProbability"], row["MeanDice"]),
                         reverse=True)
  # Cap the candidate list at the configured number of exported candidates.
  candidateRows = candidateRows[:topCandidates]
  # Resolve the output directory of the phase.
  outputDir = Path(experimentDir) / "DatasetCartography"
  # Create the output directory of the phase.
  outputDir.mkdir(parents=True, exist_ok=True)
  # Export the per-sample cartography table with the documented columns.
  sampleFrame[["SampleName", "MeanDice", "StdDice", "Region", "IsCandidate"]].to_csv(outputDir / "Cartography.csv",
                                                                                     index=False)
  # Report the export of the cartography table.
  fprint(f"Per-sample cartography table saved to {outputDir / 'Cartography.csv'}")
  # Convert the candidate rows into a DataFrame with the documented columns even when the list is empty.
  candidateFrame = pandas.DataFrame(
    [{key: row[key] for key in ["SampleName", "MeanDice", "FailureAgreement", "MeanForegroundProbability"]} for row in
     candidateRows], columns=["SampleName", "MeanDice", "FailureAgreement", "MeanForegroundProbability"])
  # Export the label-noise candidate table.
  candidateFrame.to_csv(outputDir / "LabelNoiseCandidates.csv", index=False)
  # Report the label-noise audit summary.
  fprint(
    f"Label-noise audit: {len(candidateRows)} candidate(s) exported (failing-seed agreement >= {minAgreement:.0%} with a mean foreground probability >= 0.5).")
  # Resolve the region counts of the canonical regions.
  regionCounts = {region: int((sampleFrame["Region"] == region).sum()) for region in REGION_ORDER}
  # Plot the cartography plane of the samples.
  PlotCartographyMap(sampleFrame, highDice, lowDice, stdThreshold, outputDir, figureDpi)
  # Plot the learnability-region distribution of the split.
  PlotRegionDistribution(regionCounts, len(sampleFrame), outputDir, figureDpi)
  # Plot the mean Dice per foreground-probability bin.
  PlotConfidenceProfile(sampleFrame, diceBins, outputDir, figureDpi)
  # Assemble the summary dictionary with CamelCase keys.
  summaryDictionary = {
    "Experiment"               : str(bestRecord["ExperimentName"]),
    "TargetSplit"              : splitFolderName,
    "Seeds"                    : [table["Name"] for table in seedTables],
    "NumSamples"               : int(len(sampleFrame)),
    "SingleSeedFallback"       : bool(len(seedTables) == 1),
    "RegionBoundaries"         : {"HighDice"    : highDice, "LowDice": lowDice, "StdThreshold": stdThreshold,
                                  "MinAgreement": minAgreement},
    "RegionCounts"             : regionCounts,
    "RegionFractions"          : {region: (regionCounts[region] / len(sampleFrame) if (len(sampleFrame) > 0) else 0.0)
                                  for region in REGION_ORDER},
    "MeanDice"                 : float(np.mean(sampleFrame["MeanDice"].to_numpy())) if (len(sampleFrame) > 0) else 0.0,
    "MeanStdDice"              : float(np.mean(sampleFrame["StdDice"].to_numpy())) if (len(sampleFrame) > 0) else 0.0,
    "MeanForegroundProbability": float(np.nanmean(sampleFrame["MeanForegroundProbability"].to_numpy())) if (
      np.any(np.isfinite(sampleFrame["MeanForegroundProbability"].to_numpy()))) else None,
    "NumLabelNoiseCandidates"  : int(len(candidateRows)),
    "LabelNoiseCandidates"     : candidateRows,
  }
  # Write the summary dictionary to the summary JSON file.
  with open(outputDir / "CartographySummary.json", "w") as jsonFile:
    # Serialize the summary with the numpy-aware encoder.
    json.dump(summaryDictionary, jsonFile, indent=4, cls=NumpyEncoder)
  # Report the region summary to the console.
  fprint("Region distribution: " + ", ".join(
    f"{region}: {regionCounts[region]} ({summaryDictionary['RegionFractions'][region]:.1%})" for region in
    REGION_ORDER))
  # Assemble the human-readable interpretation text of the phase.
  interpretationLines = [
    "DATASET CARTOGRAPHY AND LABEL-NOISE AUDIT - INTERPRETATION",
    "",
    f"Experiment: {bestRecord['ExperimentName']} | Split: {splitFolderName} | Seeds: {[table['Name'] for table in seedTables]}",
    f"Samples analyzed: {len(sampleFrame)} aligned by SampleName across the exported per-seed prediction tables.",
    "",
    "Every sample was mapped onto the cartography plane: the confidence axis is the cross-seed mean Dice",
    "and the variability axis is the cross-seed standard deviation of the Dice. The plane is partitioned",
    f"into EasyToLearn (mean Dice >= {highDice}, spread < {stdThreshold}), HardToLearn (mean Dice < {lowDice},",
    f"spread < {stdThreshold}), Ambiguous (spread >= {stdThreshold}), and Borderline (the remainder).",
    "",
  ]
  # Append the region distribution sentence of the interpretation.
  interpretationLines.append("Region distribution: " + ", ".join(
    f"{region} = {regionCounts[region]} ({summaryDictionary['RegionFractions'][region]:.1%})" for region in
    REGION_ORDER) + ".")
  # Append the single-seed fallback note when applicable.
  if (len(seedTables) == 1):
    # Explain the degenerate variability axis of the single-seed fallback.
    interpretationLines.extend([
      "",
      "SINGLE-SEED FALLBACK: only one seed table was usable, so the variability axis is degenerate (the",
      "standard deviation of a single value is zero), the Ambiguous region stays empty by construction, and",
      "the regions are resolved from the mean Dice alone. Re-run the experiment with more seeds to obtain a",
      "meaningful variability axis.",
    ])
  # Append the label-noise finding of the interpretation.
  if (len(candidateRows) > 0):
    # Describe the exported label-noise candidates.
    interpretationLines.extend([
      "",
      f"The label-noise audit exported {len(candidateRows)} candidate(s) to LabelNoiseCandidates.csv: these samples",
      f"fail (Dice < {lowDice}) in at least {minAgreement:.0%} of the seed runs while their mean foreground probability",
      "stays >= 0.5, the confident-but-wrong signature of a suspicious annotation. Review their masks manually",
      "before the next training round.",
    ])
  else:
    # Describe the empty candidate list.
    interpretationLines.extend([
      "",
      "The label-noise audit found no candidate: no sample combines a consistent cross-seed failure with a",
      "confident mean foreground probability, so no confident-but-wrong annotation signature is present in",
      "this split under the configured thresholds.",
    ])
  # Append the profile paragraph of the interpretation.
  interpretationLines.extend([
    "",
    "The ConfidenceProfile figure reports the mean Dice per foreground-probability bin: a profile that",
    "collapses at high foreground probability while the Dice stays low marks systematically wrong but",
    "confident predictions, while a rising profile marks the healthy regime where confidence tracks",
    "correctness. Samples in the Ambiguous region respond to ensembling and longer training, samples in",
    "the HardToLearn region are the first candidates for annotation review or extra labels.",
  ])
  # Write the interpretation text next to the figures.
  with open(outputDir / "Interpretation.txt", "w") as textFile:
    # Write the assembled interpretation lines into the text file.
    textFile.write("\n".join(interpretationLines))
  # Print the completion message of the phase.
  fprint(f"Dataset cartography and label-noise audit complete. Results saved to {outputDir}")


# Execute the main entry point when run as a script.
if (__name__ == "__main__"):
  # Print the phase startup banner.
  fprint("Starting the dataset cartography and label-noise audit script.")
  # Execute the phase.
  Main()

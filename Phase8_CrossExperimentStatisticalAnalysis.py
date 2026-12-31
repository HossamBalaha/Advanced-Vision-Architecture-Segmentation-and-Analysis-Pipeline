# ===============================================================================
# PHASE 8 - CROSS-EXPERIMENT STATISTICAL ANALYSIS.
# ===============================================================================
# Statistical rigor across the experiment grid collected by Phase2B in RawResults.csv: the seed runs of every experiment on the TargetSplit are grouped per experiment name and the configured StatMetric column is analyzed in four steps - (a) descriptive statistics per experiment (mean, median, standard deviation, and a bootstrap 95 percent confidence interval of the seed values), (b) the per-experiment distribution figure overlaying a half-violin, a box layer, and the jittered seed points, (c) the paired significance tests (the HMB paired t-test and the HMB Wilcoxon signed-rank test with Cohen d effect sizes and Benjamini-Hochberg corrected p-values) over every ordered experiment pair sharing at least two paired seed runs, and (d) the HMB normality battery on every experiment carrying at least three seed values.
# The phase closes with the machine-readable summary (CrossExperimentSummary.json) and the plain-text interpretation of the findings (Interpretation.txt).
# All knobs come from the shared config.pytorch.yaml keys (TargetSplit, StatMetric, CrossStatBootstrap, CrossStatBootstrapSamples, CrossStatBootstrapSeed, and CrossStatAlpha) - every key defaults to a sensible value, so the analysis can run on a bare config.

# Import the argparse module for the command-line interface.
import argparse
# Import the json module for the summary serialization.
import json
# Import the numpy module for numeric array operations.
import numpy
# Import the pandas module for tabular operations.
import pandas
# Import the textwrap module for wrapping long axis labels.
import textwrap
# Import the warnings module for the global warning suppression.
import warnings
# Import the console printing helper of the HMB package.
from HMB.LoggingHelper import fprint
# Import the matplotlib publication style helper of the HMB package.
from HMB.PlotsHelper import UpdateMatplotlibSettings
# Import the configuration reader and the numpy-aware JSON encoder of the HMB package.
from HMB.SerializationHelper import NumpyEncoder, ReadProjectConfig
# Import the statistical helpers of the HMB package.
from HMB.StatisticalAnalysisHelper import (  # Import the statistical test helpers used by the cross-experiment analysis.
  BenjaminiHochberg,
  BootstrapConfidenceInterval,
  CohensDPaired,
  NormalityTests,
  PairedTTest,
  WilcoxonSignedRankTest,
)
# Import the pyplot interface of matplotlib.
from matplotlib import pyplot as plt
# Import the patch artist used by the layer legend.
from matplotlib.patches import Patch
# Import the Path module for filesystem paths.
from pathlib import Path
# Import the scipy statistics module for the Gaussian KDE of the half-violins.
from scipy import stats
# Import the seaborn library for the styled box layer of the distribution figure.
import seaborn as sns

# Define the mapping between the configured metric names and the RawResults.csv columns.
METRIC_COLUMN_MAP = {
  "Dice"         : "MeanDice",
  "IoU"          : "MeanIoU",
  "F1"           : "Weighted F1",
  "PixelAccuracy": "Micro Accuracy",
  "MCC"          : "Macro MCC",
}

# Define the ordered columns of the pairwise test table.
PAIRWISE_COLUMNS = [
  "ExperimentA", "ExperimentB", "SharedSeeds", "MeanDelta", "CohensD",
  "TStatistic", "PValueTTest", "PValueTTestBH",
  "WilcoxonStatistic", "PValueWilcoxon", "PValueWilcoxonBH", "Significant",
]

# Define the color palette of the per-experiment distribution layers.
DISTRIBUTION_COLORS = [
  "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
  "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD",
]


# Resolve the configured metric name into its RawResults.csv column.
def ResolveMetricColumn(metricKey):
  # Normalize the incoming metric name.
  cleanedKey = str(metricKey).strip()
  # Fall back to the mean Dice column when the configured name is not mapped.
  if (cleanedKey not in METRIC_COLUMN_MAP):
    # Report the fallback to the console.
    fprint(f"StatMetric \"{cleanedKey}\" is not one of {sorted(METRIC_COLUMN_MAP.keys())}; falling back to \"Dice\".")
    # Resolve the fallback metric name.
    cleanedKey = "Dice"
  # Return the mapped raw results column.
  return METRIC_COLUMN_MAP[cleanedKey]


# Collect the per-experiment seed-paired metric values of the target split.
def CollectExperimentValues(splitRecords, metricColumn):
  # Initialize the ordered mapping of the experiment names to their run values.
  experimentValues = {}
  # Coerce the metric column to numeric values with NaN coercion.
  numericValues = pandas.to_numeric(splitRecords[metricColumn], errors="coerce")
  # Iterate over every record of the target split.
  for recordIndex in range(len(splitRecords)):
    # Resolve the experiment name of the current record.
    experimentName = str(splitRecords["ExperimentName"].iloc[recordIndex])
    # Resolve the run name of the current record.
    runName = str(splitRecords["RunName"].iloc[recordIndex])
    # Resolve the numeric metric value of the current record.
    metricValue = numericValues.iloc[recordIndex]
    # Skip the record when its metric value is missing.
    if (pandas.isna(metricValue)):
      # Continue to the next record.
      continue
    # Register the experiment entry on first sight.
    if (experimentName not in experimentValues):
      # Initialize the run mapping of the experiment.
      experimentValues[experimentName] = {}
    # Store the metric value of the run (the latest record wins on duplicate run names).
    experimentValues[experimentName][runName] = float(metricValue)
  # Return the collected per-experiment run values.
  return experimentValues


# Compute the descriptive statistics row of one experiment.
def ComputeDescriptiveRow(experimentName, valuesArray, useBootstrap, numBootstrap, bootstrapSeed, alphaLevel):
  # Compute the arithmetic mean of the seed values.
  meanValue = float(numpy.mean(valuesArray))
  # Compute the median of the seed values.
  medianValue = float(numpy.median(valuesArray))
  # Compute the sample standard deviation when replicates exist.
  stdValue = float(numpy.std(valuesArray, ddof=1)) if (valuesArray.size > 1) else 0.0
  # Resolve the confidence bounds through the HMB bootstrap when it is enabled.
  if ((useBootstrap) and (valuesArray.size >= 2)):
    # Bootstrap the confidence interval of the mean with the shared seed.
    ciRecord = BootstrapConfidenceInterval(valuesArray, nBoot=numBootstrap, alpha=alphaLevel, seed=bootstrapSeed)
    # Extract the lower confidence bound.
    ciLow = float(ciRecord["low"])
    # Extract the upper confidence bound.
    ciHigh = float(ciRecord["high"])
  # Fall back to the raw percentile interval of the seed values.
  elif (valuesArray.size >= 2):
    # Compute the lower percentile bound.
    ciLow = float(numpy.percentile(valuesArray, 100.0 * alphaLevel / 2.0))
    # Compute the upper percentile bound.
    ciHigh = float(numpy.percentile(valuesArray, 100.0 * (1.0 - alphaLevel / 2.0)))
  # Collapse the interval onto the single observed value.
  else:
    # Set the lower bound to the single observed value.
    ciLow = meanValue
    # Set the upper bound to the single observed value.
    ciHigh = meanValue
  # Assemble the descriptive row with CamelCase keys.
  return {
    "ExperimentName": experimentName,
    "NumSeeds"      : int(valuesArray.size),
    "Mean"          : meanValue,
    "Median"        : medianValue,
    "Std"           : stdValue,
    "CiLow"         : ciLow,
    "CiHigh"        : ciHigh,
  }


# Plot the half-violin, box, and jittered seed points of every experiment.
def PlotMetricDistributions(experimentValues, metricColumn, splitLabel, outputDirectory, figureDpi, jitterSeed):
  # Resolve the sorted experiment names.
  experimentNames = sorted(experimentValues.keys())
  # Guard against an empty experiment grid.
  if (not experimentNames):
    # Print the empty-grid disclaimer.
    fprint("No experiment carries metric values on the target split. Skipping the distribution figure.")
    # Return without plotting.
    return
  # Initialize the list of the per-experiment seed value arrays.
  valueArrays = []
  # Iterate over every experiment name.
  for experimentName in experimentNames:
    # Collect the run names of the experiment in sorted order.
    runNames = sorted(experimentValues[experimentName].keys())
    # Assemble the metric values following the sorted run order.
    valueArrays.append(
      numpy.asarray([experimentValues[experimentName][runName] for runName in runNames], dtype=numpy.float64))
  # Concatenate every seed value to resolve the global vertical range.
  allValues = numpy.concatenate(valueArrays)
  # Resolve the global span of the metric axis.
  valueSpan = float(numpy.max(allValues) - numpy.min(allValues))
  # Guard the span against a fully degenerate grid.
  if (valueSpan <= 0.0):
    # Fall back to a unit span around the constant value.
    valueSpan = max(abs(float(numpy.min(allValues))), 1.0)
  # Initialize the long-form records consumed by the seaborn box layer.
  longRows = []
  # Iterate over every experiment with its seed values.
  for experimentName, valueArray in zip(experimentNames, valueArrays):
    # Iterate over every seed value of the experiment.
    for seedValue in valueArray:
      # Append the long-form record of the seed value.
      longRows.append({"Experiment": experimentName, "Metric": float(seedValue)})
  # Convert the long-form records into a DataFrame.
  longFrame = pandas.DataFrame(longRows)
  # Resolve the per-experiment color mapping of the layers.
  colorMap = {experimentName: DISTRIBUTION_COLORS[colorIndex % len(DISTRIBUTION_COLORS)] for colorIndex, experimentName
              in enumerate(experimentNames)}
  # Create the distribution figure sized by the experiment count.
  figure, axis = plt.subplots(figsize=(max(7.0, 2.6 * len(experimentNames)), 5.6))
  # Draw the styled box layer of every experiment through seaborn.
  sns.boxplot(data=longFrame, x="Experiment", y="Metric", order=experimentNames, hue="Experiment", palette=colorMap,
              legend=False, width=0.16, showfliers=False, ax=axis)
  # Initialize the deterministic jitter generator of the seed points.
  jitterRng = numpy.random.default_rng(jitterSeed)
  # Iterate over every experiment with its position and seed values.
  for position, (experimentName, valueArray) in enumerate(zip(experimentNames, valueArrays)):
    # Resolve the layer color of the current experiment.
    layerColor = colorMap[experimentName]
    # Draw the half-violin through a Gaussian KDE on the left side of the position.
    if ((valueArray.size >= 2) and (float(numpy.std(valueArray)) > 0.0)):
      # Resolve the vertical span of the seed values of the experiment.
      seedSpan = float(numpy.max(valueArray) - numpy.min(valueArray))
      # Build the evaluation grid padded by a fraction of the span.
      gridValues = numpy.linspace(float(numpy.min(valueArray)) - 0.35 * seedSpan,
                                  float(numpy.max(valueArray)) + 0.35 * seedSpan, 128)
      # Evaluate the Gaussian KDE of the seed values.
      densityValues = stats.gaussian_kde(valueArray)(gridValues)
      # Normalize the density into the half-violin widths.
      widthValues = 0.34 * densityValues / float(numpy.max(densityValues))
      # Fill the half-violin on the left of the experiment position.
      axis.fill_betweenx(gridValues, position - widthValues, position, color=layerColor, alpha=0.45, linewidth=0.0)
    # Draw a thin constant slab for the degenerate seed values.
    else:
      # Resolve the constant seed value of the experiment.
      constantValue = float(valueArray[0]) if (valueArray.size > 0) else 0.0
      # Fill a thin slab standing in for the degenerate KDE.
      axis.fill_betweenx([constantValue - 0.03 * valueSpan, constantValue + 0.03 * valueSpan], position - 0.06,
                         position, color=layerColor, alpha=0.45, linewidth=0.0)
    # Resolve the horizontal offsets of the jittered seed points.
    pointOffsets = jitterRng.uniform(-0.035, 0.035, size=int(valueArray.size))
    # Resolve the vertical jitters keeping overlapping seed points distinguishable.
    pointJitters = jitterRng.uniform(-0.015, 0.015, size=int(valueArray.size)) * valueSpan
    # Draw the jittered seed points on the right side of the position.
    axis.plot(position + 0.26 + pointOffsets, valueArray + pointJitters, marker="o", linestyle="none", markersize=5.0,
              color=layerColor, alpha=0.9, markeredgecolor="white", markeredgewidth=0.6)
  # Draw a zero reference line when the metric straddles zero.
  if ((float(numpy.min(allValues)) < 0.0) and (float(numpy.max(allValues)) > 0.0)):
    # Draw the dashed zero reference.
    axis.axhline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.5)
  # Wrap the experiment names for the x tick labels.
  tickLabels = [textwrap.fill(experimentName, width=22) for experimentName in experimentNames]
  # Assign the wrapped labels to the categorical ticks.
  axis.set_xticks(range(len(experimentNames)))
  # Set the wrapped tick labels.
  axis.set_xticklabels(tickLabels, fontsize=9)
  # Set the metric axis label.
  axis.set_ylabel(metricColumn, fontsize=10)
  # Set the experiment axis label.
  axis.set_xlabel("Experiment", fontsize=10)
  # Set the figure title describing the three layers.
  axis.set_title(f"Per-experiment {metricColumn} distributions on the {splitLabel} split (half-violin, box, seed runs)",
                 fontsize=12)
  # Assemble the proxy legend handles of the three layers.
  legendHandles = [
    Patch(facecolor="#4C72B0", alpha=0.45, edgecolor="none", label="Half-violin (KDE)"),
    Patch(facecolor="white", edgecolor="black", label="Box (IQR)"),
    plt.Line2D([0], [0], marker="o", linestyle="none", color="#4C72B0", markeredgecolor="white", label="Seed runs"),
  ]
  # Attach the layer legend to the axis.
  axis.legend(handles=legendHandles, loc="best", fontsize=8, frameon=True)
  # Resolve the export path of the distribution figure.
  outputPath = Path(outputDirectory) / "MetricDistributions.png"
  # Export the figure as a PNG with the configured resolution.
  plt.savefig(outputPath, dpi=figureDpi, bbox_inches="tight")
  # Close the figure to free memory.
  plt.close(figure)
  # Print the export path.
  fprint("Metric distribution figure saved to:", outputPath)


# Run the paired significance tests over every ordered experiment pair.
def RunPairwiseTests(experimentValues, alphaLevel):
  # Resolve the sorted experiment names.
  experimentNames = sorted(experimentValues.keys())
  # Initialize the list of the pairwise comparison rows.
  comparisonRows = []
  # Initialize the counter of the ordered pairs skipped for insufficient pairing.
  numSkippedPairs = 0
  # Iterate over every first experiment of the ordered pair.
  for indexA in range(len(experimentNames)):
    # Iterate over every second experiment of the ordered pair.
    for indexB in range(len(experimentNames)):
      # Skip the identity pair comparing an experiment with itself.
      if (indexA == indexB):
        # Continue to the second experiment.
        continue
      # Resolve the name of the first experiment.
      experimentA = experimentNames[indexA]
      # Resolve the name of the second experiment.
      experimentB = experimentNames[indexB]
      # Resolve the run names shared by the two experiments.
      sharedRuns = sorted(set(experimentValues[experimentA].keys()) & set(experimentValues[experimentB].keys()))
      # Skip the pair when fewer than two paired seed runs are shared.
      if (len(sharedRuns) < 2):
        # Count the skipped ordered pair.
        numSkippedPairs += 1
        # Continue to the second experiment.
        continue
      # Assemble the paired metric values of the first experiment following the shared run order.
      valuesA = numpy.asarray([experimentValues[experimentA][runName] for runName in sharedRuns], dtype=numpy.float64)
      # Assemble the paired metric values of the second experiment following the shared run order.
      valuesB = numpy.asarray([experimentValues[experimentB][runName] for runName in sharedRuns], dtype=numpy.float64)
      # Run the HMB paired t-test on the paired seed values.
      tTestRecord = PairedTTest(valuesA, valuesB)
      # Run the HMB Wilcoxon signed-rank test on the paired seed values.
      wilcoxonRecord = WilcoxonSignedRankTest(valuesA, valuesB)
      # Compute the mean paired delta in the B-minus-A direction.
      meanDelta = float(numpy.mean(valuesB - valuesA))
      # Compute the paired Cohen d in the B-minus-A direction (NaN marks zero-variance pairs).
      cohensD = float(CohensDPaired(valuesB, valuesA))
      # Assemble the comparison row with CamelCase keys.
      comparisonRows.append({
        "ExperimentA"      : experimentA,
        "ExperimentB"      : experimentB,
        "SharedSeeds"      : int(len(sharedRuns)),
        "MeanDelta"        : meanDelta,
        "CohensD"          : cohensD,
        "TStatistic"       : float(tTestRecord.get("t", float("nan"))),
        "PValueTTest"      : float(tTestRecord.get("pValue", float("nan"))),
        "WilcoxonStatistic": float(wilcoxonRecord.get("statistic", float("nan"))),
        "PValueWilcoxon"   : float(wilcoxonRecord.get("pValue", float("nan"))),
      })
  # Apply the Benjamini-Hochberg correction over every paired t-test p-value.
  tTestAdjusted = BenjaminiHochberg([comparisonRow["PValueTTest"] for comparisonRow in comparisonRows]) if (
    comparisonRows) else numpy.asarray([])
  # Apply the Benjamini-Hochberg correction over every Wilcoxon p-value.
  wilcoxonAdjusted = BenjaminiHochberg([comparisonRow["PValueWilcoxon"] for comparisonRow in comparisonRows]) if (
    comparisonRows) else numpy.asarray([])
  # Attach the corrected p-values and the significance flags to every comparison.
  for rowIndex in range(len(comparisonRows)):
    # Store the Benjamini-Hochberg corrected paired t-test p-value.
    comparisonRows[rowIndex]["PValueTTestBH"] = float(tTestAdjusted[rowIndex])
    # Store the Benjamini-Hochberg corrected Wilcoxon p-value.
    comparisonRows[rowIndex]["PValueWilcoxonBH"] = float(wilcoxonAdjusted[rowIndex])
    # Flag the pair as significant when both corrected tests stay below alpha.
    comparisonRows[rowIndex]["Significant"] = bool((comparisonRows[rowIndex]["PValueTTestBH"] < alphaLevel) and (
      comparisonRows[rowIndex]["PValueWilcoxonBH"] < alphaLevel))
  # Return the comparison rows and the skipped-pair count.
  return comparisonRows, numSkippedPairs


# Assess the normality of the seed values of every experiment.
def AssessExperimentNormality(experimentValues, alphaLevel):
  # Initialize the mapping of the experiment names to their normality records.
  normalityRecords = {}
  # Iterate over every experiment name in sorted order.
  for experimentName in sorted(experimentValues.keys()):
    # Collect the run names of the experiment in sorted order.
    runNames = sorted(experimentValues[experimentName].keys())
    # Assemble the seed values following the sorted run order.
    valuesArray = numpy.asarray([experimentValues[experimentName][runName] for runName in runNames],
                                dtype=numpy.float64)
    # Initialize the base record of the experiment.
    normalityRecord = {"NumSeeds": int(valuesArray.size), "Assessed": False, "Tests": {}, "AllNormal": None, "Note": ""}
    # Assess the experiment only when at least three seed values exist (the HMB battery refuses smaller samples).
    if (valuesArray.size >= 3):
      # Mark the experiment as assessed.
      normalityRecord["Assessed"] = True
      # Attempt the HMB normality battery on the seed values.
      try:
        # Run the Shapiro-Wilk based normality battery of the HMB package.
        testRecord = NormalityTests(valuesArray, alpha=alphaLevel)
        # Copy the per-test records into the experiment record.
        normalityRecord["Tests"] = {testKey: testEntry for testKey, testEntry in testRecord.items() if
                                    (testKey != "allNormal")}
        # Store the aggregate normality flag of the battery.
        normalityRecord["AllNormal"] = bool(testRecord.get("allNormal", False))
        # Note the inapplicability when no test had enough observations.
        if (not normalityRecord["Tests"]):
          # Record the note that no normality test was applicable.
          normalityRecord[
            "Note"] = "No normality test was applicable: the Shapiro-Wilk test needs at least 8 seed values."
      # Catch any assessment failure and record the reason.
      except Exception as errorRecord:
        # Record the failure note naming the exception class.
        normalityRecord["Note"] = f"Normality assessment failed with {type(errorRecord).__name__}."
    # Record the insufficient-seeds note otherwise.
    else:
      # Record the note that fewer than three seed values exist.
      normalityRecord["Note"] = "Not assessed: fewer than 3 seed values (the HMB normality battery needs at least 3)."
    # Store the record of the experiment.
    normalityRecords[experimentName] = normalityRecord
  # Return the per-experiment normality records.
  return normalityRecords


# Compose the plain-text interpretation lines of the cross-experiment statistics.
def ComposeInterpretationLines(splitLabel, metricColumn, alphaLevel, useBootstrap, numBootstrap, descriptiveRows,
                               comparisonRows, numSkippedPairs, normalityRecords):
  # Initialize the interpretation lines.
  lines = []
  # Resolve the confidence level in percent for the text.
  confidenceLevel = 100.0 * (1.0 - alphaLevel)
  # Append the title of the interpretation.
  lines.append("Cross-experiment statistical analysis - interpretation.")
  # Append the blank separator.
  lines.append("")
  # Compose the confidence source description of the descriptive intervals.
  confidenceSource = f"{numBootstrap} bootstrap resamples (HMB BootstrapConfidenceInterval, shared seed per experiment)" if (
    useBootstrap) else "the raw percentiles of the seed values"
  # Append the configuration echo.
  lines.append(
    f"Configuration: split={splitLabel}, metric column={metricColumn}, significance level alpha={alphaLevel}, CI source={confidenceSource}.")
  # Append the blank separator.
  lines.append("")
  # Append the descriptive statistics header.
  lines.append(
    f"Descriptive statistics per experiment ({len(descriptiveRows)} experiment(s), CrossExperimentStats.csv):")
  # Iterate over every descriptive row.
  for descriptiveRow in descriptiveRows:
    # Extract the experiment name.
    experimentName = descriptiveRow["ExperimentName"]
    # Extract the seed count.
    numSeeds = int(descriptiveRow["NumSeeds"])
    # Extract the mean value.
    meanValue = float(descriptiveRow["Mean"])
    # Extract the median value.
    medianValue = float(descriptiveRow["Median"])
    # Extract the standard deviation.
    stdValue = float(descriptiveRow["Std"])
    # Extract the lower confidence bound.
    ciLow = float(descriptiveRow["CiLow"])
    # Extract the upper confidence bound.
    ciHigh = float(descriptiveRow["CiHigh"])
    # Append the descriptive line of the experiment.
    lines.append(
      f"  {experimentName}: n={numSeeds} seed(s) | mean={meanValue:.6f} | median={medianValue:.6f} | std={stdValue:.6f} | {confidenceLevel:.1f}% CI=[{ciLow:.6f}, {ciHigh:.6f}].")
  # Resolve the experiment with the highest mean metric.
  bestRow = max(descriptiveRows, key=lambda descriptiveRow: float(descriptiveRow["Mean"]))
  # Append the best-mean line.
  lines.append(f"Best mean {metricColumn}: {bestRow['ExperimentName']} ({float(bestRow['Mean']):.6f}).")
  # Append the blank separator.
  lines.append("")
  # Append the distribution figure paragraph.
  lines.append(
    "Distribution figure (MetricDistributions.png): every experiment is drawn as a half-violin (a Gaussian KDE over its seed values), a box layer, and its jittered seed points; experiments with a single seed value or fully identical seed values collapse the half-violin into a thin slab because their KDE is degenerate.")
  # Append the blank separator.
  lines.append("")
  # Append the pairwise header.
  lines.append(
    f"Pairwise significance (PairwiseTests.csv): {len(comparisonRows)} ordered experiment pair(s) sharing at least 2 paired seed runs were tested; the mean delta is reported in the B-minus-A direction and both p-value families are Benjamini-Hochberg corrected across all ordered pairs.")
  # Initialize the list of the significant pair labels.
  significantLabels = []
  # Iterate over every comparison row.
  for comparisonRow in comparisonRows:
    # Extract the first experiment name.
    experimentA = comparisonRow["ExperimentA"]
    # Extract the second experiment name.
    experimentB = comparisonRow["ExperimentB"]
    # Extract the mean paired delta.
    meanDelta = float(comparisonRow["MeanDelta"])
    # Extract the paired Cohen d.
    cohensD = float(comparisonRow["CohensD"])
    # Extract the paired t-test p-value.
    pValueT = float(comparisonRow["PValueTTest"])
    # Extract the corrected paired t-test p-value.
    pValueTBH = float(comparisonRow["PValueTTestBH"])
    # Extract the Wilcoxon p-value.
    pValueW = float(comparisonRow["PValueWilcoxon"])
    # Extract the corrected Wilcoxon p-value.
    pValueWBH = float(comparisonRow["PValueWilcoxonBH"])
    # Extract the significance flag.
    isSignificant = bool(comparisonRow["Significant"])
    # Append the pairwise line of the comparison.
    lines.append(
      f"  {experimentA} vs {experimentB}: mean delta (B minus A) {meanDelta:+.6f} | Cohen d {cohensD:+.4f} | paired t p={pValueT:.6g} (BH {pValueTBH:.6g}) | Wilcoxon p={pValueW:.6g} (BH {pValueWBH:.6g}) | significant={isSignificant}.")
    # Collect the label of the significant pair.
    if (isSignificant):
      # Append the labeled significant pair.
      significantLabels.append(f"{experimentA} vs {experimentB} (delta {meanDelta:+.6f})")
  # Append the significance summary.
  if (significantLabels):
    # Append the list of the significant pairs.
    lines.append(f"Significant after correction (both BH-corrected p-values below alpha): {significantLabels}.")
  # Append the empty significance summary.
  else:
    # Append the note that no pair survived the correction.
    lines.append(
      "Significant after correction: no ordered pair is significant (a pair needs both BH-corrected p-values below alpha).")
  # Append the skipped-pairs summary.
  lines.append(
    f"Skipped pairs: {numSkippedPairs} ordered pair(s) were skipped because the two experiments share fewer than 2 paired seed runs.")
  # Append the blank separator.
  lines.append("")
  # Append the effect-size reading paragraph.
  lines.append(
    "Effect-size reading: the paired Cohen d is reported in the B-minus-A direction, so positive values mark the second experiment as better; absolute values near 0.2 read as small, near 0.5 as medium, and near 0.8 or beyond as large effects; NaN entries mark zero-variance pairs whose seed values are identical, where no effect size is definable.")
  # Append the blank separator.
  lines.append("")
  # Append the normality header.
  lines.append(
    "Normality note: the HMB NormalityTests battery runs on every experiment with at least 3 seed values (Shapiro-Wilk from 8 observations, with the wider tests from 20).")
  # Iterate over every normality record in sorted order.
  for experimentName in sorted(normalityRecords.keys()):
    # Resolve the record of the experiment.
    normalityRecord = normalityRecords[experimentName]
    # Extract the seed count of the experiment.
    numSeeds = int(normalityRecord["NumSeeds"])
    # Handle the assessed experiments.
    if (bool(normalityRecord["Assessed"])):
      # Extract the aggregate normality flag.
      allNormal = bool(normalityRecord["AllNormal"])
      # Initialize the per-test summary parts.
      testParts = []
      # Iterate over every available normality test.
      for testKey, testEntry in normalityRecord["Tests"].items():
        # Resolve the p-value of the test (None maps to not applicable).
        testPValue = testEntry.get("pValue", None)
        # Format the p-value part of the test.
        pValueText = "{:.6g}".format(float(testPValue)) if (testPValue is not None) else "n/a"
        # Resolve the normality verdict of the test.
        testNormal = bool(testEntry["isNormal"])
        # Append the per-test summary part.
        testParts.append(f"{testKey}: p={pValueText}, normal={testNormal}")
      # Append the assessed normality line when at least one test was applicable.
      if (testParts):
        # Append the assessed normality line with the per-test summary.
        lines.append(f"  {experimentName} ({numSeeds} seed(s)): allNormal={allNormal} ({', '.join(testParts)}).")
      # Append the note of the assessed experiment without an applicable test.
      else:
        # Append the recorded note of the experiment.
        lines.append(f"  {experimentName} ({numSeeds} seed(s)): {normalityRecord['Note']}")
    # Handle the unassessed experiments.
    else:
      # Append the recorded note of the experiment.
      lines.append(f"  {experimentName} ({numSeeds} seed(s)): {normalityRecord['Note']}")
  # Append the blank separator.
  lines.append("")
  # Resolve the experiments carrying fewer than two seed runs.
  belowTwoSeeds = [descriptiveRow["ExperimentName"] for descriptiveRow in descriptiveRows if
                   (int(descriptiveRow["NumSeeds"]) < 2)]
  # Append the caveat for the experiments with fewer than 2 seeds.
  if (belowTwoSeeds):
    # Append the caveat listing the affected experiments.
    lines.append(
      f"Caveat for experiments with fewer than 2 seed runs: {belowTwoSeeds}. Their confidence intervals collapse onto the single observed value and they cannot enter any paired test (every ordered pair touching them is skipped).")
  # Append the all-clear caveat.
  else:
    # Append the note that every experiment carries enough seeds for pairing.
    lines.append(
      "Caveat for experiments with fewer than 2 seed runs: none. Every experiment carries at least 2 seed runs, so every ordered pair could be tested.")
  # Append the power caveat.
  lines.append(
    f"Power caveat: with only 2 shared seed runs the paired t-test carries a single degree of freedom and the Wilcoxon signed-rank test has minimal resolution, so pairs that stay non-significant after correction should be read as inconclusive on this grid rather than as evidence of equivalence; the Benjamini-Hochberg correction over all {len(comparisonRows)} ordered pairs further raises the evidence bar.")
  # Return the interpretation lines.
  return lines


# Define the main execution block.
if (__name__ == "__main__"):
  # Print the startup banner.
  fprint("Starting the cross-experiment statistical analysis script.")
  # Suppress the library warnings raised by the small-sample statistical tests.
  warnings.filterwarnings("ignore")
  # Apply the publication style of the HMB package.
  UpdateMatplotlibSettings()

  # Initialize the argument parser for the command-line interface.
  parser = argparse.ArgumentParser(description="Cross-Experiment Statistical Analysis")
  # Add the command-line argument for the configuration file.
  parser.add_argument(
    "--config",
    type=str,
    default="config.pytorch.yaml",
    help="Path to the YAML or JSON configuration file"
  )
  # Parse the command-line arguments into a namespace object.
  args = parser.parse_args()
  # Load the configuration from the file.
  config = ReadProjectConfig(args.config)

  # Resolve the experiments base directory from the configured output directory.
  baseOutputDir = str(Path(config.get("OutputDir", "Results")).parent)
  # Print the resolved results directory.
  fprint("Getting the results from:", baseOutputDir)

  # Resolve the capitalized label of the target split.
  splitLabel = str(config.get("TargetSplit", "test")).strip().lower().capitalize()
  # Print the target split being used.
  fprint(f"Using split \"{splitLabel}\" for the cross-experiment statistics.")

  # Resolve the raw results column of the configured metric.
  metricColumn = ResolveMetricColumn(config.get("StatMetric", "Dice"))
  # Print the resolved metric column.
  fprint("Using metric column for the cross-experiment statistics:", metricColumn)

  # Read the bootstrap toggle of the descriptive confidence intervals.
  useBootstrap = bool(config.get("CrossStatBootstrap", True))
  # Read the requested number of bootstrap resamples.
  requestedSamples = int(config.get("CrossStatBootstrapSamples", 1000))
  # Clamp the resample count to the minimum accepted by the HMB bootstrap helper.
  numBootstrap = max(100, requestedSamples)
  # Report the clamp when it took effect.
  if (numBootstrap != requestedSamples):
    # Print the clamp notice.
    fprint(f"CrossStatBootstrapSamples={requestedSamples} is below the HMB minimum of 100; clamped to {numBootstrap}.")
  # Read the shared bootstrap seed.
  bootstrapSeed = int(config.get("CrossStatBootstrapSeed", 42))
  # Read the significance level used for the intervals and the tests.
  alphaLevel = float(config.get("CrossStatAlpha", 0.05))
  # Read the shared figure resolution knob with the SPEC default of 720.
  figureDpi = int(config.get("Visualization", {}).get("Dpi", 720))

  # Resolve the path of the raw results table.
  csvRawPath = Path(baseOutputDir) / "RawResults.csv"
  # Raise the informative error when the raw results table is missing.
  if (not csvRawPath.exists()):
    # Raise the missing-file error.
    raise FileNotFoundError(f"`RawResults.csv` not found at {csvRawPath}. Run the main pipeline and Phase2B first.")
  # Read the raw results table.
  records = pandas.read_csv(csvRawPath)
  # Filter the records of the target split.
  splitRecords = records[records["SplitName"] == splitLabel].copy()
  # Raise the informative error when the split carries no records.
  if (splitRecords.empty):
    # Raise the empty-split error.
    raise ValueError(f"No records found for split \"{splitLabel}\" in `RawResults.csv`.")
  # Raise the informative error when the metric column is missing.
  if (metricColumn not in splitRecords.columns):
    # Raise the missing-metric error.
    raise ValueError(
      f"Metric column \"{metricColumn}\" not found in `RawResults.csv` columns: {splitRecords.columns.tolist()}")
  # Print the number of analyzed records.
  fprint(f"Analyzing {len(splitRecords)} record(s) across {splitRecords['ExperimentName'].nunique()} experiment(s).")

  # Collect the per-experiment seed-paired metric values.
  experimentValues = CollectExperimentValues(splitRecords, metricColumn)
  # Raise the informative error when no metric value survived.
  if (not experimentValues):
    # Raise the empty-values error.
    raise ValueError(f"No usable \"{metricColumn}\" values were found on the {splitLabel} split of `RawResults.csv`.")

  # Create the output directory of the phase.
  outputDirectory = Path(baseOutputDir) / "CrossExperimentStatistics"
  # Create the directory tree when it does not exist yet.
  outputDirectory.mkdir(parents=True, exist_ok=True)

  # Initialize the list of the descriptive rows.
  descriptiveRows = []
  # Initialize the mapping of the experiment names to their sorted seed values.
  seedValueMap = {}
  # Resolve the confidence level in percent for the console reports.
  confidenceLevel = 100.0 * (1.0 - alphaLevel)
  # Iterate over every experiment name in sorted order.
  for experimentName in sorted(experimentValues.keys()):
    # Collect the run names of the experiment in sorted order.
    runNames = sorted(experimentValues[experimentName].keys())
    # Assemble the seed values following the sorted run order.
    valuesArray = numpy.asarray([experimentValues[experimentName][runName] for runName in runNames],
                                dtype=numpy.float64)
    # Compute the descriptive row of the experiment.
    descriptiveRow = ComputeDescriptiveRow(experimentName, valuesArray, useBootstrap, numBootstrap, bootstrapSeed,
                                           alphaLevel)
    # Append the row to the descriptive list.
    descriptiveRows.append(descriptiveRow)
    # Store the sorted seed values for the machine-readable summary.
    seedValueMap[experimentName] = [float(value) for value in valuesArray]
    # Extract the fields for the console report.
    numSeeds = int(descriptiveRow["NumSeeds"])
    # Extract the mean value.
    meanValue = float(descriptiveRow["Mean"])
    # Extract the median value.
    medianValue = float(descriptiveRow["Median"])
    # Extract the standard deviation.
    stdValue = float(descriptiveRow["Std"])
    # Extract the lower confidence bound.
    ciLow = float(descriptiveRow["CiLow"])
    # Extract the upper confidence bound.
    ciHigh = float(descriptiveRow["CiHigh"])
    # Print the descriptive summary of the experiment.
    fprint(
      f"{experimentName}: n={numSeeds} | Mean={meanValue:.6f} | Median={medianValue:.6f} | Std={stdValue:.6f} | {confidenceLevel:.1f}% CI=[{ciLow:.6f}, {ciHigh:.6f}]")
  # Convert the descriptive rows into a DataFrame.
  descriptiveFrame = pandas.DataFrame(descriptiveRows)
  # Export the descriptive statistics table.
  descriptiveFrame.to_csv(outputDirectory / "CrossExperimentStats.csv", index=False)
  # Print the export path of the descriptive table.
  fprint("Descriptive statistics table saved to:", outputDirectory / "CrossExperimentStats.csv")

  # Plot the per-experiment metric distributions.
  PlotMetricDistributions(experimentValues, metricColumn, splitLabel, outputDirectory, figureDpi, bootstrapSeed)

  # Run the paired significance tests over every ordered experiment pair.
  comparisonRows, numSkippedPairs = RunPairwiseTests(experimentValues, alphaLevel)
  # Print every pairwise comparison to the console.
  for comparisonRow in comparisonRows:
    # Extract the first experiment name.
    experimentA = comparisonRow["ExperimentA"]
    # Extract the second experiment name.
    experimentB = comparisonRow["ExperimentB"]
    # Extract the mean paired delta.
    meanDelta = float(comparisonRow["MeanDelta"])
    # Extract the paired Cohen d.
    cohensD = float(comparisonRow["CohensD"])
    # Extract the paired t-test p-value.
    pValueT = float(comparisonRow["PValueTTest"])
    # Extract the corrected paired t-test p-value.
    pValueTBH = float(comparisonRow["PValueTTestBH"])
    # Extract the Wilcoxon p-value.
    pValueW = float(comparisonRow["PValueWilcoxon"])
    # Extract the corrected Wilcoxon p-value.
    pValueWBH = float(comparisonRow["PValueWilcoxonBH"])
    # Extract the significance flag.
    isSignificant = bool(comparisonRow["Significant"])
    # Print the comparison summary.
    fprint(
      f"Pair {experimentA} vs {experimentB}: mean delta (B minus A) {meanDelta:+.6f} | Cohen d {cohensD:+.4f} | paired t p={pValueT:.6g} (BH {pValueTBH:.6g}) | Wilcoxon p={pValueW:.6g} (BH {pValueWBH:.6g}) | significant {isSignificant}")
  # Assemble the pairwise DataFrame with the documented column order (a header-only table when no pair qualified).
  comparisonFrame = pandas.DataFrame(comparisonRows, columns=PAIRWISE_COLUMNS)
  # Export the pairwise test table.
  comparisonFrame.to_csv(outputDirectory / "PairwiseTests.csv", index=False)
  # Print the export path of the pairwise table.
  fprint(
    f"Pairwise test table saved to: {outputDirectory / 'PairwiseTests.csv'} ({len(comparisonRows)} ordered pair(s), {numSkippedPairs} skipped for fewer than 2 shared seed runs)")

  # Assess the normality of the seed values of every experiment.
  normalityRecords = AssessExperimentNormality(experimentValues, alphaLevel)
  # Report the normality outcome of every experiment.
  for experimentName in sorted(normalityRecords.keys()):
    # Resolve the record of the experiment.
    normalityRecord = normalityRecords[experimentName]
    # Extract the assessment flag.
    wasAssessed = bool(normalityRecord["Assessed"])
    # Extract the aggregate normality flag.
    allNormal = normalityRecord["AllNormal"]
    # Extract the recorded note.
    noteText = str(normalityRecord["Note"])
    # Print the normality summary of the experiment.
    fprint(f"Normality of {experimentName}: assessed={wasAssessed}, allNormal={allNormal}, note={noteText}")

  # Initialize the JSON records of the per-experiment statistics.
  experimentRecords = []
  # Iterate over every descriptive row.
  for descriptiveRow in descriptiveRows:
    # Copy the descriptive row into the JSON record.
    experimentRecord = dict(descriptiveRow)
    # Attach the per-seed values of the experiment.
    experimentRecord["SeedValues"] = [float(value) for value in seedValueMap[descriptiveRow["ExperimentName"]]]
    # Append the JSON record.
    experimentRecords.append(experimentRecord)
  # Resolve the list of the significant ordered pairs.
  significantPairs = []
  # Iterate over every comparison row.
  for comparisonRow in comparisonRows:
    # Collect the pair label when the comparison is significant.
    if (bool(comparisonRow["Significant"])):
      # Append the labeled significant pair.
      significantPairs.append(f"{comparisonRow['ExperimentA']} vs {comparisonRow['ExperimentB']}")
  # Resolve the experiments carrying fewer than two seed runs.
  experimentsBelowTwoSeeds = [experimentName for experimentName in sorted(experimentValues.keys()) if
                              (len(experimentValues[experimentName]) < 2)]
  # Resolve the smallest seed count across the experiments.
  minSeedsPerExperiment = min([len(experimentValues[experimentName]) for experimentName in experimentValues.keys()])
  # Assemble the machine-readable summary with CamelCase keys.
  summaryDictionary = {
    "TargetSplit"             : splitLabel,
    "StatMetric"              : str(config.get("StatMetric", "Dice")),
    "MetricColumn"            : metricColumn,
    "Alpha"                   : alphaLevel,
    "BootstrapEnabled"        : useBootstrap,
    "BootstrapSamples"        : numBootstrap,
    "BootstrapSeed"           : bootstrapSeed,
    "NumExperiments"          : len(descriptiveRows),
    "MinSeedsPerExperiment"   : int(minSeedsPerExperiment),
    "ExperimentsBelowTwoSeeds": experimentsBelowTwoSeeds,
    "ExperimentStats"         : experimentRecords,
    "Normality"               : normalityRecords,
    "PairwiseTests"           : comparisonRows,
    "NumPairwiseComparisons"  : len(comparisonRows),
    "NumSkippedPairs"         : int(numSkippedPairs),
    "NumSignificantPairs"     : len(significantPairs),
    "SignificantPairs"        : significantPairs,
  }
  # Write the summary dictionary to the summary JSON file.
  with open(outputDirectory / "CrossExperimentSummary.json", "w") as jsonFile:
    # Serialize the summary with indentation and the numpy-aware encoder.
    json.dump(summaryDictionary, jsonFile, indent=4, cls=NumpyEncoder)
  # Print the export path of the summary.
  fprint("Cross-experiment summary saved to:", outputDirectory / "CrossExperimentSummary.json")

  # Compose the plain-text interpretation lines.
  interpretationLines = ComposeInterpretationLines(splitLabel, metricColumn, alphaLevel, useBootstrap, numBootstrap,
                                                   descriptiveRows, comparisonRows, numSkippedPairs, normalityRecords)
  # Write the interpretation text file.
  with open(outputDirectory / "Interpretation.txt", "w") as textFile:
    # Write the joined interpretation lines.
    textFile.write("\n".join(interpretationLines) + "\n")
  # Print the export path of the interpretation.
  fprint("Interpretation saved to:", outputDirectory / "Interpretation.txt")
  # Print the completion message.
  fprint("Cross-experiment statistical analysis complete. Results saved to", outputDirectory)

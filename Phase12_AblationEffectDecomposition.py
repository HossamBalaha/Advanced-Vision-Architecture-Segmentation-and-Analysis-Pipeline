# ===============================================================================
# PHASE 12 - ABLATION EFFECT DECOMPOSITION.
# ===============================================================================
# Matched-pair factor analysis of the experiment grid collected by Phase2B in RawResults.csv: the records of the TargetSplit are grouped into matched contexts (unique combinations of every configured factor), and within one context every factor except the studied one is identical, so comparing two factor values inside the same context isolates the marginal effect of that single factor.
# For every matched factor pair the seed runs are paired by their run names, the per-seed metric deltas (valueB minus valueA) are averaged into the mean delta, and the HMB bootstrap helper resamples the paired deltas into a confidence interval of the mean effect (BootstrapSamples resamples with BootstrapSeed); the comparison is flagged significant when the interval excludes zero.
# Comparisons sharing fewer than AblationEffect.MinSeedsForCI seed runs keep their mean delta but are reported without a confidence interval (a single shared seed cannot bound the mean, so such comparisons are never flagged significant).
# The phase closes with the per-comparison forest plots (one per factor), the pooled factor-value means figure, the machine-readable summary (AblationSummary.json), and the plain-text interpretation (Interpretation.txt).
# All knobs come from the optional AblationEffect section of config.pytorch.yaml (Factors, MinSeedsForCI, BootstrapSamples, BootstrapSeed, and Dpi - every key defaults to a sensible value, so the section can be omitted entirely).

# Import the argparse module for the command-line interface.
import argparse
# Import the json module for the summary serialization.
import json
# Import the numpy module for numeric array operations.
import numpy
# Import the pandas module for tabular operations.
import pandas
# Import the textwrap module for wrapping long labels.
import textwrap
# Import the warnings module for the global warning suppression.
import warnings
# Import the console printing helper of the HMB package.
from HMB.LoggingHelper import fprint
# Import the matplotlib publication style helper of the HMB package.
from HMB.PlotsHelper import UpdateMatplotlibSettings
# Import the configuration reader and the numpy-aware JSON encoder of the HMB package.
from HMB.SerializationHelper import NumpyEncoder, ReadProjectConfig
# Import the bootstrap confidence interval helper of the HMB package.
from HMB.StatisticalAnalysisHelper import BootstrapConfidenceInterval
# Import the pyplot interface of matplotlib.
from matplotlib import pyplot as plt
# Import the Path module for filesystem paths.
from pathlib import Path

# Define the mapping between the configured metric names and the RawResults.csv columns.
METRIC_COLUMN_MAP = {
  "Dice"         : "MeanDice",
  "IoU"          : "MeanIoU",
  "F1"           : "Weighted F1",
  "PixelAccuracy": "Micro Accuracy",
  "MCC"          : "Macro MCC",
}

# Define the ordered columns of the ablation comparison table.
COMPARISON_COLUMNS = ["Factor", "ValueA", "ValueB", "Context", "SharedSeeds", "MeanDelta", "CiLow", "CiHigh",
                      "Significant"]

# Define the default studied factors of the ablation grid (the columns Phase2B builds from the experiment names).
DEFAULT_FACTORS = ["ModelName", "OptimizerName", "BatchSize", "LossFunction"]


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


# Collect the matched comparisons of one factor across its shared contexts.
def CollectMatchedComparisons(recordsFrame, factorKey, metricColumn, otherFactorKeys):
  # Initialize the list holding the matched comparison rows.
  comparisonRows = []
  # Group the records by the context of the remaining factors.
  if (len(otherFactorKeys) > 0):
    # Resolve the context groups of the remaining factors.
    contextGroups = recordsFrame.groupby(otherFactorKeys, sort=True, dropna=False)
  # Treat the whole grid as a single context when no other factor exists.
  else:
    # Wrap the full frame into the single context group.
    contextGroups = [(None, recordsFrame)]
  # Iterate over every matched context group.
  for contextKey, contextFrame in contextGroups:
    # Normalize the context key into a tuple of values.
    contextTuple = contextKey if (isinstance(contextKey, tuple)) else (contextKey,)
    # Resolve the human-readable context description.
    if (len(otherFactorKeys) > 0):
      # Join the matched context factors into the description.
      contextDescription = " | ".join(
        "{}={}".format(factorName, factorValue) for factorName, factorValue in zip(otherFactorKeys, contextTuple))
    # Label the single context of a one-factor study.
    else:
      # Assign the all-experiments label.
      contextDescription = "AllExperiments"
    # Resolve the distinct factor values available inside the context.
    contextValues = sorted(contextFrame[factorKey].dropna().unique().tolist(), key=str)
    # Iterate over every first factor value of the pair.
    for valueIndex in range(len(contextValues)):
      # Iterate over every second factor value of the pair.
      for secondIndex in range(valueIndex + 1, len(contextValues)):
        # Resolve the first compared factor value in sorted order.
        valueA = str(contextValues[valueIndex])
        # Resolve the second compared factor value in sorted order.
        valueB = str(contextValues[secondIndex])
        # Collect the records of the first factor value.
        recordsA = contextFrame[contextFrame[factorKey].astype(str) == valueA]
        # Collect the records of the second factor value.
        recordsB = contextFrame[contextFrame[factorKey].astype(str) == valueB]
        # Resolve the run names shared by the two factor values.
        sharedRuns = sorted(set(recordsA["RunName"].astype(str)) & set(recordsB["RunName"].astype(str)))
        # Skip the pair when no shared seed run exists.
        if (not sharedRuns):
          # Continue to the next pair of factor values.
          continue
        # Initialize the list holding the paired metric values of the first side.
        metricAValues = []
        # Initialize the list holding the paired metric values of the second side.
        metricBValues = []
        # Iterate over every shared seed run of the pair.
        for runName in sharedRuns:
          # Resolve the metric value of the first factor value.
          metricA = recordsA.loc[recordsA["RunName"].astype(str) == runName, metricColumn]
          # Resolve the metric value of the second factor value.
          metricB = recordsB.loc[recordsB["RunName"].astype(str) == runName, metricColumn]
          # Skip the run when either metric value is missing.
          if ((len(metricA) == 0) or (len(metricB) == 0) or (pandas.isna(metricA.iloc[0])) or (
            pandas.isna(metricB.iloc[0]))):
            # Continue to the next shared run.
            continue
          # Append the paired metric value of the first side.
          metricAValues.append(float(metricA.iloc[0]))
          # Append the paired metric value of the second side.
          metricBValues.append(float(metricB.iloc[0]))
        # Skip the pair when no complete paired run survived.
        if (not metricAValues):
          # Continue to the next pair of factor values.
          continue
        # Convert the paired metric values of the first side into an array.
        metricAArray = numpy.asarray(metricAValues, dtype=numpy.float64)
        # Convert the paired metric values of the second side into an array.
        metricBArray = numpy.asarray(metricBValues, dtype=numpy.float64)
        # Compute the per-seed metric deltas in the B-minus-A direction.
        deltaArray = metricBArray - metricAArray
        # Append the matched comparison row with CamelCase keys.
        comparisonRows.append({
          "Factor"     : factorKey,
          "ValueA"     : valueA,
          "ValueB"     : valueB,
          "Context"    : contextDescription,
          "SharedSeeds": int(deltaArray.size),
          "MeanA"      : float(numpy.mean(metricAArray)),
          "MeanB"      : float(numpy.mean(metricBArray)),
          "MeanDelta"  : float(numpy.mean(deltaArray)),
          "StdDelta"   : float(numpy.std(deltaArray, ddof=1)) if (deltaArray.size > 1) else 0.0,
          "DeltaValues": deltaArray.tolist(),
        })
  # Return the matched comparison rows of the factor.
  return comparisonRows


# Bootstrap the confidence interval of the mean paired delta through the HMB helper.
def BootstrapMeanDeltaCI(deltaValues, numSamples, randomSeed, alphaLevel):
  # Convert the delta values into a NumPy array.
  deltaArray = numpy.asarray(deltaValues, dtype=numpy.float64)
  # Guard against empty delta arrays.
  if (deltaArray.size == 0):
    # Return the degenerate interval at zero.
    return 0.0, 0.0
  # Bootstrap the percentile interval of the mean delta with the mean statistic.
  ciRecord = BootstrapConfidenceInterval(deltaArray, nBoot=numSamples, alpha=alphaLevel, seed=randomSeed)
  # Return the lower and upper confidence bounds of the mean delta.
  return float(ciRecord["low"]), float(ciRecord["high"])


# Plot the forest of the matched comparisons of one factor.
def PlotEffectForest(comparisonRows, factorKey, metricColumn, outputDirectory, figureDpi):
  # Resolve the number of plotted comparisons.
  numComparisons = len(comparisonRows)
  # Guard against empty forests.
  if (numComparisons == 0):
    # Print the empty-forest disclaimer.
    fprint(f"No matched comparisons for the factor {factorKey}. Skipping its forest plot.")
    # Return without plotting.
    return
  # Resolve the comparison positions on the y-axis.
  positions = numpy.arange(numComparisons)[::-1]
  # Initialize the list for the formatted tick labels.
  tickLabels = []
  # Initialize the ordered set of the matched context factor names.
  contextKeys = []
  # Initialize the per-row significance colors of the forest.
  rowColors = []
  # Initialize the per-row non-estimable flags of the forest.
  rowNotEstimable = []
  # Initialize the per-row mean effect values of the forest.
  rowMeans = []
  # Initialize the per-row confidence interval bounds of the forest.
  rowBounds = []
  # Initialize the per-row right-hand annotation texts of the forest.
  rowAnnotations = []
  # Iterate over every comparison row to precompute its label, color, and annotation.
  for comparisonRow in comparisonRows:
    # Split the context string into individual key-value pairs.
    contextParts = [part.strip() for part in str(comparisonRow["Context"]).split("|") if (part.strip())]
    # Initialize the list of the context values of the current row.
    contextValues = []
    # Iterate over every context key-value pair.
    for part in contextParts:
      # Split the pair into its key and its value.
      key, _, value = part.partition("=")
      # Register the context key once to build the footnote order.
      if (key.strip() not in contextKeys):
        # Append the newly seen context key.
        contextKeys.append(key.strip())
      # Append the context value to the compact label parts.
      contextValues.append(value.strip())
    # Construct the compact tick label with slash-separated context values.
    compactLabel = "{} -> {} / {}".format(comparisonRow["ValueA"], comparisonRow["ValueB"], " / ".join(contextValues))
    # Wrap the compact label so that it never dominates the left margin.
    tickLabels.append(textwrap.fill(compactLabel, width=25))
    # Resolve the non-estimable flag of the comparison.
    notEstimable = (not comparisonRow.get("CIEstimable", True)) or (numpy.isnan(float(comparisonRow["CiLow"]))) or (
      numpy.isnan(float(comparisonRow["CiHigh"])))
    # Store the non-estimable flag of the current row.
    rowNotEstimable.append(notEstimable)
    # Resolve the significance color of the comparison.
    if (notEstimable):
      # Set the color to gray for non-estimable comparisons.
      rowColor = "#7F7F7F"
    # Handle the significantly positive comparisons.
    elif (float(comparisonRow["CiLow"]) > 0.0):
      # Set the color to green for significantly positive comparisons.
      rowColor = "#55A868"
    # Handle the significantly negative comparisons.
    elif (float(comparisonRow["CiHigh"]) < 0.0):
      # Set the color to red for significantly negative comparisons.
      rowColor = "#C44E52"
    # Handle the non-significant comparisons.
    else:
      # Set the color to blue for non-significant comparisons.
      rowColor = "#4C72B0"
    # Store the significance color of the current row.
    rowColors.append(rowColor)
    # Store the mean effect value of the current row.
    rowMeans.append(float(comparisonRow["MeanDelta"]))
    # Store the confidence interval bounds of the current row.
    rowBounds.append((float(comparisonRow["CiLow"]), float(comparisonRow["CiHigh"])))
    # Compose the right-hand annotation of a non-estimable comparison.
    if (notEstimable):
      # Format the text for the non-estimable comparison.
      annotationText = "{:+.4f} ({} shared seed(s), no CI)".format(float(comparisonRow["MeanDelta"]),
                                                                   int(comparisonRow["SharedSeeds"]))
    # Compose the right-hand annotation of an estimable comparison.
    else:
      # Compose the interval annotation of the comparison.
      annotationText = "{:+.4f} [{:+.4f}, {:+.4f}] ({} shared seed(s))".format(float(comparisonRow["MeanDelta"]),
                                                                               float(comparisonRow["CiLow"]),
                                                                               float(comparisonRow["CiHigh"]),
                                                                               int(comparisonRow["SharedSeeds"]))
    # Store the annotation text of the current row.
    rowAnnotations.append(annotationText)
  # Resolve the tallest wrapped tick label so every row keeps its full label readable.
  maxLabelLines = max([label.count("\n") + 1 for label in tickLabels]) if (tickLabels) else 1
  # Derive the row height from the wrapped label line count so multi-line labels never overlap vertically.
  rowHeight = max(0.30, 0.155 * maxLabelLines + 0.13)
  # Resolve the total figure height from the rows plus the header and footer margins.
  figureHeight = rowHeight * numComparisons + 2.0
  # Create the forest axis plus a detached annotation axis placed outside of it.
  figure, (axis, annotationAxis) = plt.subplots(ncols=2, figsize=(12.4, figureHeight),
                                                gridspec_kw={"width_ratios": [2.35, 1.15], "wspace": 0.06})
  # Hide the frame and ticks of the annotation axis.
  annotationAxis.set_axis_off()
  # Constrain the annotation axis to a unit horizontal range.
  annotationAxis.set_xlim(0.0, 1.0)
  # Tighten the vertical limits of the forest axis to condense the height.
  axis.set_ylim(-0.75, numComparisons - 0.25)
  # Mirror the forest limits on the annotation axis to keep the rows aligned.
  annotationAxis.set_ylim(axis.get_ylim())
  # Iterate over every precomputed row with its y-axis position.
  for position, rowColor, notEstimable, rowMean, rowBound, annotationText in zip(positions, rowColors, rowNotEstimable,
                                                                                 rowMeans, rowBounds, rowAnnotations):
    # Draw the confidence interval whisker of the comparison.
    if (not notEstimable):
      # Draw the whisker only for estimable confidence intervals.
      axis.plot([rowBound[0], rowBound[1]], [position, position], color=rowColor, lw=1.8, alpha=0.9,
                solid_capstyle="round")
    # Draw the mean effect marker of the comparison.
    axis.plot(rowMean, position, "o", color=rowColor, markersize=4.5)
    # Place the annotation in the detached right-hand column outside the forest.
    annotationAxis.text(0.0, position, annotationText, transform=annotationAxis.get_yaxis_transform(), ha="left",
                        va="center", fontsize=7.0, clip_on=False)
  # Draw the zero effect reference line.
  axis.axvline(0.0, color="black", linestyle="--", lw=1.1, alpha=0.7)
  # Configure the tick positions of the forest.
  axis.set_yticks(positions)
  # Set the compact wrapped labels on the y-axis.
  axis.set_yticklabels(tickLabels, fontsize=7.5)
  # Reduce the tick padding to keep the condensed rows readable.
  axis.tick_params(axis="y", length=0, pad=2)
  # Set the x-axis label describing the delta direction.
  axis.set_xlabel(f"Mean {metricColumn} delta (B versus A)", fontsize=9)
  # Set the y-axis label with a dagger referencing the footnote.
  axis.set_ylabel("Matched comparison \u2020", fontsize=9)
  # Compose the title of the forest.
  titleText = f"Ablation effect forest - {factorKey} (green: significantly positive, red: significantly negative, gray: no CI - too few shared seeds)"
  # Apply text wrapping to the title with the padding the wrapped block needs.
  axis.set_title(textwrap.fill(titleText, width=96), pad=12.0)
  # Add a light grid for readability.
  axis.grid(True, axis="x", linestyle="--", alpha=0.6)
  # Resolve the ordered context description of the footnote.
  contextOrder = " / ".join(contextKeys) if (contextKeys) else "matched factors"
  # Compose the wrapped footnote text of the forest.
  footnoteText = textwrap.fill(
    "\u2020 Notation: A -> B / the trailing values are the matched context factors held fixed ({}); the mean delta is reported in the B-minus-A direction of {}.".format(
      contextOrder, metricColumn), width=130)
  # Add the wrapped footnote below the figure canvas so it can never collide with the axis decorations.
  figure.text(0.5, -0.025, footnoteText, ha="center", va="top", fontsize=9)
  # Tighten the layout of the axes pair, falling back to the constrained layout when the axes are incompatible.
  try:
    # Attempt the classic tight layout of the axes pair.
    figure.tight_layout()
  # Catch the layout failures of the tight layout engine.
  except (ValueError, TypeError):
    # Fall back to the constrained layout engine which tolerates incompatible axes.
    figure.set_layout_engine("constrained")
    # Report the layout fallback.
    fprint("tight_layout incompatible with the forest axes; switched to the constrained layout.")
  # Resolve the export path of the forest figure.
  outputPath = Path(outputDirectory) / f"AblationForest_{factorKey}.png"
  # Export the forest figure as a PNG with the configured resolution.
  plt.savefig(outputPath, dpi=figureDpi, bbox_inches="tight")
  # Close the figure to free memory.
  plt.close(figure)
  # Print the export path of the forest.
  fprint(f"Ablation forest of {factorKey} saved to {outputPath}")


# Plot the pooled mean metric of every factor value.
def PlotPooledFactorMeans(factorSummaries, metricColumn, outputDirectory, figureDpi):
  # Resolve the studied factor keys.
  factorKeys = list(factorSummaries.keys())
  # Guard against empty factor summaries.
  if (not factorKeys):
    # Print the empty-summaries disclaimer.
    fprint("No factor value summaries were collected. Skipping the pooled means figure.")
    # Return without plotting.
    return
  # Create one subplot per studied factor.
  figure, axes = plt.subplots(1, len(factorKeys), figsize=(4.2 * len(factorKeys), 5.0))
  # Normalize the axes into an iterable of single axes.
  axesIterable = numpy.atleast_1d(axes)
  # Iterate over every factor key with its subplot.
  for axis, factorKey in zip(axesIterable, factorKeys):
    # Resolve the factor value summaries of the factor.
    valueRows = factorSummaries[factorKey]
    # Resolve the bar positions of the factor values.
    positions = numpy.arange(len(valueRows))
    # Draw the pooled means with their standard-deviation whiskers.
    axis.bar(positions, [valueRow["MetricMean"] for valueRow in valueRows],
             yerr=[valueRow["MetricStd"] for valueRow in valueRows], capsize=4, color="#4C72B0", alpha=0.85)
    # Configure the tick positions of the subplot.
    axis.set_xticks(positions)
    # Assign the factor value tick labels.
    axis.set_xticklabels([str(valueRow["Value"]) for valueRow in valueRows], rotation=30, ha="right", fontsize=9)
    # Set the factor axis label.
    axis.set_xlabel(factorKey, fontsize=10)
    # Set the metric axis label.
    axis.set_ylabel(f"Pooled mean {metricColumn}", fontsize=10)
    # Resolve the total run count of the factor.
    totalRuns = sum(int(valueRow["NumRecords"]) for valueRow in valueRows)
    # Set the subplot title with the run count.
    axis.set_title(f"{factorKey} ({totalRuns} runs)", fontsize=11)
    # Add a light grid for readability.
    axis.grid(True, axis="y", linestyle="--", alpha=0.6)
  # Resolve the export path of the pooled means figure.
  outputPath = Path(outputDirectory) / "AblationPooledMeans.png"
  # Export the pooled means figure as a PNG with the configured resolution.
  plt.savefig(outputPath, dpi=figureDpi, bbox_inches="tight")
  # Close the figure to free memory.
  plt.close(figure)
  # Print the export path of the pooled means figure.
  fprint(f"Pooled factor-value means figure saved to {outputPath}")


# Compose the plain-text interpretation lines of the ablation decomposition.
def ComposeInterpretationLines(splitLabel, metricColumn, alphaLevel, factorKeys, minSeedsForCI, bootstrapSamples,
                               bootstrapSeed, comparisonRows, factorSummaries, factorsWithoutComparisons,
                               numNotEstimable):
  # Initialize the interpretation lines.
  lines = []
  # Resolve the confidence level in percent for the text.
  confidenceLevel = 100.0 * (1.0 - alphaLevel)
  # Append the title of the interpretation.
  lines.append("Ablation effect decomposition - interpretation.")
  # Append the blank separator.
  lines.append("")
  # Append the configuration echo.
  lines.append(
    f"Configuration: split={splitLabel}, metric column={metricColumn}, factors={factorKeys}, bootstrap={bootstrapSamples} resamples with seed {bootstrapSeed}, confidence level {confidenceLevel:.1f} percent, minimum shared seeds for a CI={minSeedsForCI}.")
  # Append the matched-design description.
  lines.append(
    "Matched design: within one context every factor except the studied one is held fixed, the seed runs of two factor values are paired by their run names, and the reported delta is the mean of the per-seed deltas in the B-minus-A direction of the compared factor values.")
  # Append the blank separator.
  lines.append("")
  # Iterate over every studied factor.
  for factorKey in factorKeys:
    # Resolve the comparisons of the current factor.
    factorRows = [comparisonRow for comparisonRow in comparisonRows if (comparisonRow["Factor"] == factorKey)]
    # Append the factor header.
    lines.append(f"Factor {factorKey}: {len(factorRows)} matched comparison(s).")
    # Handle the factors without any matched pair.
    if (not factorRows):
      # Append the note that no marginal effect could be isolated.
      lines.append(
        "  No matched pair exists for this factor (the grid carries a single value or no context shared by two values), so no marginal effect can be isolated.")
    # Iterate over every comparison of the factor.
    for comparisonRow in factorRows:
      # Extract the first compared factor value.
      valueA = comparisonRow["ValueA"]
      # Extract the second compared factor value.
      valueB = comparisonRow["ValueB"]
      # Extract the matched context description.
      contextDescription = comparisonRow["Context"]
      # Extract the mean paired delta.
      meanDelta = float(comparisonRow["MeanDelta"])
      # Extract the shared seed count.
      sharedSeeds = int(comparisonRow["SharedSeeds"])
      # Handle the comparison with an estimable confidence interval.
      if (bool(comparisonRow["CIEstimable"])):
        # Extract the lower confidence bound.
        ciLow = float(comparisonRow["CiLow"])
        # Extract the upper confidence bound.
        ciHigh = float(comparisonRow["CiHigh"])
        # Extract the significance flag.
        isSignificant = bool(comparisonRow["Significant"])
        # Append the comparison line with its interval.
        lines.append(
          f"  {valueA} -> {valueB} under [{contextDescription}]: mean delta {meanDelta:+.6f}, {confidenceLevel:.1f}% CI [{ciLow:+.6f}, {ciHigh:+.6f}] over {sharedSeeds} shared seed(s), significant={isSignificant}.")
      # Handle the comparison without an estimable confidence interval.
      else:
        # Append the comparison line without an interval.
        lines.append(
          f"  {valueA} -> {valueB} under [{contextDescription}]: mean delta {meanDelta:+.6f} over {sharedSeeds} shared seed(s); no CI (fewer than {minSeedsForCI} shared seeds), never flagged significant.")
    # Resolve the pooled value summaries of the factor.
    valueRows = factorSummaries.get(factorKey, [])
    # Handle the factors with pooled value summaries.
    if (valueRows):
      # Rank the factor values by their pooled mean metric.
      rankedRows = sorted(valueRows, key=lambda valueRow: float(valueRow["MetricMean"]), reverse=True)
      # Compose the pooled ranking text of the factor values.
      rankingText = ", ".join("{} (mean {:.6f} over {} runs)".format(valueRow["Value"], float(valueRow["MetricMean"]),
                                                                     int(valueRow["NumRecords"])) for valueRow in
                              rankedRows)
      # Append the pooled ranking line.
      lines.append(f"  Pooled means across the whole {splitLabel} grid: {rankingText}.")
    # Append the blank separator between the factors.
    lines.append("")
  # Resolve the number of the significant comparisons.
  numSignificant = sum(1 for comparisonRow in comparisonRows if (bool(comparisonRow["Significant"])))
  # Compose the empty-factor list text.
  factorsWithoutText = ", ".join(factorsWithoutComparisons) if (factorsWithoutComparisons) else "none"
  # Append the global summary line.
  lines.append(
    f"Summary: {len(comparisonRows)} matched comparison(s) across {len(factorKeys)} factor(s); {numSignificant} significant (the bootstrap CI excludes zero); {numNotEstimable} without an estimable CI; factors without any matched pair: {factorsWithoutText}.")
  # Append the blank separator.
  lines.append("")
  # Append the caveats paragraph.
  lines.append(
    "Caveats: significance is decided by the bootstrap confidence interval of the mean paired delta excluding zero (no p-value correction is applied in this phase, so the flags should be read jointly with the interval widths); comparisons sharing fewer seeds than MinSeedsForCI keep their mean delta but never receive a CI or a significance flag; identical paired deltas collapse the bootstrap interval onto the delta itself, which then flags significance whenever the common delta is nonzero; and the pooled factor-value means average over every run of the grid, so they ignore the matched-context isolation and serve only as a coarse ranking of the factor values.")
  # Return the interpretation lines.
  return lines


# Define the main execution block.
if (__name__ == "__main__"):
  # Print the startup banner.
  fprint("Starting the ablation effect decomposition script.")
  # Suppress the library warnings raised by the small-sample statistics.
  warnings.filterwarnings("ignore")
  # Apply the publication style of the HMB package.
  UpdateMatplotlibSettings()

  # Initialize the argument parser for the command-line interface.
  parser = argparse.ArgumentParser(description="Ablation Effect Decomposition")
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
  fprint(f"Using split \"{splitLabel}\" for the ablation analysis.")

  # Resolve the raw results column of the configured metric.
  metricColumn = ResolveMetricColumn(config.get("StatMetric", "Dice"))
  # Print the resolved metric column.
  fprint("Using metric column for the ablation analysis:", metricColumn)

  # Extract the ablation effect configuration section.
  ablationConfig = config.get("AblationEffect", {})
  # Read the studied factor keys of the ablation grid.
  factorKeys = [str(factorKey) for factorKey in ablationConfig.get("Factors", DEFAULT_FACTORS)]
  # Print the studied factors.
  fprint("Studied factors:", factorKeys)
  # Raise the informative error when no factor was configured.
  if (not factorKeys):
    # Raise the empty-factor-list error.
    raise ValueError("AblationEffect.Factors must list at least one column of `RawResults.csv`.")
  # Read the minimum number of shared seed runs required for a confidence interval.
  minSeedsForCI = int(ablationConfig.get("MinSeedsForCI", 2))
  # Print the minimum shared-seed requirement of the confidence intervals.
  fprint(f"Confidence intervals require at least {minSeedsForCI} shared seed run(s) per comparison.")
  # Read the requested number of bootstrap resamples of the mean effects.
  requestedSamples = int(ablationConfig.get("BootstrapSamples", 1000))
  # Clamp the resample count to the minimum accepted by the HMB bootstrap helper.
  bootstrapSamples = max(100, requestedSamples)
  # Report the clamp when it took effect.
  if (bootstrapSamples != requestedSamples):
    # Print the clamp notice.
    fprint(
      f"AblationEffect.BootstrapSamples={requestedSamples} is below the HMB minimum of 100; clamped to {bootstrapSamples}.")
  # Read the shared bootstrap seed of the mean-effect intervals.
  bootstrapSeed = int(ablationConfig.get("BootstrapSeed", 42))
  # Read the significance level used for the confidence intervals.
  alphaLevel = float(config.get("CrossStatAlpha", 0.05))
  # Read the figure resolution of the exported figures.
  figureDpi = int(ablationConfig.get("Dpi", 720))
  # Resolve the confidence level in percent for the console reports.
  confidenceLevel = 100.0 * (1.0 - alphaLevel)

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
  # Validate the configured factor keys against the records.
  missingFactors = [factorKey for factorKey in factorKeys if (factorKey not in splitRecords.columns)]
  # Raise the informative error when factor columns are missing.
  if (missingFactors):
    # Raise the missing-factor error.
    raise ValueError(
      f"Factor columns {missingFactors} not found in `RawResults.csv` columns: {splitRecords.columns.tolist()}")
  # Print the number of analyzed records.
  fprint(f"Analyzing {len(splitRecords)} record(s) across {splitRecords['ExperimentName'].nunique()} experiment(s).")

  # Create the output directory of the phase.
  outputDirectory = Path(baseOutputDir) / "AblationEffectAnalysis"
  # Create the directory tree when it does not exist yet.
  outputDirectory.mkdir(parents=True, exist_ok=True)

  # Initialize the list holding the matched comparison rows of all factors.
  allComparisonRows = []
  # Initialize the dictionary holding the per-factor value summaries.
  factorSummaries = {}
  # Initialize the counter of the comparisons without an estimable interval.
  numNotEstimable = 0
  # Initialize the list of the factors without any matched comparison.
  factorsWithoutComparisons = []
  # Iterate over every studied factor key.
  for factorKey in factorKeys:
    # Print the factor being analyzed.
    fprint(f"Analyzing the factor: {factorKey}")
    # Resolve the remaining factor keys defining the matched contexts.
    otherFactorKeys = [otherKey for otherKey in factorKeys if (otherKey != factorKey)]
    # Collect the matched comparisons of the current factor.
    comparisonRows = CollectMatchedComparisons(splitRecords, factorKey, metricColumn, otherFactorKeys)
    # Register the factor when no matched comparison exists for it.
    if (not comparisonRows):
      # Append the factor to the without-comparisons list.
      factorsWithoutComparisons.append(factorKey)
    # Iterate over every matched comparison of the factor.
    for comparisonRow in comparisonRows:
      # Stamp whether the comparison carries enough shared seeds for a CI.
      comparisonRow["CIEstimable"] = bool(int(comparisonRow["SharedSeeds"]) >= minSeedsForCI)
      # Bootstrap the confidence interval of the estimable comparisons only.
      if (comparisonRow["CIEstimable"]):
        # Bootstrap the confidence interval of the mean effect.
        ciLow, ciHigh = BootstrapMeanDeltaCI(comparisonRow["DeltaValues"], bootstrapSamples, bootstrapSeed, alphaLevel)
        # Stamp the lower confidence bound of the mean effect.
        comparisonRow["CiLow"] = ciLow
        # Stamp the upper confidence bound of the mean effect.
        comparisonRow["CiHigh"] = ciHigh
        # Stamp the significance flag of the comparison.
        comparisonRow["Significant"] = bool((ciLow > 0.0) or (ciHigh < 0.0))
        # Print the matched comparison summary with its interval.
        fprint(
          f"  {comparisonRow['ValueA']} -> {comparisonRow['ValueB']} under [{comparisonRow['Context']}]: mean delta {float(comparisonRow['MeanDelta']):+.6f}, {confidenceLevel:.1f}% CI=[{ciLow:+.6f}, {ciHigh:+.6f}], {int(comparisonRow['SharedSeeds'])} shared seed(s){' *' if (comparisonRow['Significant']) else ''}")
      # Handle the non-estimable comparison.
      else:
        # Stamp the non-estimable sentinel bounds of the comparison.
        comparisonRow["CiLow"] = float("nan")
        # Stamp the non-estimable sentinel bounds of the comparison.
        comparisonRow["CiHigh"] = float("nan")
        # Stamp the significance flag of the non-estimable comparison.
        comparisonRow["Significant"] = False
        # Count the comparison without an estimable interval.
        numNotEstimable += 1
        # Print the matched comparison summary without a fake interval.
        fprint(
          f"  {comparisonRow['ValueA']} -> {comparisonRow['ValueB']} under [{comparisonRow['Context']}]: mean delta {float(comparisonRow['MeanDelta']):+.6f} (n={int(comparisonRow['SharedSeeds'])}; CI not estimable - fewer than {minSeedsForCI} shared seed runs)")
    # Extend the global comparison rows of the phase.
    allComparisonRows.extend(comparisonRows)
    # Plot the forest of the matched comparisons of the factor.
    PlotEffectForest(comparisonRows, factorKey, metricColumn, outputDirectory, figureDpi)
    # Initialize the pooled value summaries of the factor.
    valueSummaries = []
    # Iterate over every distinct factor value of the records.
    for factorValue in sorted(splitRecords[factorKey].dropna().astype(str).unique().tolist()):
      # Filter the records of the current factor value.
      valueRecords = splitRecords[splitRecords[factorKey].astype(str) == factorValue]
      # Resolve the numeric metric values of the factor value.
      metricValues = pandas.to_numeric(valueRecords[metricColumn], errors="coerce").dropna().to_numpy()
      # Append the pooled summary of the factor value.
      valueSummaries.append({
        "Factor"    : factorKey,
        "Value"     : str(factorValue),
        "NumRecords": int(metricValues.size),
        "MetricMean": float(numpy.mean(metricValues)) if (metricValues.size > 0) else float("nan"),
        "MetricStd" : float(numpy.std(metricValues, ddof=1)) if (metricValues.size > 1) else 0.0,
      })
    # Store the value summaries of the factor.
    factorSummaries[factorKey] = valueSummaries

  # Raise an informative error when no matched comparison was found at all.
  if (not allComparisonRows):
    # Raise the empty-study failure.
    raise RuntimeError(
      "No matched factor pair was found in `RawResults.csv`. The ablation decomposition requires at least two records sharing an identical context that differ in exactly one factor.")
  # Print the number of matched comparisons.
  fprint(f"Collected {len(allComparisonRows)} matched comparison(s) across {len(factorKeys)} factor(s).")
  # Report the non-estimable comparisons explicitly.
  if (numNotEstimable > 0):
    # Print the count of the comparisons without an estimable interval.
    fprint(
      f"{numNotEstimable} comparison(s) carry fewer than {minSeedsForCI} shared seed run(s) and are reported without a confidence interval.")

  # Convert the comparison rows into a DataFrame with the documented column order.
  comparisonFrame = pandas.DataFrame(allComparisonRows, columns=COMPARISON_COLUMNS)
  # Export the matched comparison table.
  comparisonFrame.to_csv(outputDirectory / "AblationComparisons.csv", index=False)
  # Print the export path of the comparison table.
  fprint("Ablation comparison table saved to:", outputDirectory / "AblationComparisons.csv")

  # Plot the pooled means of every factor value.
  PlotPooledFactorMeans(factorSummaries, metricColumn, outputDirectory, figureDpi)

  # Resolve the number of significant comparisons.
  numSignificant = int(comparisonFrame["Significant"].sum())
  # Assemble the machine-readable summary with CamelCase keys.
  summaryDictionary = {
    "TargetSplit"              : splitLabel,
    "StatMetric"               : str(config.get("StatMetric", "Dice")),
    "MetricColumn"             : metricColumn,
    "Factors"                  : factorKeys,
    "MinSeedsForCI"            : minSeedsForCI,
    "BootstrapSamples"         : bootstrapSamples,
    "BootstrapSeed"            : bootstrapSeed,
    "Alpha"                    : alphaLevel,
    "NumComparisons"           : len(allComparisonRows),
    "NumSignificant"           : numSignificant,
    "NumNotEstimable"          : int(numNotEstimable),
    "FactorsWithoutComparisons": factorsWithoutComparisons,
    "Comparisons"              : allComparisonRows,
    "FactorValues"             : [valueRow for valueRows in factorSummaries.values() for valueRow in valueRows],
  }
  # Write the summary dictionary to the summary JSON file.
  with open(outputDirectory / "AblationSummary.json", "w") as jsonFile:
    # Serialize the summary with indentation and the numpy-aware encoder.
    json.dump(summaryDictionary, jsonFile, indent=4, cls=NumpyEncoder)
  # Print the export path of the summary.
  fprint("Ablation summary saved to:", outputDirectory / "AblationSummary.json")

  # Compose the plain-text interpretation lines.
  interpretationLines = ComposeInterpretationLines(splitLabel, metricColumn, alphaLevel, factorKeys, minSeedsForCI,
                                                   bootstrapSamples, bootstrapSeed, allComparisonRows, factorSummaries,
                                                   factorsWithoutComparisons, numNotEstimable)
  # Write the interpretation text file.
  with open(outputDirectory / "Interpretation.txt", "w") as textFile:
    # Write the joined interpretation lines.
    textFile.write("\n".join(interpretationLines) + "\n")
  # Print the export path of the interpretation.
  fprint("Interpretation saved to:", outputDirectory / "Interpretation.txt")
  # Print the completion message.
  fprint(
    f"Ablation effect decomposition complete: {len(allComparisonRows)} comparison(s), {numSignificant} significant at the {confidenceLevel:.1f}% level ({int(numNotEstimable)} without an estimable CI). Results saved to {outputDirectory}")

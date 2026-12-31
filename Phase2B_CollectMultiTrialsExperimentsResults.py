import argparse  # Import the argparse module for command-line interface.
import json  # Import the json module for reading evaluation metrics.
import pandas  # Import the pandas module for data manipulation.
# Import the required HMB utility functions.
from HMB.LoggingHelper import fprint
from HMB.SerializationHelper import ReadProjectConfig
from pathlib import Path  # Import the Path module for filesystem paths.

# Define the segmentation metrics aggregated across the seed runs.
TARGET_METRICS = [
  "MeanDice",
  "MeanIoU",
  "Weighted F1",
  "Macro F1",
  "Micro Accuracy",
  "Macro MCC",
]


# Define the function to aggregate the results of the multiple seed trials.
def AggregateMultiTrialResults(baseDirectory):
  # Initialize a list to store the collected metrics.
  collectedMetrics = []
  # Convert the base directory to a Path object.
  basePath = Path(baseDirectory)
  # Report the base path being searched.
  fprint(f"Searching for experiments in: {basePath}")
  # Check if the base path actually exists.
  if (not basePath.exists()):
    # Report the missing base directory.
    fprint("ERROR: The specified base directory does not exist!")
    # Return None to indicate the failure.
    return None
  # Iterate over all experiment directories in the base path.
  for expDir in sorted(basePath.iterdir()):
    # Check if the current item is a directory.
    if (expDir.is_dir()):
      # Check if the directory name starts with "Seg-" (the pipeline convention).
      if (expDir.name.startswith("Seg-")):
        # Report the found experiment directory.
        fprint(f"  Found Experiment Folder: {expDir.name}")
        # Iterate over all subdirectories of the experiment directory.
        for runDir in sorted(expDir.iterdir()):
          # Check if the current item is a directory.
          if (runDir.is_dir()):
            # Initialize the list of the candidate metrics paths.
            possiblePaths = []
            # Handle a direct split folder (no seed nesting).
            if (runDir.name == "Test"):
              # Append the direct test metrics path.
              possiblePaths.append(runDir / "TestEvaluationMetrics.json")
            # Handle a direct validation split folder.
            elif (runDir.name == "Val"):
              # Append the direct validation metrics path.
              possiblePaths.append(runDir / "ValEvaluationMetrics.json")
            # Handle a direct training split folder.
            elif (runDir.name == "Train"):
              # Append the direct training metrics path.
              possiblePaths.append(runDir / "TrainEvaluationMetrics.json")
            else:
              # Treat the folder as a seed run and probe its split folders.
              possiblePaths.append(runDir / "Test" / "TestEvaluationMetrics.json")
              # Append the validation metrics path of the seed run.
              possiblePaths.append(runDir / "Val" / "ValEvaluationMetrics.json")
              # Append the training metrics path of the seed run.
              possiblePaths.append(runDir / "Train" / "TrainEvaluationMetrics.json")
            # Iterate through the candidate paths and load the first one found.
            for metricsPath in possiblePaths:
              # Check if the metrics file exists.
              if (metricsPath.exists()):
                # Open the metrics file for reading.
                with open(metricsPath, "r") as metricsFile:
                  # Load the JSON data into a dictionary.
                  metricsData = json.load(metricsFile)
                # Record the experiment name in the metrics data.
                metricsData["ExperimentName"] = expDir.name
                # Record the run folder name in the metrics data.
                metricsData["RunName"] = runDir.name
                # Record the split name in the metrics data.
                metricsData["SplitName"] = metricsPath.parent.name
                # Record the model name extracted from the experiment name.
                metricsData["ModelName"] = expDir.name.split("-")[1]
                # Record the optimizer name extracted from the experiment name.
                metricsData["OptimizerName"] = expDir.name.split("-")[2]
                # Record the batch size extracted from the experiment name.
                metricsData["BatchSize"] = expDir.name.split("-")[3]
                # Record the loss function extracted from the experiment name.
                metricsData["LossFunction"] = expDir.name.split("-")[4]
                # Append the metrics data to the collected list.
                collectedMetrics.append(metricsData)
                # Report the successful load.
                fprint(f"      -> Successfully loaded metrics from {runDir.name}/{metricsPath.parent.name}.")
                # Break the loop since the file was found.
                break
              else:
                # Report the missing metrics file.
                fprint(f"      -> WARNING: File not found: {metricsPath}")
      else:
        # Report the ignored non-experiment folder.
        fprint(f"  Ignoring non-Seg folder: {expDir.name}")
  # Convert the collected metrics list to a pandas DataFrame.
  resultsDataFrame = pandas.DataFrame(collectedMetrics)
  # Check if the DataFrame is empty.
  if (resultsDataFrame.empty):
    # Report that no results were found.
    fprint("\nNo results found to aggregate. Please check the paths above.")
    # Return None to indicate the failure.
    return None
  # Initialize the dictionary of the aggregated statistics.
  aggregatedStats = {}
  # Iterate over each unique experiment name in the DataFrame.
  for expName in resultsDataFrame["ExperimentName"].unique():
    # Filter the DataFrame for the current experiment.
    expData = resultsDataFrame[resultsDataFrame["ExperimentName"] == expName]
    # Initialize the statistics dictionary of the current experiment.
    aggregatedStats[expName] = {}
    # Iterate over each target metric.
    for metric in TARGET_METRICS:
      # Check if the metric exists in the experiment data.
      if (metric in expData.columns):
        # Convert the metric column to numeric, coercing errors to NaN.
        numericMetricData = pandas.to_numeric(expData[metric], errors="coerce")
        # Calculate the mean of the metric.
        metricMean = numericMetricData.mean()
        # Calculate the standard deviation of the metric.
        metricStd = numericMetricData.std()
        # Handle the NaN standard deviation of a single-run experiment.
        if (pandas.isna(metricStd)):
          # Set the standard deviation to zero.
          metricStd = 0.0
        # Store the mean and standard deviation in the statistics dictionary.
        aggregatedStats[expName][metric] = f"{metricMean:.4f} ± {metricStd:.4f}"
  # Convert the aggregated statistics dictionary to a DataFrame.
  summaryDataFrame = pandas.DataFrame.from_dict(aggregatedStats, orient="index")
  # Resolve the path of the summary CSV file.
  summaryFilePath = basePath / "AggregatedResultsSummary.csv"
  # Save the summary DataFrame to the CSV file.
  summaryDataFrame.to_csv(summaryFilePath)
  # Report the completed summary export.
  fprint(f"\nAggregation complete. Summary saved to {summaryFilePath}")
  # Define the columns kept in the raw results file.
  rawColumns = [
                 "ExperimentName", "RunName", "SplitName",
                 "ModelName", "OptimizerName", "BatchSize", "LossFunction",
               ] + TARGET_METRICS
  # Keep only the intersecting columns (experiments may miss optional metrics).
  keepColumns = [column for column in rawColumns if (column in resultsDataFrame.columns)]
  # Filter the results DataFrame to keep only the relevant columns.
  rawResultsDataFrame = resultsDataFrame[keepColumns]
  # Resolve the path of the raw results CSV file.
  rawResultsFilePath = basePath / "RawResults.csv"
  # Save the raw per-run results DataFrame without averaging.
  rawResultsDataFrame.to_csv(rawResultsFilePath, index=False)
  # Report the completed raw results export.
  fprint(f"Raw results saved to {rawResultsFilePath}")
  # Return the summary DataFrame.
  return summaryDataFrame


# Define the main execution block.
if (__name__ == "__main__"):
  # Initialize the argument parser for the command-line interface.
  parser = argparse.ArgumentParser(description="U-Net Family Image Segmentation")
  # Add the command-line argument for the configuration file.
  parser.add_argument(
    "--config",
    type=str,
    default="config.pytorch.yaml",
    help="Path to the YAML or JSON configuration file"
  )
  # Parse the command-line arguments into the namespace object.
  args = parser.parse_args()
  # Load the configuration from the file.
  config = ReadProjectConfig(args.config)
  # Resolve the experiments base directory from the configured output directory.
  baseOutputDir = str(Path(config.get("OutputDir", "Results")).parent)
  # Report the directory being aggregated.
  fprint("Getting the results from:", baseOutputDir)
  # Call the aggregation function over the experiments base directory.
  AggregateMultiTrialResults(baseOutputDir)

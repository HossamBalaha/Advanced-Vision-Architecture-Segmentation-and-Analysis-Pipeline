import argparse  # Import the argparse module for command-line interface.
import json  # Import the json module for reading evaluation metrics.
import os  # Import the os module for file removal.
# Import the required HMB utility functions.
from HMB.LoggingHelper import fprint
from HMB.SerializationHelper import AppendOrCreateNewCSV, ReadProjectConfig
from HMB.StringsHelper import ConvertToCamelCase
from pathlib import Path  # Import the Path module for filesystem paths.


# Collects validation and test results from the experiment folders into CSV files.
def CollectResults(baseDir, outputCsvVal, outputCsvTest):
  # Initialize an empty list for the validation results.
  valResults = []
  # Initialize an empty list for the test results.
  testResults = []
  # Collect all experiment directories whose names follow the pipeline convention.
  experimentDirs = [d for d in Path(baseDir).iterdir() if (d.is_dir() and d.name.startswith("Seg-"))]
  # Sort the experiment directories for a deterministic row order.
  experimentDirs = sorted(experimentDirs)
  # Iterate through each experiment directory.
  for expDir in experimentDirs:
    # Parse the grid factors from the experiment folder name.
    config = ParseFolderName(expDir.name)
    # Resolve the path of the validation metrics JSON file.
    valJsonPath = expDir / "Val" / "ValEvaluationMetrics.json"
    # Load the validation metrics from the JSON file.
    valMetrics = LoadMetrics(valJsonPath)
    # Check if the validation metrics were successfully loaded.
    if (valMetrics):
      # Merge the grid factors and the validation metrics into one row.
      valRow = {**config, **valMetrics}
      # Append the merged row to the validation results list.
      valResults.append(valRow)
    # Resolve the path of the test metrics JSON file.
    testJsonPath = expDir / "Test" / "TestEvaluationMetrics.json"
    # Load the test metrics from the JSON file.
    testMetrics = LoadMetrics(testJsonPath)
    # Check if the test metrics were successfully loaded.
    if (testMetrics):
      # Merge the grid factors and the test metrics into one row.
      testRow = {**config, **testMetrics}
      # Append the merged row to the test results list.
      testResults.append(testRow)
    # Iterate over every seed run directory of the experiment.
    for runDir in sorted([d for d in expDir.iterdir() if (d.is_dir() and d.name.startswith("Seed-"))]):
      # Parse the grid factors from the experiment folder name.
      runConfig = dict(config)
      # Record the run (seed) name in the row.
      runConfig["RunName"] = runDir.name
      # Resolve the path of the run validation metrics JSON file.
      runValJsonPath = runDir / "Val" / "ValEvaluationMetrics.json"
      # Load the run validation metrics from the JSON file.
      runValMetrics = LoadMetrics(runValJsonPath)
      # Check if the run validation metrics were successfully loaded.
      if (runValMetrics):
        # Merge the run factors and the run validation metrics into one row.
        runValRow = {**runConfig, **runValMetrics}
        # Append the merged row to the validation results list.
        valResults.append(runValRow)
      # Resolve the path of the run test metrics JSON file.
      runTestJsonPath = runDir / "Test" / "TestEvaluationMetrics.json"
      # Load the run test metrics from the JSON file.
      runTestMetrics = LoadMetrics(runTestJsonPath)
      # Check if the run test metrics were successfully loaded.
      if (runTestMetrics):
        # Merge the run factors and the run test metrics into one row.
        runTestRow = {**runConfig, **runTestMetrics}
        # Append the merged row to the test results list.
        testResults.append(runTestRow)
  # Write the collected validation results to the validation CSV file.
  WriteToCsv(valResults, outputCsvVal)
  # Write the collected test results to the test CSV file.
  WriteToCsv(testResults, outputCsvTest)


# Extracts the model, optimizer, batch size, and loss function from the folder name.
def ParseFolderName(folderName):
  # Split the folder name string by the hyphen separator.
  parts = folderName.split("-")
  # Initialize an empty dictionary for the grid factors.
  config = {}
  # Check if the folder name carries at least the five factor parts.
  if (len(parts) >= 5):
    # Extract the model name from the second part.
    config["ModelName"] = parts[1]
    # Extract the optimizer name from the third part.
    config["OptimizerName"] = parts[2]
    # Extract the batch size from the fourth part.
    config["BatchSize"] = parts[3]
    # Extract the loss function from the fifth part.
    config["LossFunction"] = parts[4]
  else:
    # Store the raw folder name when the format is unexpected.
    config["ExperimentName"] = folderName
  # Return the parsed grid-factor dictionary.
  return config


# Loads and filters the scalar metrics from a JSON evaluation file.
def LoadMetrics(jsonPath):
  # Check if the specified JSON file exists.
  if (not jsonPath.exists()):
    # Return an empty dictionary when the file is missing.
    return {}
  # Open the JSON file in read mode.
  with open(jsonPath, "r") as jsonFile:
    # Parse the JSON content into a Python dictionary.
    data = json.load(jsonFile)
  # Initialize an empty dictionary for the filtered metrics.
  metrics = {}
  # Iterate over all keys in the loaded JSON data.
  for key in data.keys():
    # Check if the value is a scalar type (not a list or dictionary).
    if (not isinstance(data[key], (list, dict))):
      # Convert the original key to the CamelCase convention.
      camelKey = ConvertToCamelCase(key)
      # Store the scalar metric value under the CamelCase key.
      metrics[camelKey] = data[key]
  # Return the dictionary containing only the scalar metrics.
  return metrics


# Writes a list of dictionaries to a CSV file by using the HMB utility.
def WriteToCsv(dataList, csvPath):
  # Check if the provided data list is empty.
  if (not dataList):
    # Print a warning message indicating there is no data to write.
    fprint("No data to write to " + str(csvPath) + ".")
    # Exit the function early since there is no data.
    return
  # Initialize an empty list to store the CSV column headers.
  headers = []
  # Iterate through each row dictionary in the data list.
  for row in dataList:
    # Iterate through each key in the current row dictionary.
    for key in row.keys():
      # Check if the key is not already present in the headers list.
      if (key not in headers):
        # Append the unique key to the headers list.
        headers.append(key)
  # Initialize an empty list to store the row values aligned with the headers.
  rowList = []
  # Iterate through each row dictionary in the data list.
  for row in dataList:
    # Initialize an empty list for the current row values.
    rowValues = []
    # Iterate through each header in the collected header order.
    for header in headers:
      # Get the value for the current header or an empty string when missing.
      value = row.get(header, "")
      # Replace None values with empty strings for CSV compatibility.
      if (value is None):
        # Use an empty string for None values.
        value = ""
      # Append the prepared value to the current row values.
      rowValues.append(value)
    # Append the aligned row values to the row list.
    rowList.append(rowValues)
  # Remove an existing CSV file so the new results replace the old results.
  if (os.path.exists(csvPath)):
    # Delete the existing CSV file.
    os.remove(csvPath)
  # Write the aligned rows through the HMB utility function.
  AppendOrCreateNewCSV(csvPath, rowList, header=headers)
  # Print a confirmation message indicating the successful file creation.
  fprint("Results saved to " + str(csvPath) + ".")


# Execute the script when run directly.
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
  # Report the directory being scanned.
  fprint("Getting the results from:", baseOutputDir)
  # Define the output file name of the validation results.
  valOutputFile = rf"{baseOutputDir}/ValResults.csv"
  # Define the output file name of the test results.
  testOutputFile = rf"{baseOutputDir}/TestResults.csv"
  # Execute the collection function over the experiments base directory.
  CollectResults(baseOutputDir, valOutputFile, testOutputFile)

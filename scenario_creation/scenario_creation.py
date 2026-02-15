import pandas as pd
import numpy as np
import os
import re
import itertools

# load files
dataset_name = "MSL"
files = os.listdir(f"./scenario_creation_{dataset_name}/")
filenames = [f for f in files if re.match(r"LSTM_trained_on_.*\.json", f)]
filenames.sort()
print(f"Found files: {filenames}")

dataframes = {
    f: pd.read_json(f"./dataset_similarity_{dataset_name}/{f}") for f in filenames
}

results_df = pd.DataFrame()
for fname, df in dataframes.items():
    metric_dict = df.loc["metric_matrix"]["concept_metric_callback_ROC-AUC"]
    for train, results in metric_dict.items():
        row_name = str.join("_", train.split("_")[0:3])
        for test, value in results.items():
            column_name = str.join("_", test.split("_")[0:3])
            results_df.loc[row_name, column_name] = value

    # print(f"File: {metric_dict}")

    # break
# sort rows and columns
results_df = results_df.reindex(sorted(results_df.index), axis=0)
results_df = results_df.reindex(sorted(results_df.columns), axis=1)

min_roc = float("inf")
nums = range(0, len(results_df))
combos = list(itertools.permutations(nums, 5))
for i, combo in enumerate(combos):
    # progess print
    if i % (len(combos) // 100) == 0:
        print(f"\rProgress: {i/len(combos)}", end="")
    sub_df = results_df.iloc[list(combo), list(combo)]
    diff_matrix = np.diff(sub_df.values, axis=0)

    diff_matrix = np.clip(diff_matrix, a_min=None, a_max=0)
    # triangle mask
    mask = ~np.triu(np.ones(diff_matrix.shape), k=1).astype(bool)
    roc = np.sum(diff_matrix)
    if roc < min_roc:
        min_roc = roc
        best_combo = combo
print(f"\nMin roc: {min_roc/5}")
print(results_df.iloc[list(best_combo), list(best_combo)].index)
print(results_df.iloc[list(best_combo), list(best_combo)])

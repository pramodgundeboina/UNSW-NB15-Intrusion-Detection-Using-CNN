
"""
MSc Dissertation
Network Intrusion Detection Using Deep Learning

Dataset: UNSW-NB15
Stage 1: Dataset Loading, Investigation and Visualisation

This program:
1. Finds the training and testing CSV files.
2. Loads and validates the datasets.
3. Displays basic dataset information.
4. Checks missing values and duplicate records.
5. Analyses normal and malicious network traffic.
6. Generates four graphs.
7. Saves a summary report.
"""

from pathlib import Path
import time
import sys

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT SETTINGS
# ============================================================

PROJECT_FOLDER = Path(__file__).resolve().parent
DOWNLOADS_FOLDER = Path.home() / "Downloads"
RESULTS_FOLDER = PROJECT_FOLDER / "results"


# Standard 45 columns of the UNSW-NB15 dataset

COLUMN_NAMES = [
    "id", "dur", "proto", "service", "state",
    "spkts", "dpkts", "sbytes", "dbytes", "rate",
    "sttl", "dttl", "sload", "dload", "sloss",
    "dloss", "sinpkt", "dinpkt", "sjit", "djit",
    "swin", "stcpb", "dtcpb", "dwin", "tcprtt",
    "synack", "ackdat", "smean", "dmean",
    "trans_depth", "response_body_len",
    "ct_srv_src", "ct_state_ttl", "ct_dst_ltm",
    "ct_src_dport_ltm", "ct_dst_sport_ltm",
    "ct_dst_src_ltm", "is_ftp_login",
    "ct_ftp_cmd", "ct_flw_http_mthd",
    "ct_src_ltm", "ct_srv_dst",
    "is_sm_ips_ports", "attack_cat", "label"
]


# ============================================================
# 2. FIND THE DATASET FILES
# ============================================================

def find_dataset_file(dataset_type):
    """
    Search Downloads and project folders for the CSV file.
    """

    search_folders = [
        DOWNLOADS_FOLDER,
        PROJECT_FOLDER / "dataset",
        PROJECT_FOLDER
    ]

    if dataset_type == "training":
        search_words = ["training", "train"]
    else:
        search_words = ["testing", "test"]

    for folder in search_folders:

        if not folder.exists():
            continue

        try:
            for file_path in folder.rglob("*.csv"):

                file_name = file_path.name.lower()

                if (
                    "unsw" in file_name
                    and "nb15" in file_name
                    and any(word in file_name for word in search_words)
                ):
                    return file_path

        except (PermissionError, OSError):
            continue

    return None


def select_dataset_file(title):
    """
    Open a window so the user can manually select a CSV file.
    """

    try:
        import tkinter as tk
        from tkinter import filedialog

        window = tk.Tk()
        window.withdraw()
        window.attributes("-topmost", True)

        selected_file = filedialog.askopenfilename(
            title=title,
            initialdir=str(DOWNLOADS_FOLDER),
            filetypes=[
                ("CSV Files", "*.csv"),
                ("All Files", "*.*")
            ]
        )

        window.destroy()

        if not selected_file:
            raise FileNotFoundError(
                "No dataset file was selected."
            )

        return Path(selected_file)

    except ImportError as error:

        raise RuntimeError(
            "Could not open the file selection window. "
            "Please check your Python tkinter installation."
        ) from error


def get_dataset_paths():
    """
    Find both CSV files automatically or ask the user to select them.
    """

    print("\nSearching for UNSW-NB15 dataset files...")

    training_file = find_dataset_file("training")
    testing_file = find_dataset_file("testing")

    if training_file is None:

        print("\nTraining file was not found automatically.")

        training_file = select_dataset_file(
            "Select UNSW-NB15 Training CSV"
        )

    else:

        print("Training file found:", training_file)

    if testing_file is None:

        print("\nTesting file was not found automatically.")

        testing_file = select_dataset_file(
            "Select UNSW-NB15 Testing CSV"
        )

    else:

        print("Testing file found:", testing_file)

    if training_file.resolve() == testing_file.resolve():

        raise ValueError(
            "Training and testing files must be different."
        )

    return training_file, testing_file


# ============================================================
# 3. LOAD AND VALIDATE THE DATASET
# ============================================================

def load_dataset(file_path):
    """
    Load a CSV file and check its structure.
    """

    file_path = Path(file_path)

    if not file_path.is_file():

        raise FileNotFoundError(
            f"Dataset file does not exist: {file_path}"
        )

    print("\nLoading:", file_path.name)

    # Identify the CSV separator and check for column headings.

    with file_path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as csv_file:

        first_line = csv_file.readline()

    if not first_line.strip():

        raise ValueError(
            f"The selected file is empty: {file_path.name}"
        )

    separator = "\t" if "\t" in first_line else ","

    first_value = first_line.split(separator, maxsplit=1)[0]

    first_value = first_value.strip().strip('"').lower()

    has_header = first_value == "id"

    # Read the dataset.

    data = pd.read_csv(
        file_path,
        sep=separator,
        header=0 if has_header else None,
        encoding="utf-8-sig",
        low_memory=False
    )

    # Check the number of columns.

    if data.shape[1] != len(COLUMN_NAMES):

        raise ValueError(
            f"\nExpected {len(COLUMN_NAMES)} columns, "
            f"but found {data.shape[1]} columns."
        )

    # Assign or validate column names.

    if has_header:

        data.columns = [
            str(column).strip().lower()
            for column in data.columns
        ]

        if list(data.columns) != COLUMN_NAMES:

            raise ValueError(
                "The column names or their order do not match "
                "the expected UNSW-NB15 format."
            )

    else:

        data.columns = COLUMN_NAMES

    # Check the target label column.

    data["label"] = pd.to_numeric(
        data["label"],
        errors="coerce"
    )

    if data["label"].isna().any():

        raise ValueError(
            "The label column contains missing or invalid values."
        )

    labels_found = set(data["label"].unique())

    if not labels_found.issubset({0, 1}):

        raise ValueError(
            f"Unexpected label values: {labels_found}. "
            "Expected 0 for normal and 1 for malicious traffic."
        )

    if data.empty:

        raise ValueError(
            "The dataset does not contain any records."
        )

    data["label"] = data["label"].astype(int)

    print(
        f"Successfully loaded {len(data):,} records "
        f"and {data.shape[1]} columns."
    )

    return data


# ============================================================
# 4. ANALYSE NORMAL AND MALICIOUS TRAFFIC
# ============================================================

def get_class_counts(data):
    """
    Count normal and malicious network traffic.

    Label 0 = Normal traffic
    Label 1 = Malicious traffic
    """

    return (
        data["label"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
        .sort_index()
    )


# ============================================================
# 5. INVESTIGATE DATASET QUALITY
# ============================================================

def investigate_dataset(data, dataset_name):
    """
    Display dataset information and check data quality.
    """

    print("\n" + "=" * 65)

    print(dataset_name.upper(), "DATASET INVESTIGATION")

    print("=" * 65)

    print("\nDataset shape:", data.shape)

    print("\nFirst five records:")

    print(data.head().to_string(index=False))

    print("\nColumn information:")

    data.info()

    # Check missing values.

    missing_values = int(
        data.isnull().sum().sum()
    )

    # Check duplicate records.

    duplicate_records = int(
        data.duplicated().sum()
    )

    # Check duplicate records without the ID column.

    if "id" in data.columns:

        duplicates_without_id = int(
            data.drop(columns=["id"]).duplicated().sum()
        )

    else:

        duplicates_without_id = duplicate_records

    print("\nMissing values:", missing_values)

    print("Duplicate records:", duplicate_records)

    print(
        "Duplicate records excluding ID:",
        duplicates_without_id
    )

    # Display traffic distribution.

    counts = get_class_counts(data)

    print("\nTraffic class distribution:")

    print("Normal traffic:", int(counts[0]))

    print("Malicious traffic:", int(counts[1]))

    return {
        "missing_values": missing_values,
        "duplicate_records": duplicate_records,
        "duplicates_without_id": duplicates_without_id
    }


# ============================================================
# 6. GRAPH 1 AND GRAPH 2
# TRAINING AND TESTING CLASS DISTRIBUTION
# ============================================================

def save_class_distribution(counts, title, file_name):
    """
    Create a graph showing normal and malicious traffic.
    """

    counts = counts.reindex([0, 1], fill_value=0)

    figure, axis = plt.subplots(figsize=(8, 6))

    bars = axis.bar(
        ["Normal Traffic", "Malicious Traffic"],
        counts.values,
        color=["seagreen", "firebrick"],
        width=0.5
    )

    axis.bar_label(
        bars,
        fmt="%d",
        padding=5
    )

    axis.set_title(title)

    axis.set_xlabel("Traffic Class")

    axis.set_ylabel("Number of Records")

    axis.set_ylim(
        0,
        max(float(counts.max()), 1) * 1.15
    )

    axis.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    figure.tight_layout()

    figure.savefig(
        RESULTS_FOLDER / file_name,
        dpi=300
    )

    return figure


# ============================================================
# 7. GRAPH 3
# TRAINING AND TESTING DATASET COMPARISON
# ============================================================

def save_partition_comparison(training_data, testing_data):
    """
    Compare the total number of training and testing records.
    """

    sizes = [
        len(training_data),
        len(testing_data)
    ]

    figure, axis = plt.subplots(figsize=(8, 6))

    bars = axis.bar(
        ["Training Dataset", "Testing Dataset"],
        sizes,
        color=["steelblue", "darkorange"],
        width=0.5
    )

    axis.bar_label(
        bars,
        fmt="%d",
        padding=5
    )

    axis.set_title(
        "UNSW-NB15 Dataset Partition Comparison"
    )

    axis.set_xlabel("Dataset Partition")

    axis.set_ylabel("Number of Records")

    axis.set_ylim(
        0,
        max(sizes) * 1.15
    )

    axis.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    figure.tight_layout()

    figure.savefig(
        RESULTS_FOLDER / "dataset_partition_comparison.png",
        dpi=300
    )

    return figure


# ============================================================
# 8. GRAPH 4
# CLASS PERCENTAGE COMPARISON
# ============================================================

def save_percentage_comparison(
    training_counts,
    testing_counts
):
    """
    Compare normal and malicious traffic percentages.
    """

    training_percentages = (
        training_counts / training_counts.sum() * 100
    )

    testing_percentages = (
        testing_counts / testing_counts.sum() * 100
    )

    figure, axis = plt.subplots(figsize=(8, 6))

    positions = [0, 1]

    width = 0.35

    normal_bars = axis.bar(
        [position - width / 2 for position in positions],
        [
            training_percentages[0],
            testing_percentages[0]
        ],
        width,
        label="Normal Traffic",
        color="seagreen"
    )

    attack_bars = axis.bar(
        [position + width / 2 for position in positions],
        [
            training_percentages[1],
            testing_percentages[1]
        ],
        width,
        label="Malicious Traffic",
        color="firebrick"
    )

    axis.bar_label(
        normal_bars,
        fmt="%.2f%%",
        padding=4
    )

    axis.bar_label(
        attack_bars,
        fmt="%.2f%%",
        padding=4
    )

    axis.set_xticks(positions)

    axis.set_xticklabels([
        "Training",
        "Testing"
    ])

    axis.set_title(
        "Percentage Distribution of Traffic Classes"
    )

    axis.set_ylabel("Percentage (%)")

    axis.set_ylim(0, 100)

    axis.legend()

    axis.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    figure.tight_layout()

    figure.savefig(
        RESULTS_FOLDER / "class_percentage_comparison.png",
        dpi=300
    )

    return figure


# ============================================================
# 9. MAIN PROGRAM
# ============================================================

def main():
    """
    Run the complete UNSW-NB15 Stage 1 investigation.
    """

    start_time = time.perf_counter()

    # Create the results folder automatically.

    RESULTS_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 65)

    print("UNSW-NB15 DATASET INVESTIGATION")

    print("Network Intrusion Detection Using Deep Learning")

    print("=" * 65)

    # Find and load both dataset files.

    training_file, testing_file = get_dataset_paths()

    training_data = load_dataset(training_file)

    testing_data = load_dataset(testing_file)

    # Investigate training and testing datasets.

    training_quality = investigate_dataset(
        training_data,
        "Training"
    )

    testing_quality = investigate_dataset(
        testing_data,
        "Testing"
    )

    # Calculate class distributions.

    training_counts = get_class_counts(training_data)

    testing_counts = get_class_counts(testing_data)

    training_percentages = (
        training_counts / len(training_data) * 100
    )

    testing_percentages = (
        testing_counts / len(testing_data) * 100
    )

    # Generate all four graphs.

    figures = []

    figures.append(
        save_class_distribution(
            training_counts,
            "UNSW-NB15 Training Class Distribution",
            "training_class_distribution.png"
        )
    )

    figures.append(
        save_class_distribution(
            testing_counts,
            "UNSW-NB15 Testing Class Distribution",
            "testing_class_distribution.png"
        )
    )

    figures.append(
        save_partition_comparison(
            training_data,
            testing_data
        )
    )

    figures.append(
        save_percentage_comparison(
            training_counts,
            testing_counts
        )
    )

    # Create the final investigation report.

    summary = pd.DataFrame({

        "Dataset": [
            "Training",
            "Testing"
        ],

        "Total Records": [
            len(training_data),
            len(testing_data)
        ],

        "Total Columns": [
            training_data.shape[1],
            testing_data.shape[1]
        ],

        "Normal Traffic": [
            int(training_counts[0]),
            int(testing_counts[0])
        ],

        "Malicious Traffic": [
            int(training_counts[1]),
            int(testing_counts[1])
        ],

        "Normal Percentage": [
            round(float(training_percentages[0]), 2),
            round(float(testing_percentages[0]), 2)
        ],

        "Malicious Percentage": [
            round(float(training_percentages[1]), 2),
            round(float(testing_percentages[1]), 2)
        ],

        "Missing Values": [
            training_quality["missing_values"],
            testing_quality["missing_values"]
        ],

        "Duplicate Records": [
            training_quality["duplicate_records"],
            testing_quality["duplicate_records"]
        ],

        "Duplicates Excluding ID": [
            training_quality["duplicates_without_id"],
            testing_quality["duplicates_without_id"]
        ]

    })

    # Save the report as a CSV file.

    summary_file = (
        RESULTS_FOLDER / "dataset_investigation.csv"
    )

    summary.to_csv(
        summary_file,
        index=False
    )

    # Display final results.

    print("\n" + "=" * 65)

    print("FINAL DATASET INVESTIGATION RESULTS")

    print("=" * 65)

    print(summary.to_string(index=False))

    elapsed_time = (
        time.perf_counter() - start_time
    )

    print("\nAll four graphs have been saved.")

    print("\nResults folder:")

    print(RESULTS_FOLDER)

    print("\nSummary report:")

    print(summary_file)

    print(
        f"\nProcessing time: {elapsed_time:.2f} seconds"
    )

    print("\nSTAGE 1 COMPLETED SUCCESSFULLY")

    print("=" * 65)

    # Display the generated graphs.

    plt.show()

    for figure in figures:

        plt.close(figure)


# ============================================================
# 10. RUN THE PROGRAM
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print("\n" + "=" * 65)

        print("PROGRAM COULD NOT COMPLETE")

        print("Reason:", error)

        print("=" * 65)

        sys.exit(1)

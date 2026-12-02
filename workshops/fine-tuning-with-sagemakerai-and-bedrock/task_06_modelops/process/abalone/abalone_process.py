#!/usr/bin/env python

import argparse
import logging
import os
import sys
from glob import glob

import pandas as pd
from sklearn.model_selection import train_test_split
import mlflow
import sagemaker_mlflow  # noqa: F401

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
logger.addHandler(logging.StreamHandler(sys.stdout))

# Column holding the number of rings, which is the age proxy we regress on
TARGET = "Rings"

# Raw physical measurements as they appear in abalone.csv
CATEGORICAL_FEATURES = ["Sex"]
NUMERIC_FEATURES = [
    "Length",
    "Diameter",
    "Height",
    "Whole weight",
    "Shucked weight",
    "Viscera weight",
    "Shell weight",
]

# CSV column map to Glue table in case Athena query is being used as input
ATHENA_COLUMN_NAMES = {
    "sex": "Sex",
    "length": "Length",
    "diameter": "Diameter",
    "height": "Height",
    "whole_weight": "Whole weight",
    "shucked_weight": "Shucked weight",
    "viscera_weight": "Viscera weight",
    "shell_weight": "Shell weight",
    "rings": "Rings",
}


def parse_args():
    """
    Parse arguments
    """
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_dir", type=str, default="/opt/ml/processing/raw")
    parser.add_argument("--output_dir", type=str, default="/opt/ml/processing")
    parser.add_argument("--validation_size", type=float, default=0.15)
    parser.add_argument("--test_size", type=float, default=0.15)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--mlflow_arn", type=str, default=None)
    parser.add_argument("--mlflow_experiment_name", type=str, default="Default")

    return parser.parse_known_args()


def read_shard(path):
    """
    Read one raw shard, picking the reader from the extension
    """
    if path.endswith(".csv"):
        return pd.read_csv(path)

    return pd.read_parquet(path)


def read_raw_data(input_dir):
    """
    Read every shard mounted under the raw input channel
    """
    paths = sorted(
        path
        for path in glob(os.path.join(input_dir, "**"), recursive=True)
        if os.path.isfile(path)
    )
    if not paths:
        raise FileNotFoundError(f"No raw data files found under {input_dir}")

    logger.info(f"Reading raw data from: {paths}")
    df = pd.concat([read_shard(path) for path in paths], ignore_index=True)
    df = df.rename(columns=ATHENA_COLUMN_NAMES)
    logger.info(f"Raw shape: {df.shape}, columns: {list(df.columns)}")

    return df[CATEGORICAL_FEATURES + NUMERIC_FEATURES + [TARGET]]


def clean(df):
    """
    Drop duplicates and physically impossible measurements
    """
    rows_in = len(df)

    df = df.dropna().drop_duplicates()
    # A shell with zero length, height or mass is a recording error
    df = df[(df[NUMERIC_FEATURES] > 0).all(axis=1)]
    # Shucked meat cannot outweigh the whole animal
    df = df[df["Shucked weight"] <= df["Whole weight"]]

    logger.info(f"Cleaning dropped {rows_in - len(df)} of {rows_in} rows")
    return df.reset_index(drop=True)


def engineer_features(df):
    """
    One-hot encode Sex and add shape/composition ratios

    The raw measurements are nearly collinear (Length and Diameter correlate at
    0.99, the weights at ~0.97), so the ratios give the trees a signal that the
    individual columns cannot express: how much of an abalone's mass is meat
    versus shell, and how dense it is for its size.
    """
    X = pd.get_dummies(
        df[CATEGORICAL_FEATURES + NUMERIC_FEATURES], columns=CATEGORICAL_FEATURES
    )

    X["Meat ratio"] = df["Shucked weight"] / df["Whole weight"]
    X["Viscera ratio"] = df["Viscera weight"] / df["Whole weight"]
    X["Shell ratio"] = df["Shell weight"] / df["Whole weight"]
    X["Volume"] = df["Length"] * df["Diameter"] * df["Height"]
    X["Density"] = df["Whole weight"] / X["Volume"]

    X = X.astype(float)
    logger.info(f"Features: {list(X.columns)}")

    # Target first so the training script can slice it off positionally
    return pd.concat([df[TARGET].astype(float), X], axis=1)


def split(df, args):
    """
    Split into train, validation and test sets
    """
    train, holdout = train_test_split(
        df,
        test_size=args.validation_size + args.test_size,
        random_state=args.random_state,
    )
    validation, test = train_test_split(
        holdout,
        test_size=args.test_size / (args.validation_size + args.test_size),
        random_state=args.random_state,
    )

    return {"train": train, "validation": validation, "test": test}


def write_splits(splits, output_dir):
    """
    Write each split as a headed CSV
    """
    for name, split_df in splits.items():
        split_dir = os.path.join(output_dir, name)
        os.makedirs(split_dir, exist_ok=True)

        path = os.path.join(split_dir, f"{name}.csv")
        split_df.to_csv(path, index=False)

        logger.info(
            f"Wrote {split_df.shape[0]} rows x {split_df.shape[1]} cols to {path}"
        )
        mlflow.log_param(f"{name}_rows", split_df.shape[0])


def start(args):
    """
    Turn raw abalone measurements into train/validation/test sets
    """
    df = engineer_features(clean(read_raw_data(args.input_dir)))
    write_splits(split(df, args), args.output_dir)

    mlflow.log_params(
        {
            "n_features": df.shape[1] - 1,
            "validation_size": args.validation_size,
            "test_size": args.test_size,
            "random_state": args.random_state,
        }
    )


if __name__ == "__main__":
    args, _ = parse_args()
    mlflow.set_tracking_uri(args.mlflow_arn)
    mlflow.set_experiment(args.mlflow_experiment_name)

    with mlflow.start_run(
        run_name="abalone-processing",
        parent_run_id=os.environ.get("MLFLOW_PARENT_RUN_ID") or None,
    ):
        start(args)

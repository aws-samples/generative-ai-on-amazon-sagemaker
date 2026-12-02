#!/usr/bin/env python

import argparse
import joblib
import os
import shutil
import sys
from glob import glob
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import mlflow
import sagemaker_mlflow  # noqa: F401
import logging

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
logger.addHandler(logging.StreamHandler(sys.stdout))


def parse_args():
    """
    Parse arguments
    """
    parser = argparse.ArgumentParser()

    num_cpus = os.environ.get("SM_NUM_CPUS", 4)
    parser.add_argument("--n_jobs", type=int, default=num_cpus)
    parser.add_argument("--max_depth", type=int, default=6)
    parser.add_argument("--n_estimators", type=int, default=120)
    parser.add_argument("--min_samples_leaf", type=int, default=20)
    parser.add_argument("--max_features", type=float, default=0.5)
    parser.add_argument("--mlflow_arn", type=str, default=None)
    parser.add_argument("--mlflow_experiment_name", type=str, default="Default")

    return parser.parse_known_args()


def read_channel(channel):
    """
    Read the CSVs the processing job wrote to one input channel

    SageMaker mounts each channel at /opt/ml/input/data/<channel> and points
    SM_CHANNEL_<CHANNEL> at it. The processing job puts the target in the first
    column, so everything after it is a feature.
    """
    channel_dir = os.environ.get(
        f"SM_CHANNEL_{channel.upper()}", f"/opt/ml/input/data/{channel}"
    )
    paths = sorted(glob(os.path.join(channel_dir, "**", "*.csv"), recursive=True))
    if not paths:
        raise FileNotFoundError(f"No CSV files found under {channel_dir}")

    logger.info(f"Reading {channel} data from: {paths}")
    df = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    logger.info(f"{channel} shape: {df.shape}")

    return df.iloc[:, 1:], df.iloc[:, 0]


def start(args):
    """
    Train a Random Forest Regressor
    """

    X_train, y_train = read_channel("train")
    X_validation, y_validation = read_channel("validation")

    hyperparameters = {
        "max_depth": args.max_depth,
        "verbose": 1,
        "n_jobs": args.n_jobs,
        "n_estimators": args.n_estimators,
        "min_samples_leaf": args.min_samples_leaf,
        "max_features": args.max_features,
    }

    model = RandomForestRegressor()
    model.set_params(**hyperparameters)
    model.fit(X_train, y_train)

    # Metrics we care about
    r_squared = model.score(X_validation, y_validation)
    print("r-squared: {}".format(r_squared))
    y_pred = model.predict(X_validation)
    mse = mean_squared_error(y_validation, y_pred)
    print("MSE: {}".format(mse))

    # Save the model
    model_dir = os.environ["SM_MODEL_DIR"]
    joblib.dump(model, os.path.join(model_dir, "model.joblib"))

    # Bundle the inference handler into model.tar.gz
    code_dir = os.path.join(model_dir, "code")
    os.makedirs(code_dir, exist_ok=True)
    shutil.copy(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "inference.py"),
        code_dir,
    )


if __name__ == "__main__":
    args, _ = parse_args()
    mlflow.set_tracking_uri(args.mlflow_arn)
    mlflow.set_experiment(args.mlflow_experiment_name)
    mlflow.autolog()

    with mlflow.start_run(
        run_name="random-forest-training",
        parent_run_id=os.environ.get("MLFLOW_PARENT_RUN_ID") or None,
    ):
        # Tag SageMaker AI Training job name so we can use it to pull
        # experiment data later if we register the model
        mlflow.set_tag("sm_training_job_name", os.environ.get("TRAINING_JOB_NAME"))
        start(args)

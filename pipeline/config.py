"""Shared settings. Names include the AWS account ID so S3 bucket names are globally unique."""
import os

REGION = os.environ.get("AWS_REGION", "us-west-2")
PROJECT = "ely-ml"
DATASET_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv"
RAW_KEY = "raw/penguins.csv"
CLEAN_KEY = "clean/penguins_clean.csv"
FEATURES_KEY = "features/penguins_features.csv"
MODEL_KEY = "models/penguin_classifier.pkl"
METRICS_KEY = "models/metrics.json"
NUMERIC = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
ISLANDS = ["Biscoe", "Dream", "Torgersen"]
SEXES = ["FEMALE", "MALE", "UNKNOWN"]
TARGET = "species"


def names(account_id: str) -> dict:
    return {
        "raw_bucket": f"{PROJECT}-raw-{account_id}",
        "processed_bucket": f"{PROJECT}-processed-{account_id}",
        "clean_function": f"{PROJECT}-clean",
        "predict_function": f"{PROJECT}-predict",
        "glue_job": f"{PROJECT}-features",
        "api": f"{PROJECT}-api",
        "lambda_role": f"{PROJECT}-lambda-role",
        "glue_role": f"{PROJECT}-glue-role",
        "layer": f"{PROJECT}-sklearn",
    }

import datetime as dt
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path

LOCAL_DATA_ROOT = Path(__file__).resolve().parent.parent / "data"

LOCATIONS = {"SKOPJE": {"LAT": "42.00", "LONG": "21.43"}}

MONTHS = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]
DATETIME_FORMAT = "%Y-%m-%d %H:%M"

SEASONS = {
    1: "Winter",
    2: "Winter",
    3: "Spring",
    4: "Spring",
    5: "Spring",
    6: "Summer",
    7: "Summer",
    8: "Summer",
    9: "Autumn",
    10: "Autumn",
    11: "Autumn",
    12: "Winter",
}


class _Config:
    @property
    def CODE_BUCKET(self) -> str:
        return os.environ["CODE_BUCKET"]

    @property
    def DATA_BUCKET(self) -> str:
        return os.environ["DATA_BUCKET"]

    @property
    def MLFLOW_TRACKING_URI(self) -> str:
        return os.environ["MLFLOW_TRACKING_URI"]

    @property
    def IMAGE_REPO_URI(self) -> str:
        return os.environ["IMAGE_REPO_URI"]

    @property
    def SAGEMAKER_ROLE_ARN(self) -> str:
        return os.environ["SAGEMAKER_ROLE_ARN"]

    @property
    def TRAIN_PIPELINE_NAME(self) -> str:
        return os.environ["TRAIN_PIPELINE_NAME"]

    @property
    def LAMBDA_ENDPOINT_PROXY_ROLE_ARN(self) -> str:
        return os.environ["LAMBDA_ENDPOINT_PROXY_ROLE_ARN"]

    @property
    def ENDPOINT_STACK_NAME(self) -> str:
        return os.environ["ENDPOINT_STACK_NAME"]

    @property
    def SARAH3_PREDICTOR_ENDPOINT_NAME(self) -> str:
        return os.environ["SARAH3_PREDICTOR_ENDPOINT_NAME"]

    @property
    def LAMBDA_ENDPOINT_PROXY_FUNCTION_NAME(self) -> str:
        return os.environ["LAMBDA_ENDPOINT_PROXY_FUNCTION_NAME"]


# Singleton config object
config = _Config()


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO)


def timestamp_to_str(ts: int) -> str:
    return dt.datetime.fromtimestamp(ts, tz=dt.UTC).strftime("%Y-%m-%d %H:%M:%S")


def get_current_utc_date() -> dt.date:
    return dt.datetime.now(dt.UTC).date()


def get_current_utc_dt() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def timeit(func: Callable) -> Callable:
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        elapsed_time = end_time - start_time
        print(f"Function '{func.__name__}' executed in {elapsed_time:.4f} seconds.")
        return result

    return wrapper

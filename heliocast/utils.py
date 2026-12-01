import logging
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime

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
    def LAMBDA_ENDPOINT_PROXY_ROLE_ARN(self) -> str:
        return os.environ["LAMBDA_ENDPOINT_PROXY_ROLE_ARN"]

    @property
    def ENDPOINT_STACK_NAME(self) -> str:
        return os.environ["ENDPOINT_STACK_NAME"]

    @property
    def SARAH3_PREDICTOR_ENDPOINT_NAME(self) -> str:
        return os.environ["SARAH3_PREDICTOR_ENDPOINT_NAME"]


# Singleton config object
config = _Config()


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO)


def timestamp_to_str(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%d %H:%M:%S")


def get_current_utc_date() -> datetime:
    return datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)


def get_current_utc_dt() -> datetime:
    return datetime.now(UTC)


def timeit(func: Callable) -> Callable:
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        elapsed_time = end_time - start_time
        print(f"Function '{func.__name__}' executed in {elapsed_time:.4f} seconds.")
        return result

    return wrapper

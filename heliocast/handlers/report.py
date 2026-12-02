import datetime as dt
import json
import logging
from collections import defaultdict
from typing import Any

import boto3

from heliocast import openmeteo
from heliocast.features import build_tree_features
from heliocast.storage import append_jsonl, get_predictions_file_key
from heliocast.utils import (
    LOCATIONS,
    config,
    get_current_utc_date,
    get_current_utc_dt,
    setup_logging,
)

logger = logging.getLogger(__name__)
setup_logging()


def lambda_handler(event: dict, context: Any):
    pass

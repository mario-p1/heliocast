import logging
from typing import Any

import pandas as pd

from heliocast.metrics import calculate_metrics
from heliocast.models.baseline import ColumnBaseline

logger = logging.getLogger(__name__)


def beats_baseline(
    challenger_model: Any, test_df: pd.DataFrame, metric: str = "rmse_daylight"
) -> bool:
    baseline_model = ColumnBaseline("lag_49")

    X, y = test_df.drop(columns="target"), test_df["target"]

    baseline_metrics = calculate_metrics(y, baseline_model.predict(X))
    logger.debug(f"Baseline metrics: {baseline_metrics}")

    challenger_metrics = calculate_metrics(y, challenger_model.predict(X))
    logger.debug(f"Challenger metrics: {challenger_metrics}")

    if challenger_metrics[metric] < baseline_metrics[metric]:
        logger.info(
            f"Challenger model beats baseline on {metric}: "
            f"{challenger_metrics[metric]} < {baseline_metrics[metric]}"
        )
        return True
    else:
        logger.info(
            f"Challenger model does not beat baseline on {metric}: "
            f"{challenger_metrics[metric]} >= {baseline_metrics[metric]}"
        )
        return False

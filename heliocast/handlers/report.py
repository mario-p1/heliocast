import logging
from typing import Any

from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset, DataSummaryPreset

from heliocast.data import read_features, read_predictions
from heliocast.storage import (
    get_features_prefix,
    get_predictions_file_key,
    get_tree_features_file_key,
)
from heliocast.utils import (
    LOCAL_DATA_ROOT,
    get_current_utc_date,
    setup_logging,
)

logger = logging.getLogger(__name__)
setup_logging()


def lambda_handler(event: dict, context: Any):
    # Config
    columns_to_watch = ["lag_49", "lag_72", "lag_168", "hour_mean_7d"]

    data_defition = DataDefinition(numerical_columns=columns_to_watch)

    # Event data
    year = int(event.get("year", get_current_utc_date().year))
    locally = event.get("locally", False)
    root = f"{LOCAL_DATA_ROOT}/" if locally else ""

    lat = "42.00"
    long = "21.43"

    tree_features_key = get_tree_features_file_key(get_features_prefix(lat, long))
    features_df = read_features(f"{root}{tree_features_key}", locally=locally)

    predictions_key = get_predictions_file_key(lat, long, year)
    preds_df = read_predictions(f"{root}{predictions_key}", locally=locally)

    old_data = Dataset.from_pandas(
        features_df[columns_to_watch].tail(1440), data_definition=data_defition
    )
    new_data = Dataset.from_pandas(
        preds_df[columns_to_watch], data_definition=data_defition
    )

    report = Report([DataSummaryPreset(), DataDriftPreset()])

    my_eval = report.run(old_data, new_data)

    my_eval.save_html("report.html")

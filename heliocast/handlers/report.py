import datetime as dt
import logging
from typing import Any

from evidently import DataDefinition, Dataset, Regression, Report
from evidently.presets import DataDriftPreset, DataSummaryPreset, RegressionPreset

from heliocast.data import read_features, read_predictions, read_sarah3
from heliocast.features import build_tree_features
from heliocast.storage import (
    get_features_prefix,
    get_predictions_file_key,
    get_raw_data_prefix,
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

    # TODO: Extract from mlflow
    train_data_cutoff = dt.date.fromisoformat("2026-11-30")

    tree_features_key = get_tree_features_file_key(get_features_prefix(lat, long))
    all_features_df = read_features(f"{root}{tree_features_key}", locally=locally)

    predictions_key = get_predictions_file_key(lat, long, year)
    preds_df = read_predictions(f"{root}{predictions_key}", locally=locally)

    # Keep only the latest model version and its latest prediction per timestamp
    last_model_version = preds_df["model_version"].max()
    preds_df = (
        preds_df.loc[lambda x: x["model_version"] == last_model_version]
        .sort_values("run_time")
        .drop_duplicates("prediction_for_datetime", keep="last")
        .set_index("prediction_for_datetime")
        .sort_index()
    )

    train_data_df = all_features_df.loc[lambda x: x.index.date <= train_data_cutoff][
        columns_to_watch
    ].tail(10_000)

    raw_df = read_sarah3(
        f"{root}{get_raw_data_prefix(lat, long)}year={year}/", locally=locally
    )
    ground_truth = build_tree_features(raw_df)["target"].dropna()

    eval_df = preds_df[["prediction"]].join(ground_truth, how="inner")

    # Evidently datasets
    train_data_ev = Dataset.from_pandas(
        train_data_df,
        data_definition=data_defition,
    )
    preds_ev = Dataset.from_pandas(
        preds_df[columns_to_watch], data_definition=data_defition
    )

    report = Report([DataSummaryPreset(), DataDriftPreset()])
    my_eval = report.run(train_data_ev, preds_ev)

    my_eval.save_html("report.html")

    if eval_df.empty:
        logger.warning("No regression ground truth, skipping it")
        return

    eval_ev = Dataset.from_pandas(
        eval_df,
        data_definition=DataDefinition(regression=[Regression()]),
    )
    report2 = Report([RegressionPreset()])
    my_eval2 = report2.run(eval_ev)
    my_eval2.save_html("report2.html")

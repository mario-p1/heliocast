import datetime as dt
import logging
from typing import Any

import mlflow
import pandas as pd
from evidently import DataDefinition, Dataset, Regression, Report
from evidently.core.metric_types import MeanStdMetricTests
from evidently.presets import (
    DataDriftPreset,
    DataSummaryPreset,
    RegressionPreset,
)
from evidently.tests import gt, lt

from heliocast.data import read_sarah3, read_window_predictions
from heliocast.features import build_tree_features
from heliocast.storage import (
    get_raw_data_prefix,
    get_report_file_key,
    save_to_file,
)
from heliocast.utils import (
    LOCAL_DATA_ROOT,
    config,
    get_current_utc_date,
    setup_logging,
)

logger = logging.getLogger(__name__)


def get_train_data_cutoff(model_name: str, model_version: int) -> dt.datetime:
    run_id = (
        mlflow.MlflowClient().get_model_version(model_name, str(model_version)).run_id
    )
    return dt.datetime.fromisoformat(
        mlflow.get_run(run_id).data.params["final_train_end"]
    )


def data_drift_report(
    all_features_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    train_data_cutoff: dt.datetime,
) -> None:
    # TODO: Enable data versioning before enabling data drift report.
    columns_to_watch = ["lag_49", "lag_72", "lag_168", "hour_mean_7d"]
    data_defition = DataDefinition(numerical_columns=columns_to_watch)

    train_data_df = (
        all_features_df.loc[lambda x: x.index <= train_data_cutoff]
        .tail(8760 * 2)
        .loc[lambda x: x["hour_mean_7d"] > 0][columns_to_watch]
    )
    current_df = preds_df[columns_to_watch].loc[lambda x: x["hour_mean_7d"] > 0]

    train_data = Dataset.from_pandas(
        train_data_df,
        data_definition=data_defition,
    )
    preds_data = Dataset.from_pandas(current_df, data_definition=data_defition)

    report = Report([DataSummaryPreset(), DataDriftPreset()])
    eval = report.run(train_data, preds_data)
    eval.save_html("data_drift_report.html")


def performance_report(preds_df: pd.DataFrame, ground_truth: pd.DataFrame) -> str:
    preds_vs_target_df = preds_df[["prediction", "hour_mean_7d"]].join(
        ground_truth, how="inner"
    )

    if preds_vs_target_df.empty:
        raise ValueError(
            "No overlapping timestamps between predictions and ground truth."
        )

    # Filter daylight hours: with target > 0
    preds_vs_target_df = preds_vs_target_df.loc[lambda x: x["target"] > 0]

    baseline_error = preds_vs_target_df["target"] - preds_vs_target_df["hour_mean_7d"]
    baseline_mae = baseline_error.abs().mean()
    baseline_rmse = (baseline_error**2).mean() ** 0.5

    preds_vs_target_data = Dataset.from_pandas(
        preds_vs_target_df[["prediction", "target"]],
        data_definition=DataDefinition(regression=[Regression()]),
    )

    report = Report(
        [
            RegressionPreset(
                mae_tests=MeanStdMetricTests(mean=[lt(baseline_mae)]),
                rmse_tests=[lt(baseline_rmse)],
                r2score_tests=[gt(0)],
                mape_tests=MeanStdMetricTests(mean=[]),
            )
        ],
        include_tests=True,
    )
    eval = report.run(preds_vs_target_data)
    return eval.get_html_str(as_iframe=False)


def lambda_handler(event: dict, context: Any):
    setup_logging()

    # Event data
    report_date = event.get("report_date")
    report_date = (
        dt.date.fromisoformat(report_date) if report_date else get_current_utc_date()
    )
    locally = bool(event.get("locally", False))
    root = f"{LOCAL_DATA_ROOT}/" if locally else ""

    lat = "42.00"
    long = "21.43"
    report_last_days = 14

    # tree_features_key = get_tree_features_file_key(get_features_prefix(lat, long))
    # all_features_df = read_features(f"{root}{tree_features_key}", locally=locally)

    start_date = report_date - dt.timedelta(days=report_last_days)
    preds_df = read_window_predictions(
        lat, long, root, locally, start_date, report_date
    )
    years = range(start_date.year, report_date.year + 1)

    # Keep only the latest model version and its latest prediction per timestamp
    last_model_version = preds_df["model_version"].max()
    preds_df = (
        preds_df.loc[lambda x: x["model_version"] == last_model_version]
        .sort_values("run_time")
        .drop_duplicates("prediction_for_datetime", keep="last")
        .set_index("prediction_for_datetime")
        .sort_index()
    )

    model_name = preds_df["model_name"].iloc[0]
    train_data_cutoff = get_train_data_cutoff(model_name, last_model_version)
    logger.info(
        f"Train data cutoff for {model_name} v{last_model_version}: {train_data_cutoff}"
    )

    raw_df = pd.concat(
        read_sarah3(
            f"{root}{get_raw_data_prefix(lat, long)}year={year}/", locally=locally
        )
        for year in years
    )
    ground_truth = build_tree_features(raw_df)[["target"]].dropna()

    # data_drift_report(all_features_df, preds_df, train_data_cutoff)
    report_html = performance_report(preds_df, ground_truth)

    if locally:
        with open("performance_report.html", "w") as f:
            f.write(report_html)
        logger.info("Performance report saved to performance_report.html")
    else:
        report_key = get_report_file_key(lat, long, report_date.isoformat())
        save_to_file(report_key, report_html, content_type="text/html")
        logger.info(
            f"Performance report saved to s3://{config.DATA_BUCKET}/{report_key}"
        )

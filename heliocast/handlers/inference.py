import json
import logging
from collections import defaultdict
from datetime import timedelta
from typing import Any

import boto3

from heliocast import openmeteo
from heliocast.features import build_tree_features
from heliocast.utils import LOCATIONS, config, get_current_utc_date, setup_logging

logger = logging.getLogger(__name__)
setup_logging()


def lambda_handler(event: dict, context: Any):

    # Skopje is the only city with available model, use that for inference
    lat = LOCATIONS["SKOPJE"]["LAT"]
    long = LOCATIONS["SKOPJE"]["LONG"]

    inference_date = get_current_utc_date()
    fetch_previous_days = 10
    logger.info(f"Running inference for {inference_date.date()} at ({lat}, {long})")

    raw_df = openmeteo.fetch_sarah3_radiation(
        latitude=lat,
        longitude=long,
        start_date=(inference_date - timedelta(days=fetch_previous_days)).strftime(
            "%Y-%m-%d"
        ),
        end_date=inference_date.strftime("%Y-%m-%d"),
    ).set_index("datetime")
    logger.info(f"Fetched {len(raw_df)} rows of raw data")

    features_df = build_tree_features(raw_df)

    # Get only current day
    features_df = features_df.loc[lambda x: x.index.date >= inference_date.date()]

    # Filter columns
    features_df = features_df[
        [
            "hour",
            "day_of_year",
            "lag_49",
            "lag_72",
            "lag_168",
            "hour_mean_7d",
        ]
    ].copy()

    # Drop na
    features_df = features_df.dropna()

    # raw_df.to_csv("raw_data.csv", index=True)
    # features_df.to_csv("features.csv", index=True)

    # Call endpoint
    logger.info(f"Calling endpoint {config.SARAH3_PREDICTOR_ENDPOINT_NAME}")
    endpoint_response = boto3.client("sagemaker-runtime").invoke_endpoint(
        EndpointName=config.SARAH3_PREDICTOR_ENDPOINT_NAME,
        ContentType="text/csv",
        Body=features_df.to_csv(index=False),
    )

    invoked_product_variant = endpoint_response["InvokedProductionVariant"]
    logger.info(f"Invoked production variant: {invoked_product_variant}")

    inference_results = json.loads(endpoint_response["Body"].read().decode())

    results_df = features_df.assign(prediction=inference_results["predictions"])

    # Sanity check: if prediction is negative, set it to 0
    results_df.loc[lambda x: x["prediction"] < 0, "prediction"] = 0
    logger.info(f"Received {len(results_df)} predictions")

    # results_df.to_csv("results.csv", index=True)

    predictions = defaultdict(dict)
    for index, row in results_df.iterrows():
        date = index.strftime("%Y-%m-%d")
        hour = int(row["hour"])
        predictions[date][hour] = float(row["prediction"])

    return {"statusCode": 200, "result": predictions}

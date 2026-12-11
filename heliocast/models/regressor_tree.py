import datetime as dt
import logging
from pathlib import Path
from typing import Annotated

import mlflow
import pandas as pd
import typer
import xgboost as xgb
from mlflow.models import infer_signature

from heliocast.data import read_features, split_train_valid_test_by_index
from heliocast.metrics import calculate_metrics
from heliocast.registry import beats_baseline
from heliocast.utils import setup_logging

INPUT_DIR = Path("/opt/ml/input/data/features")


logger = logging.getLogger(__name__)


def find_best_n_estimators(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
) -> int:
    logger.info("Finding best iteration for XGBoost model...")
    model_find_iteration = xgb.XGBRegressor(n_estimators=1000, early_stopping_rounds=50)
    model_find_iteration.fit(
        X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=100
    )
    logger.info(f"Best iteration: {model_find_iteration.best_iteration}")

    return model_find_iteration.best_iteration + 1


def train_model(X: pd.DataFrame, y: pd.Series, n_estimators: int) -> xgb.XGBRegressor:
    model = xgb.XGBRegressor(n_estimators=n_estimators)
    model.fit(X, y)

    return model


def main(
    input_dir: Annotated[Path, typer.Option()] = INPUT_DIR,
    train_size: Annotated[float, typer.Option()] = 0.9,
    valid_size: Annotated[float, typer.Option()] = 0.05,
    as_of: Annotated[dt.date | None, typer.Option()] = None,
):
    MODEL_REGISTRY_NAME = "SARAH3-predictor"

    setup_logging()
    logger.info("Starting training of XGBoost regression model...")

    mlflow.set_experiment("SARAH3-predictor")

    features_df = read_features(input_dir / "tree_features.csv", locally=True)

    if as_of is not None:
        features_df = features_df[
            features_df.index.date <= pd.to_datetime(as_of).date()
        ]
        logger.info(f"Filtering features to only include data up to {as_of}")

    logger.info(f"Loaded {len(features_df)} rows from {input_dir}")

    train_df, valid_df, test_df = split_train_valid_test_by_index(
        features_df, train_size, valid_size
    )

    target = "target"
    X_train, y_train = train_df.drop(columns=target), train_df[target]
    X_valid, y_valid = valid_df.drop(columns=target), valid_df[target]
    X_test, y_test = test_df.drop(columns=target), test_df[target]

    best_iteration = find_best_n_estimators(X_train, y_train, X_valid, y_valid)

    logger.info("Training XGBoost model on train and valid for evaluation...")
    eval_model = train_model(
        pd.concat([X_train, X_valid]), pd.concat([y_train, y_valid]), best_iteration
    )
    test_preds = eval_model.predict(X_test)
    test_metrics = calculate_metrics(y_test.to_numpy(), test_preds)
    logger.info(f"Test metrics: {test_metrics}")

    logger.info("Training final XGBoost model on all data...")
    X, y = features_df.drop(columns=target), features_df[target]
    final_model = train_model(X, y, best_iteration)

    model_uri = _log_mlflow(
        train_size=train_size,
        valid_size=valid_size,
        features_df=features_df,
        train_df=train_df,
        valid_df=valid_df,
        test_df=test_df,
        eval_model=eval_model,
        test_metrics=test_metrics,
        X=X,
        final_model=final_model,
    )

    logger.info("Training complete. Model and metrics logged to MLflow.")

    if beats_baseline(eval_model, test_df):
        model_version = mlflow.register_model(
            model_uri=model_uri, name=MODEL_REGISTRY_NAME
        )
        logger.info(
            f"Model registered in MLflow registry: {model_version.name}"
            f" with version: {model_version.version}"
        )

        mlflow.MlflowClient().set_registered_model_alias(
            name=model_version.name, version=model_version.version, alias="production"
        )
    else:
        logger.info("Challenger model does not beat baseline.")


def _log_mlflow(
    *,
    train_size,
    valid_size,
    features_df,
    train_df,
    valid_df,
    test_df,
    eval_model,
    test_metrics,
    X,
    final_model,
) -> str:
    with mlflow.start_run():
        mlflow.log_params(
            {
                f"xgb_{k}": v
                for k, v in final_model.get_params().items()
                if v is not None
            }
        )
        mlflow.log_params(
            {
                "train_size": train_size,
                "valid_size": valid_size,
                "early_stop_train_start": train_df.index.min().isoformat(),
                "early_stop_train_end": train_df.index.max().isoformat(),
                "early_stop_valid_start": valid_df.index.min().isoformat(),
                "early_stop_valid_end": valid_df.index.max().isoformat(),
                "eval_train_start": train_df.index.min().isoformat(),
                "eval_train_end": valid_df.index.max().isoformat(),
                "eval_test_start": test_df.index.min().isoformat(),
                "eval_test_end": test_df.index.max().isoformat(),
                "final_train_start": features_df.index.min().isoformat(),
                "final_train_end": features_df.index.max().isoformat(),
                "model_type": "xgboost",
            }
        )
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

        mlflow.models.evaluate(
            model=eval_model.predict,
            data=test_df,
            targets="target",
            model_type="regressor",
        )

        # Log final model
        model_info = mlflow.xgboost.log_model(
            final_model,
            name="model",
            signature=infer_signature(X, final_model.predict(X)),
        )
        return model_info.model_uri


if __name__ == "__main__":
    typer.run(main)

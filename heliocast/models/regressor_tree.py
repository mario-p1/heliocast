import logging
from pathlib import Path
from typing import Annotated

import mlflow
import pandas as pd
import typer
import xgboost as xgb
from mlflow.models import infer_signature

from heliocast.data import split_train_valid_test_by_index
from heliocast.metrics import calculate_metrics

INPUT_DIR = Path("/opt/ml/input/data/features")
MODEL_DIR = Path("/opt/ml/model")

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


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
    model_dir: Annotated[Path, typer.Option()] = MODEL_DIR,
    train_size: Annotated[float, typer.Option()] = 0.9,
    valid_size: Annotated[float, typer.Option()] = 0.05,
):
    logger.info("Starting training of XGBoost regression model...")

    mlflow.set_experiment("SARAH3-predictor")

    features_df = pd.read_csv(
        input_dir / "tree_features.csv", index_col="datetime", parse_dates=True
    )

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

    with mlflow.start_run():
        mlflow.log_params(final_model.get_params())
        mlflow.log_params(
            {
                "train_period": f"{train_df.index[0]} to {train_df.index[-1]}",
                "valid_period": f"{valid_df.index[0]} to {valid_df.index[-1]}",
                "test_period": f"{test_df.index[0]} to {test_df.index[-1]}",
                "model_type": "xgboost",
            }
        )
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.xgboost.log_model(
            final_model,
            name="model",
            signature=infer_signature(X, final_model.predict(X)),
        )
        mlflow.models.evaluate(
            data=test_df.assign(prediction=test_preds),
            targets="target",
            predictions="prediction",
            model_type="regressor",
        )

    final_model.save_model(model_dir / "model.json")
    logger.info(f"Saved model to {model_dir / 'model.json'}")


if __name__ == "__main__":
    typer.run(main)

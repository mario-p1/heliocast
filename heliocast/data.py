import datetime as dt
from pathlib import Path

import pandas as pd

from heliocast.storage import (
    find_files_at_loc,
    get_predictions_file_key,
    read_s3_csv_df,
    read_s3_jsonl_df,
)


def read_sarah3(folder: str | Path, *, locally: bool = False) -> pd.DataFrame:
    """
    Reads all `sarah3.csv` files under `folder`, from S3 (prefix) or locally.
    """
    if locally:
        dfs = [pd.read_csv(csv) for csv in sorted(Path(folder).rglob("sarah3.csv"))]
    else:
        dfs = [
            read_s3_csv_df(csv) for csv in find_files_at_loc(str(folder), "/sarah3.csv")
        ]
    df = pd.concat(dfs, ignore_index=True)

    df["datetime"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    return df.set_index("datetime")


def read_features(path, *, locally=False) -> pd.DataFrame:
    df = pd.read_csv(path) if locally else read_s3_csv_df(path)
    return df.assign(datetime=pd.to_datetime(df["datetime"])).set_index("datetime")


def read_predictions(path, *, locally=False) -> pd.DataFrame:
    df = pd.read_json(path, lines=True) if locally else read_s3_jsonl_df(path)
    return df.assign(
        prediction_for_datetime=pd.to_datetime(df["prediction_for_datetime"]),
        model_version=df["model_version"].astype(int),
        run_time=pd.to_datetime(df["run_time"]),
    )


def drop_incomplete_tail(df: pd.DataFrame) -> pd.DataFrame:
    last_complete_row = df[df.notna().all(axis=1)].iloc[-1]
    return df.loc[df["timestamp"] <= last_complete_row["timestamp"]]


def interpolate_with_lag(series: pd.Series, lag: int) -> pd.Series:
    series = series.copy()

    lagged = series.shift(lag)

    while True:
        filled = series.fillna(lagged)
        if filled.isna().sum() == series.isna().sum():
            break
        series = filled

    return filled


def split_train_valid_test_by_index(
    df: pd.DataFrame, train_size: float, valid_size: float
):
    df = df.sort_index()
    test_size = 1.0 - train_size - valid_size

    train_pos = int(df.shape[0] * train_size)
    valid_pos = train_pos + int(df.shape[0] * valid_size)
    test_pos = valid_pos + int(df.shape[0] * test_size)

    return (
        df.iloc[:train_pos],
        df.iloc[train_pos:valid_pos],
        df.iloc[valid_pos:test_pos],
    )


def read_window_predictions(
    lat: str,
    long: str,
    root: str,
    locally: bool,
    start_date: dt.date,
    end_date: dt.date,
) -> pd.DataFrame:
    preds_df = pd.concat(
        read_predictions(
            f"{root}{get_predictions_file_key(lat, long, year)}", locally=locally
        )
        for year in range(start_date.year, end_date.year + 1)
    )
    return preds_df.loc[
        lambda x: (
            (x["prediction_for_datetime"].dt.date > start_date)
            & (x["prediction_for_datetime"].dt.date <= end_date)
        )
    ]

from typing import Any

import numpy as np


def calculate_metrics(y_true: np.ndarray, preds: np.ndarray) -> dict[str, Any]:
    residuals = preds - y_true
    daylight_residuals = residuals[y_true > 0]

    mse = (residuals**2).mean()
    mse_daylight = (daylight_residuals**2).mean()

    return {
        "mse": mse,
        "rmse": np.sqrt(mse),
        "residual_mean": residuals.mean(),
        "mse_daylight": mse_daylight,
        "rmse_daylight": np.sqrt(mse_daylight),
        "residual_mean_daylight": daylight_residuals.mean(),
    }

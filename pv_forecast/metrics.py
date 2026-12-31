"""Error measures of Section 4.3."""

import numpy as np

MAPE_MIN_FRACTION = 0.01  # MAPE is undefined at zero power, so such hours are left out


def evaluate(actual: np.ndarray, forecast: np.ndarray, nominal: np.ndarray,
             resamples: int = 1000, seed: int = 0) -> dict[str, float]:
    """actual, forecast: [samples, 24] in kW; nominal: [samples] in kWp."""
    error = actual - forecast
    nominal = np.broadcast_to(np.asarray(nominal, dtype=float)[:, None], actual.shape)
    producing = actual > MAPE_MIN_FRACTION * nominal
    if not producing.any():
        raise ValueError("no hour with production in the evaluated data")
    percentage = 100 * np.abs(error[producing]) / actual[producing]
    rmse = np.sqrt(np.mean(error**2))
    rng = np.random.default_rng(seed)
    means = [rng.choice(percentage, percentage.size).mean() for _ in range(resamples)]
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "mbe_kw": float(error.mean()),
        "mae_kw": float(np.abs(error).mean()),
        "mae_percent": float(100 * np.mean(np.abs(error) / nominal)),
        "mape_percent": float(percentage.mean()),
        "mape_ci95_low": float(low),
        "mape_ci95_high": float(high),
        "mse_kw2": float(np.mean(error**2)),
        "rmse_kw": float(rmse),
        "nrmse_percent": float(100 * rmse / (actual.max() - actual.min())),
    }

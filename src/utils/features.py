import numpy as np
import pandas as pd


def build_features(df: pd.DataFrame, residuals: np.ndarray | None = None) -> pd.DataFrame:
    """Build feature matrix for Isolation Forest from time series data.

    Args:
        df: DataFrame with 'timestamp' and 'impressions' columns.
        residuals: Optional Prophet residuals (actual - predicted).

    Returns:
        Feature DataFrame aligned with input index.
    """
    features = pd.DataFrame(index=df.index)

    # Time features
    features["hour"] = df["timestamp"].dt.hour
    features["day_of_week"] = df["timestamp"].dt.dayofweek
    features["is_weekend"] = (features["day_of_week"] >= 5).astype(int)
    features["minute_of_day"] = df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute

    # Value features
    impressions = df["impressions"].values.astype(float)
    features["impressions"] = impressions

    # Rolling statistics
    for window in [6, 12, 36]:  # 30min, 1h, 3h at 5min intervals
        roll = pd.Series(impressions).rolling(window, min_periods=1)
        features[f"rolling_mean_{window}"] = roll.mean().values
        features[f"rolling_std_{window}"] = roll.std().fillna(0).values

    # Deviation from rolling mean
    features["deviation_from_mean_12"] = (
        impressions - features["rolling_mean_12"]
    ) / features["rolling_std_12"].replace(0, 1)

    # Rate of change
    features["rate_of_change"] = pd.Series(impressions).pct_change().fillna(0).values

    # Residuals from Prophet
    if residuals is not None:
        features["residual"] = residuals
        features["abs_residual"] = np.abs(residuals)

    return features

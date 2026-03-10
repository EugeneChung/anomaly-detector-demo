import numpy as np
import pandas as pd

from config.settings import MockDataSettings
from src.data.base import DataSource


class MockDataGenerator(DataSource):
    """Generates mock ad impression data with realistic patterns and injected anomalies."""

    def __init__(self, settings: MockDataSettings | None = None):
        self.settings = settings or MockDataSettings()
        self.rng = np.random.default_rng(self.settings.random_seed)
        self._anomaly_labels: pd.Series | None = None

    def fetch(self) -> pd.DataFrame:
        df = self._generate_base_series()
        df = self._inject_anomalies(df)
        return df

    @property
    def anomaly_labels(self) -> pd.Series | None:
        """Ground truth anomaly labels from the last fetch() call."""
        return self._anomaly_labels

    def _generate_base_series(self) -> pd.DataFrame:
        s = self.settings
        total_points = s.days * 24 * 60 // s.interval_minutes
        timestamps = pd.date_range(
            start="2026-02-24", periods=total_points, freq=f"{s.interval_minutes}min"
        )

        hours = timestamps.hour + timestamps.minute / 60.0
        # Sine wave peaking around 13-15h, trough at 3-5h
        daily_pattern = np.sin((hours - 5) * np.pi / 12)
        daily_pattern = np.clip(daily_pattern, 0, 1)

        amplitude = s.peak_impressions - s.trough_impressions
        base_values = s.trough_impressions + amplitude * daily_pattern

        # Weekly multiplier
        day_of_week = timestamps.dayofweek  # 0=Mon, 6=Sun
        weekly_mult = np.ones(len(timestamps))
        weekly_mult[day_of_week == 5] = s.weekend_saturday_multiplier
        weekly_mult[day_of_week == 6] = s.weekend_sunday_multiplier

        base_values = base_values * weekly_mult

        # Gaussian noise
        noise = self.rng.normal(0, s.noise_ratio * base_values)
        values = base_values + noise
        values = np.maximum(values, 0).astype(int)

        return pd.DataFrame({"timestamp": timestamps, "impressions": values})

    def _inject_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        s = self.settings
        n = len(df)
        anomaly_flags = np.zeros(n, dtype=bool)
        anomaly_types = np.full(n, "", dtype=object)
        values = df["impressions"].values.astype(float)

        num_anomalies = max(1, int(n * s.anomaly_ratio))

        # Split budget: ~40% spikes, ~30% drops, ~30% drifts
        n_spikes = max(1, int(num_anomalies * 0.4))
        n_drops = max(1, int(num_anomalies * 0.3))
        n_drifts = max(1, num_anomalies - n_spikes - n_drops)

        available = set(range(n))

        # Spikes
        spike_indices = self.rng.choice(list(available), size=n_spikes, replace=False)
        for idx in spike_indices:
            multiplier = self.rng.uniform(*s.spike_range)
            values[idx] = values[idx] * multiplier
            anomaly_flags[idx] = True
            anomaly_types[idx] = "spike"
            available.discard(idx)

        # Drops
        drop_indices = self.rng.choice(list(available), size=n_drops, replace=False)
        for idx in drop_indices:
            multiplier = self.rng.uniform(*s.drop_range)
            values[idx] = values[idx] * multiplier
            anomaly_flags[idx] = True
            anomaly_types[idx] = "drop"
            available.discard(idx)

        # Gradual drifts
        for _ in range(n_drifts):
            duration_hours = self.rng.integers(s.drift_duration_hours[0], s.drift_duration_hours[1] + 1)
            duration_points = duration_hours * 60 // s.interval_minutes
            max_start = n - duration_points
            if max_start <= 0:
                continue
            start = self.rng.integers(0, max_start)
            magnitude = self.rng.uniform(*s.drift_magnitude)
            direction = self.rng.choice([-1, 1])

            for j in range(duration_points):
                idx = start + j
                if idx in available:
                    progress = j / duration_points
                    drift_factor = 1 + direction * magnitude * progress
                    values[idx] = values[idx] * drift_factor
                    anomaly_flags[idx] = True
                    anomaly_types[idx] = "drift"
                    available.discard(idx)

        df = df.copy()
        df["impressions"] = np.maximum(values, 0).astype(int)
        df["is_anomaly"] = anomaly_flags
        df["anomaly_type"] = anomaly_types
        self._anomaly_labels = pd.Series(anomaly_flags, index=df.index)
        return df

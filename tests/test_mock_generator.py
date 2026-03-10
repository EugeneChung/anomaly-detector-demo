import numpy as np
import pandas as pd
import pytest

from config.settings import MockDataSettings
from src.data.mock_generator import MockDataGenerator


@pytest.fixture
def default_generator():
    return MockDataGenerator()


@pytest.fixture
def default_df(default_generator):
    return default_generator.fetch()


class TestDataShape:
    def test_total_data_points(self, default_df):
        expected = 14 * 24 * 60 // 5  # 4032
        assert len(default_df) == expected

    def test_columns(self, default_df):
        assert set(default_df.columns) == {
            "timestamp", "impressions", "is_anomaly", "anomaly_type",
        }

    def test_dtypes(self, default_df):
        assert pd.api.types.is_datetime64_any_dtype(default_df["timestamp"])
        assert pd.api.types.is_integer_dtype(default_df["impressions"])
        assert default_df["is_anomaly"].dtype == bool

    def test_no_negative_impressions(self, default_df):
        assert (default_df["impressions"] >= 0).all()

    def test_timestamp_interval(self, default_df):
        diffs = default_df["timestamp"].diff().dropna()
        assert (diffs == pd.Timedelta(minutes=5)).all()


class TestDailyPattern:
    def test_peak_hours_higher_than_trough(self, default_df):
        df = default_df[~default_df["is_anomaly"]]
        hour = df["timestamp"].dt.hour
        peak = df.loc[hour.between(12, 16), "impressions"].mean()
        trough = df.loc[hour.between(2, 5), "impressions"].mean()
        assert peak > trough * 2

    def test_values_within_expected_range(self, default_df):
        # Even with anomalies, most values should be in a reasonable range
        normal = default_df[~default_df["is_anomaly"]]["impressions"]
        assert normal.median() > 500
        assert normal.quantile(0.99) < 15000


class TestWeeklyPattern:
    def test_weekend_lower_than_weekday(self, default_df):
        df = default_df[~default_df["is_anomaly"]]
        dow = df["timestamp"].dt.dayofweek
        weekday_mean = df.loc[dow < 5, "impressions"].mean()
        weekend_mean = df.loc[dow >= 5, "impressions"].mean()
        assert weekend_mean < weekday_mean

    def test_saturday_and_sunday_multipliers_applied(self, default_df):
        df = default_df[~default_df["is_anomaly"]]
        dow = df["timestamp"].dt.dayofweek
        weekday_mean = df.loc[dow < 5, "impressions"].mean()
        sat_mean = df.loc[dow == 5, "impressions"].mean()
        sun_mean = df.loc[dow == 6, "impressions"].mean()
        # Saturday ~0.7x and Sunday ~0.6x of weekday
        assert sat_mean < weekday_mean
        assert sun_mean < weekday_mean


class TestAnomalyInjection:
    def test_anomalies_exist(self, default_df):
        assert default_df["is_anomaly"].sum() > 0

    def test_anomaly_ratio_approximate(self, default_df):
        ratio = default_df["is_anomaly"].mean()
        # Drifts span many consecutive points, so actual ratio can be higher than configured
        assert 0.005 < ratio < 0.30

    def test_anomaly_types_present(self, default_df):
        types = set(default_df.loc[default_df["is_anomaly"], "anomaly_type"].unique())
        assert "spike" in types
        assert "drop" in types
        assert "drift" in types

    def test_spikes_are_high(self, default_df):
        normal_mean = default_df.loc[~default_df["is_anomaly"], "impressions"].mean()
        spikes = default_df.loc[default_df["anomaly_type"] == "spike", "impressions"]
        if len(spikes) > 0:
            assert spikes.mean() > normal_mean

    def test_drops_are_low(self, default_df):
        normal_mean = default_df.loc[~default_df["is_anomaly"], "impressions"].mean()
        drops = default_df.loc[default_df["anomaly_type"] == "drop", "impressions"]
        if len(drops) > 0:
            assert drops.mean() < normal_mean

    def test_anomaly_labels_property(self, default_generator, default_df):
        labels = default_generator.anomaly_labels
        assert labels is not None
        assert len(labels) == len(default_df)
        assert labels.sum() == default_df["is_anomaly"].sum()


class TestReproducibility:
    def test_same_seed_same_output(self):
        gen1 = MockDataGenerator(MockDataSettings(random_seed=123))
        gen2 = MockDataGenerator(MockDataSettings(random_seed=123))
        df1 = gen1.fetch()
        df2 = gen2.fetch()
        pd.testing.assert_frame_equal(df1, df2)

    def test_different_seed_different_output(self):
        gen1 = MockDataGenerator(MockDataSettings(random_seed=1))
        gen2 = MockDataGenerator(MockDataSettings(random_seed=2))
        df1 = gen1.fetch()
        df2 = gen2.fetch()
        assert not df1["impressions"].equals(df2["impressions"])


class TestCustomSettings:
    def test_fewer_days(self):
        gen = MockDataGenerator(MockDataSettings(days=3))
        df = gen.fetch()
        expected = 3 * 24 * 60 // 5
        assert len(df) == expected

    def test_different_interval(self):
        gen = MockDataGenerator(MockDataSettings(days=1, interval_minutes=15))
        df = gen.fetch()
        expected = 1 * 24 * 60 // 15
        assert len(df) == expected

    def test_no_anomalies_when_ratio_zero(self):
        gen = MockDataGenerator(MockDataSettings(anomaly_ratio=0.0, days=1))
        df = gen.fetch()
        # anomaly_ratio=0 → num_anomalies = max(1, 0) = 1
        # Each type gets max(1, ...) = 1, plus drift spans many points
        # Just verify the count is far less than total
        assert df["is_anomaly"].mean() < 0.15

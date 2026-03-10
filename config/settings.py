from dataclasses import dataclass, field


@dataclass
class MockDataSettings:
    days: int = 14
    interval_minutes: int = 5
    peak_impressions: int = 10000
    trough_impressions: int = 1000
    noise_ratio: float = 0.08
    weekend_saturday_multiplier: float = 0.7
    weekend_sunday_multiplier: float = 0.6
    anomaly_ratio: float = 0.02
    spike_range: tuple[float, float] = (3.0, 5.0)
    drop_range: tuple[float, float] = (0.05, 0.2)
    drift_duration_hours: tuple[int, int] = (2, 4)
    drift_magnitude: tuple[float, float] = (0.5, 1.0)
    random_seed: int = 42


@dataclass
class ProphetSettings:
    confidence_interval: float = 0.95
    daily_seasonality: bool = True
    weekly_seasonality: bool = True
    changepoint_prior_scale: float = 0.05


@dataclass
class IsolationForestSettings:
    contamination: float = 0.05
    n_estimators: int = 200
    random_state: int = 42
    extreme_score_threshold: float = -0.7


@dataclass
class EnsembleSettings:
    strategy: str = "and_with_extreme"  # prophet AND IF, or IF extreme alone


@dataclass
class Settings:
    mock_data: MockDataSettings = field(default_factory=MockDataSettings)
    prophet: ProphetSettings = field(default_factory=ProphetSettings)
    isolation_forest: IsolationForestSettings = field(default_factory=IsolationForestSettings)
    ensemble: EnsembleSettings = field(default_factory=EnsembleSettings)

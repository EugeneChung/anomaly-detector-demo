import pandas as pd

from src.data.base import DataSource


class KinesisSource(DataSource):
    """Stub for future Kinesis data source integration."""

    def __init__(self, stream_name: str, region: str = "ap-northeast-2"):
        self.stream_name = stream_name
        self.region = region

    def fetch(self) -> pd.DataFrame:
        raise NotImplementedError(
            "Kinesis source is not yet implemented. Use MockDataGenerator for development."
        )

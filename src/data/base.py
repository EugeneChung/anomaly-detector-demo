from abc import ABC, abstractmethod

import pandas as pd


class DataSource(ABC):
    """Abstract base class for data sources."""

    @abstractmethod
    def fetch(self) -> pd.DataFrame:
        """Fetch data and return a DataFrame with columns: timestamp, impressions.

        Returns:
            DataFrame with 'timestamp' (datetime) and 'impressions' (int) columns.
        """
        ...

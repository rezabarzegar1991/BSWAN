from typing import List
import pandas as pd


def load_multifeed_csv(path: str) -> pd.DataFrame:
    """Load a combined FX, equity, commodity, and Polymarket feed CSV."""
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return df


def merge_polymarket_signals(df: pd.DataFrame, pm_df: pd.DataFrame) -> pd.DataFrame:
    """Merge Polymarket signals into the primary feed using timestamp alignment."""
    if "timestamp" not in df.columns or "timestamp" not in pm_df.columns:
        raise ValueError("Both dataframes must contain a timestamp column")
    merged = pd.merge_asof(
        df.sort_values("timestamp"),
        pm_df.sort_values("timestamp"),
        on="timestamp",
        direction="backward",
        tolerance=pd.Timedelta("1s"),
    )
    return merged

from typing import List, Optional

import pandas as pd

try:
    import yfinance as yf
except ImportError:  # pragma: no cover
    yf = None


def _ensure_yfinance_available() -> None:
    if yf is None:
        raise ImportError("yfinance is required for real data fetching. Install with pip install yfinance")


def fetch_yfinance_close_matrix(
    symbols: List[str],
    period: str = "7d",
    interval: str = "1m",
    auto_adjust: bool = True,
    treads: bool = True,
) -> pd.DataFrame:
    """Fetch close prices for symbols using yfinance and return a wide DataFrame."""
    _ensure_yfinance_available()
    if len(symbols) == 0:
        raise ValueError("At least one symbol is required")

    data = yf.download(
        tickers=symbols,
        period=period,
        interval=interval,
        group_by="ticker",
        auto_adjust=auto_adjust,
        threads=treads,
        progress=False,
    )

    if data.empty:
        raise RuntimeError("No data returned from yfinance")

    if isinstance(data.columns, pd.MultiIndex):
        close = pd.DataFrame({
            symbol: data[(symbol, "Close")]
            for symbol in symbols
            if (symbol, "Close") in data.columns
        })
    else:
        close = pd.DataFrame({symbols[0]: data["Close"]})

    close = close.dropna(how="all")
    close = close.reset_index()
    if "timestamp" not in close.columns:
        close = close.rename(columns={close.columns[0]: "timestamp"})
    close["timestamp"] = pd.to_datetime(close["timestamp"], utc=True)
    return close


def build_real_multifeed(
    fx_symbols: List[str],
    equity_symbols: List[str],
    commodity_symbols: List[str],
    period: str = "7d",
    interval: str = "1m",
) -> pd.DataFrame:
    """Fetch FX, equity, and commodity close prices and return a merged DataFrame."""
    symbol_groups = {
        "fx": fx_symbols,
        "equities": equity_symbols,
        "commodities": commodity_symbols,
    }
    frames = [fetch_yfinance_close_matrix(symbols, period=period, interval=interval) for symbols in symbol_groups.values() if symbols]
    merged = frames[0]
    for frame in frames[1:]:
        merged = pd.merge_asof(
            merged.sort_values("timestamp"),
            frame.sort_values("timestamp"),
            on="timestamp",
            direction="backward",
            tolerance=pd.Timedelta(interval),
        )
    return merged

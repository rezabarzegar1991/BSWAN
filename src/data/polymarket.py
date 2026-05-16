import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

"""Polymarket data helpers.

This module prefers the official py-clob-client-v2 SDK for history and midpoint
fetching. When the SDK is unavailable or the request fails, it falls back to the
raw Polymarket HTTP endpoints.
"""

try:
    from py_clob_client_v2 import ClobClient
    from py_clob_client_v2.clob_types import PricesHistoryParams
except ImportError:  # pragma: no cover
    ClobClient = None
    PricesHistoryParams = None

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None

_LOGGER = logging.getLogger(__name__)
CLOB_BASE_URL = "https://clob.polymarket.com"


def _ensure_requests_available() -> None:
    if requests is None:
        raise ImportError("requests is required to fetch Polymarket data.")


def simulate_polymarket_signals(start_time: datetime, seconds: int, markets: list) -> pd.DataFrame:
    """Simulate Polymarket probability time series for research and testing."""
    rng = np.random.default_rng(2026)
    times = [start_time + timedelta(seconds=i) for i in range(seconds)]
    rows = []
    base = {m: 0.5 for m in markets}
    for t in times:
        for m in markets:
            step = rng.normal(loc=0.0, scale=0.002)
            base[m] = np.clip(base[m] + step, 0.01, 0.99)
        row = {"timestamp": t}
        row.update({f"PM_{m}": float(base[m]) for m in markets})
        rows.append(row)
    return pd.DataFrame(rows)


def _build_polymarket_client():
    if ClobClient is None:
        return None
    try:
        return ClobClient(CLOB_BASE_URL, chain_id=137)
    except Exception as exc:  # pragma: no cover
        _LOGGER.warning("Unable to initialize py-clob-client-v2: %s", exc)
        return None


def fetch_polymarket_midpoints(token_ids: list) -> dict:
    """Fetch current Polymarket midpoint prices for token IDs.

    This prefers the official py-clob-client-v2 SDK when available and falls back
    to the raw HTTP endpoint if needed.
    """
    if not token_ids:
        return {}

    sdk_client = _build_polymarket_client()
    if sdk_client is not None:
        params = [{"token_id": token_id} for token_id in token_ids]
        try:
            result = sdk_client.get_midpoints(params)
            if isinstance(result, dict):
                return result
        except Exception as exc:  # pragma: no cover
            _LOGGER.warning("Polymarket SDK midpoints fetch failed: %s", exc)

    if requests is None:
        _LOGGER.debug("requests unavailable; skipping polymarket midpoints fetch")
        return {}

    token_ids_csv = ",".join(token_ids)
    url = f"{CLOB_BASE_URL}/midpoints"
    try:
        resp = requests.get(url, params={"token_ids": token_ids_csv}, timeout=20)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:  # pragma: no cover - network-flaky
        _LOGGER.warning("Polymarket midpoints fetch failed: %s", exc)
        return {}


def _parse_timestamp(t_val: object) -> pd.Timestamp:
    """Parse a numeric timestamp value that may be seconds or milliseconds."""
    try:
        ts = int(t_val)
    except Exception:
        raise
    # heuristics: >1e12 => milliseconds
    unit = "ms" if ts > 1_000_000_000_000 else "s"
    return pd.to_datetime(ts, unit=unit, utc=True)


def fetch_polymarket_history(
    market_ids: list,
    start_ts: int,
    end_ts: int,
    interval: str = "1m",
    fidelity: int = 1,
) -> pd.DataFrame:
    """Fetch historical Polymarket market prices and return a timestamp-indexed DataFrame.

    This function is defensive: on network errors, unexpected response formats, or
    empty results it will return an empty DataFrame rather than raising, so the
    caller can continue with other market feeds.
    """
    if not market_ids:
        return pd.DataFrame()
    sdk_client = _build_polymarket_client()
    if sdk_client is not None and PricesHistoryParams is not None:
        rows = []
        for market_id in market_ids:
            try:
                data = sdk_client.get_prices_history(
                    PricesHistoryParams(
                        market=market_id,
                        start_ts=start_ts,
                        end_ts=end_ts,
                        interval=interval,
                        fidelity=fidelity,
                    )
                )
            except Exception as exc:  # pragma: no cover
                _LOGGER.warning("Polymarket SDK history fetch failed for %s: %s", market_id, exc)
                continue

            history = []
            if isinstance(data, dict):
                if isinstance(data.get("history"), dict):
                    history = data["history"].get(market_id, [])
                elif isinstance(data.get("history"), list):
                    history = data["history"]
                else:
                    history = data.get("history") or []
            elif isinstance(data, list):
                history = data

            if not isinstance(history, list):
                _LOGGER.debug("Unexpected SDK history format for %s: %s", market_id, type(history))
                continue

            for point in history:
                if not isinstance(point, dict):
                    continue
                try:
                    ts = _parse_timestamp(point.get("t"))
                    price = float(point.get("p"))
                except Exception:
                    _LOGGER.debug("Skipping malformed SDK history point for %s: %s", market_id, point)
                    continue
                rows.append({"timestamp": ts, f"PM_{market_id}": price})

        if rows:
            df = pd.DataFrame(rows)
            df = df.groupby("timestamp").last().sort_index().reset_index()
            return df

        _LOGGER.warning("Polymarket SDK returned no usable history rows; falling back to HTTP batch fetch")
    if requests is None:
        _LOGGER.debug("requests unavailable; cannot perform HTTP batch Polymarket fetch")
        return pd.DataFrame()

    url = f"{CLOB_BASE_URL}/batch-prices-history"
    payload = {
        "markets": market_ids,
        "start_ts": float(start_ts),
        "end_ts": float(end_ts),
        "interval": interval,
        "fidelity": fidelity,
    }
    try:
        resp = requests.post(url, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:  # pragma: no cover - network/flaky
        _LOGGER.warning("Polymarket history request failed: %s", exc)
        return pd.DataFrame()

    history = data.get("history") if isinstance(data, dict) else None
    if not history or not isinstance(history, dict):
        _LOGGER.warning("Unexpected Polymarket history response format")
        return pd.DataFrame()

    rows = []
    for market_id, series in history.items():
        if not isinstance(series, list):
            continue
        for point in series:
            try:
                ts = _parse_timestamp(point.get("t"))
                price = float(point.get("p"))
            except Exception:
                _LOGGER.debug("Skipping malformed history point for %s: %s", market_id, point)
                continue
            rows.append({
                "timestamp": ts,
                f"PM_{market_id}": price,
            })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df = df.groupby("timestamp").last().sort_index().reset_index()
    return df


def fetch_polymarket_market(market_url: str):
    """Fetch a live Polymarket market payload if requests is available.

    Returns the JSON payload or raises the original requests exception.
    """
    _ensure_requests_available()
    response = requests.get(market_url, timeout=10)
    response.raise_for_status()
    return response.json()

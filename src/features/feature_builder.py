"""Build a 4500-dimensional feature vector from recent price windows.

This builder models each time tick as a "book" and each close-price asset as a token.
It encodes FX pairs, export-related commodities, and stock-market proxies via structured
pair features and Polymarket context.
"""
from typing import List, Optional
import numpy as np
import pandas as pd

# Currency to representative stock proxies for the asset-country relationship.
CURRENCY_STOCK_MAP = {
    "EUR": ["^GDAXI"],
    "USD": ["^GSPC"],
    "JPY": ["^N225"],
    "GBP": ["^FTSE"],
    "AUD": ["^AXJO"],
    "CAD": ["^GSPC"],
    "CHF": ["^GSPC"],
    "NZD": ["^AXJO"],
}

COMMODITY_EXPORTER_STOCK_MAP = {
    "GC=F": ["^GSPC", "^N225"],
    "CL=F": ["^GSPC", "^FTSE"],
    "SI=F": ["^GSPC", "^FTSE"],
    "XAUUSD": ["^GSPC", "^N225"],
}

PAIR_DIM = 150
MAX_PAIR_TOKENS = 25
POLY_DIM = 150
CROSS_DIM = 600
TOTAL_DIM = 4500


def _extract_fx_currencies(symbol: str) -> List[str]:
    symbol = symbol.upper()
    if symbol.endswith("=X"):
        symbol = symbol[:-2]
    if len(symbol) == 6:
        return [symbol[:3], symbol[3:]]
    return []


def _is_fx_pair(symbol: str) -> bool:
    return bool(_extract_fx_currencies(symbol))


def _is_commodity(symbol: str) -> bool:
    return symbol.upper() in COMMODITY_EXPORTER_STOCK_MAP or symbol.upper().endswith("=F")


def _safe_series(series: pd.Series) -> np.ndarray:
    values = series.dropna().values
    if len(values) == 0:
        return np.array([])
    return values.astype(float)


def _recent_return_features(values: np.ndarray, length: int = 120) -> List[float]:
    if values.size <= 1:
        return [0.0] * length
    returns = np.diff(values) / (values[:-1] + 1e-9)
    if returns.size >= length:
        return returns[-length:].astype(float).tolist()
    padding = [0.0] * (length - returns.size)
    return padding + returns.astype(float).tolist()


def _summary_statistics(values: np.ndarray) -> List[float]:
    if values.size == 0:
        return [0.0] * 8
    returns = np.diff(values) / (values[:-1] + 1e-9) if values.size > 1 else np.array([])
    return [
        float(values[-1]),
        float(values[-1] - values[0]) if values.size > 0 else 0.0,
        float(np.mean(values)) if values.size > 0 else 0.0,
        float(np.std(values)) if values.size > 0 else 0.0,
        float(np.mean(returns)) if returns.size > 0 else 0.0,
        float(np.std(returns)) if returns.size > 0 else 0.0,
        float(np.max(returns)) if returns.size > 0 else 0.0,
        float(np.min(returns)) if returns.size > 0 else 0.0,
    ]


def _symbol_correlation(base_ser: pd.Series, proxy_ser: pd.Series) -> float:
    base = base_ser.dropna().astype(float)
    proxy = proxy_ser.dropna().astype(float)
    merged = pd.concat([base, proxy], axis=1, join="inner")
    if merged.shape[0] < 3:
        return 0.0
    corr = merged.pct_change().dropna().corr()
    if corr.shape != (2, 2):
        return 0.0
    value = corr.iloc[0, 1]
    return float(np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0))


def _pair_stock_proxies(symbol: str) -> List[str]:
    if _is_fx_pair(symbol):
        currencies = _extract_fx_currencies(symbol)
        proxies = []
        for code in currencies:
            proxies.extend(CURRENCY_STOCK_MAP.get(code, []))
        return list(dict.fromkeys(proxies))
    if symbol.upper() in COMMODITY_EXPORTER_STOCK_MAP:
        return COMMODITY_EXPORTER_STOCK_MAP[symbol.upper()]
    return []


def _polymarket_pair_features(window_df: pd.DataFrame, symbol: str, polymarket_cols: List[str]) -> List[float]:
    feats = []
    pm_cols = [c for c in polymarket_cols if symbol in c or c.endswith(symbol)]
    for col in pm_cols:
        if col in window_df.columns:
            ser = window_df[col].dropna().astype(float)
            feats.append(ser.iloc[-1] if not ser.empty else 0.5)
            feats.append(ser.pct_change().fillna(0.0).iloc[-1] if ser.size > 1 else 0.0)
            feats.append(float(np.std(ser.pct_change().dropna())) if ser.size > 1 else 0.0)
    return feats


def build_pair_features(window_df: pd.DataFrame, symbol: str, polymarket_cols: List[str]) -> np.ndarray:
    """Build a 150-dim feature token for an asset pair by encoding price and linked market context."""
    base_series = window_df[symbol] if symbol in window_df.columns else pd.Series(dtype=float)
    values = _safe_series(base_series)
    feats: List[float] = _recent_return_features(values, length=120)
    feats.extend(_summary_statistics(values))

    proxies = _pair_stock_proxies(symbol)
    for proxy in proxies[:4]:
        if proxy in window_df.columns and not base_series.dropna().empty and len(window_df[proxy].dropna()) > 0:
            feats.append(_symbol_correlation(base_series, window_df[proxy]))
            proxy_last = float(window_df[proxy].dropna().iloc[-1])
            base_last = float(base_series.dropna().iloc[-1])
            if proxy_last != 0.0:
                feats.append(base_last / proxy_last - 1.0)
            else:
                feats.append(0.0)
        else:
            feats.extend([0.0, 0.0])

    if not proxies:
        feats.extend([0.0, 0.0] * 4)

    if _is_commodity(symbol):
        feats.append(float(np.mean(values[-5:])) if values.size >= 5 else 0.0)
        feats.append(float(np.std(values[-5:])) if values.size >= 5 else 0.0)
        feats.append(float(values[-1] - values[0]) if values.size >= 2 else 0.0)
    else:
        feats.extend([0.0, 0.0, 0.0])

    feats.extend(_polymarket_pair_features(window_df, symbol, polymarket_cols))

    if len(feats) < PAIR_DIM:
        feats.extend([0.0] * (PAIR_DIM - len(feats)))
    values = np.array(feats[:PAIR_DIM], dtype=float)
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def compute_group_cross_features(window_df: pd.DataFrame, groups: List[List[str]]) -> np.ndarray:
    """Compute a longer cross-group feature block for the book vector."""
    feats = []
    for group in groups:
        group_feats: List[float] = []
        present = [c for c in group if c in window_df.columns]
        if len(present) < 2:
            group_feats = [0.0] * 200
            feats.extend(group_feats)
            continue

        sub = window_df[present].dropna(axis=0, how="any")
        if len(sub) < 3:
            group_feats = [0.0] * 200
            feats.extend(group_feats)
            continue

        returns = sub.pct_change().dropna()
        if returns.empty:
            group_feats = [0.0] * 200
            feats.extend(group_feats)
            continue

        selected = present[:20]
        returns = returns[selected]
        corr = returns.corr().values
        upper = corr[np.triu_indices_from(corr, k=1)].tolist()
        upper = upper[:190] + [0.0] * max(0, 190 - len(upper))

        group_stats = [
            float(np.mean(returns.values)),
            float(np.std(returns.values)),
            float(np.max(returns.values)),
            float(np.min(returns.values)),
            float(np.mean(np.std(returns, axis=0))),
            float(np.std(np.std(returns, axis=0))),
            float(np.mean(returns.iloc[-1].values)),
            float(np.median(returns.values)),
            float(np.mean(np.abs(returns.values))),
            float(np.mean(np.square(returns.values))),
        ]

        group_feats = upper + group_stats
        if len(group_feats) < 200:
            group_feats.extend([0.0] * (200 - len(group_feats)))
        else:
            group_feats = group_feats[:200]

        feats.extend(group_feats)

    if len(feats) < CROSS_DIM:
        feats.extend([0.0] * (CROSS_DIM - len(feats)))
    values = np.array(feats[:CROSS_DIM], dtype=float)
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def polymarket_features(window_df: pd.DataFrame, polymarket_cols: List[str]) -> np.ndarray:
    """Compute a feature block from Polymarket probability columns."""
    feats = []
    for col in polymarket_cols:
        if col in window_df.columns:
            ser = window_df[col].dropna().astype(float)
            feats.append(ser.iloc[-1] if len(ser) > 0 else 0.5)
            feats.append(ser.pct_change().fillna(0.0).iloc[-1] if len(ser) > 1 else 0.0)
            feats.append(float(np.std(ser.pct_change().dropna())) if len(ser) > 1 else 0.0)
        else:
            feats.extend([0.5, 0.0, 0.0])
    if len(feats) < POLY_DIM:
        feats.extend([0.0] * (POLY_DIM - len(feats)))
    values = np.array(feats[:POLY_DIM], dtype=float)
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def build_4500_vector(window_df: pd.DataFrame, assets: List[str], polymarket_cols: Optional[List[str]] = None) -> np.ndarray:
    """Build a 4500-dim vector from asset windows and optional Polymarket context."""
    polymarket_cols = polymarket_cols or []
    asset_order = [a for a in assets if _is_fx_pair(a)]
    asset_order += [a for a in assets if _is_commodity(a) and a not in asset_order]
    asset_order += [a for a in assets if a not in asset_order]
    asset_tokens = asset_order[:MAX_PAIR_TOKENS]
    if len(asset_tokens) == 0:
        return np.zeros(TOTAL_DIM, dtype=float)

    pair_blocks = [build_pair_features(window_df, symbol, polymarket_cols) for symbol in asset_tokens]
    if len(pair_blocks) < MAX_PAIR_TOKENS:
        repeats = int(np.ceil(MAX_PAIR_TOKENS / len(pair_blocks)))
        pair_blocks = (pair_blocks * repeats)[:MAX_PAIR_TOKENS]
    pair_block = np.concatenate(pair_blocks, axis=0)
    pm_block = polymarket_features(window_df, polymarket_cols)
    fx_assets = [a for a in assets if _is_fx_pair(a)]
    equity_assets = [a for a in assets if a not in fx_assets and not _is_commodity(a)]
    commodity_assets = [a for a in assets if _is_commodity(a)]
    cross_block = compute_group_cross_features(window_df, [fx_assets, equity_assets, commodity_assets])
    vec = np.concatenate([pair_block, pm_block, cross_block], axis=0)
    if vec.size < TOTAL_DIM:
        vec = np.pad(vec, (0, TOTAL_DIM - vec.size))
    return vec[:TOTAL_DIM]


if __name__ == "__main__":
    times = pd.date_range(end=pd.Timestamp.utcnow(), periods=200, freq="s")
    df = pd.DataFrame({"timestamp": times})
    df.set_index("timestamp", inplace=True)
    df["EURUSD=X"] = 1.1 + np.cumsum(np.random.normal(scale=0.0005, size=len(times)))
    df["^GSPC"] = 4200 + np.cumsum(np.random.normal(scale=1.5, size=len(times)))
    df["GC=F"] = 1900 + np.cumsum(np.random.normal(scale=0.05, size=len(times)))
    df["PM_EURUSD=X"] = np.clip(0.5 + np.cumsum(np.random.normal(scale=0.001, size=len(times))), 0.01, 0.99)
    v = build_4500_vector(df, ["EURUSD=X", "^GSPC", "GC=F"], polymarket_cols=["PM_EURUSD=X"])
    print(v.shape)

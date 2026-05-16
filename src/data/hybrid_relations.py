"""Compute hybrid correlation relations between asset groups using delta-kinetic splicing."""
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def compute_delta_kinetic(price_df: pd.DataFrame) -> pd.DataFrame:
    """Convert prices into standardized delta-kinetic returns."""
    returns = price_df.pct_change().fillna(0.0)
    return (returns - returns.mean()) / (returns.std() + 1e-9)


def _build_hybrid_series(
    dk_series: pd.Series,
    dk_other: pd.Series,
    lookback: int = 20,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    c_orig = dk_series.rolling(window=lookback).corr(dk_other).fillna(0.0)
    c_mirr = (-dk_series).rolling(window=lookback).corr(dk_other).fillna(0.0)
    mirror_better = c_mirr > c_orig
    hybrid = pd.Series(np.where(mirror_better, -dk_series, dk_series), index=dk_series.index)
    return hybrid, mirror_better, c_orig, c_mirr


def compute_pair_hybrid_metrics(
    dk_df: pd.DataFrame,
    asset_a: str,
    asset_b: str,
    lookback: int = 20,
) -> Dict[str, float]:
    """Compute hybrid relation metrics for one asset pair (A vs B)."""
    hybrid, mirror_better, c_orig, _ = _build_hybrid_series(dk_df[asset_a], dk_df[asset_b], lookback=lookback)
    c_hybrid = hybrid.rolling(window=lookback).corr(dk_df[asset_b]).fillna(0.0)
    base_sync = float(c_orig.mean())
    hybrid_sync = float(c_hybrid.mean())
    return {
        "asset_a": asset_a,
        "asset_b": asset_b,
        "base_sync": base_sync,
        "hybrid_sync": hybrid_sync,
        "gain": hybrid_sync - base_sync,
        "splice_pct": float(mirror_better.mean() * 100.0),
    }


def compute_pairwise_hybrid_metrics(
    price_df: pd.DataFrame,
    asset_list: List[str],
    lookback: int = 20,
) -> pd.DataFrame:
    """Compute hybrid metrics for all ordered asset pairs in the given list."""
    dk_df = compute_delta_kinetic(price_df[asset_list])
    rows = []
    for asset_a in asset_list:
        for asset_b in asset_list:
            if asset_a == asset_b:
                continue
            rows.append(compute_pair_hybrid_metrics(dk_df, asset_a, asset_b, lookback=lookback))
    return pd.DataFrame(rows)


def compute_group_hybrid_metrics(
    price_df: pd.DataFrame,
    groups: Dict[str, List[str]],
    lookback: int = 20,
    include_within_group: bool = True,
) -> pd.DataFrame:
    """Compute hybrid metrics between assets across named groups."""
    all_assets = [asset for group in groups.values() for asset in group]
    dk_df = compute_delta_kinetic(price_df[all_assets])
    rows = []
    for group_a, assets_a in groups.items():
        for group_b, assets_b in groups.items():
            for asset_a in assets_a:
                for asset_b in assets_b:
                    if asset_a == asset_b:
                        continue
                    if group_a == group_b and not include_within_group:
                        continue
                    rows.append(
                        {
                            "group_a": group_a,
                            "group_b": group_b,
                            **compute_pair_hybrid_metrics(dk_df, asset_a, asset_b, lookback=lookback),
                        }
                    )
    return pd.DataFrame(rows)


def extract_group_relation_features(
    price_df: pd.DataFrame,
    groups: Dict[str, List[str]],
    lookback: int = 20,
    top_n: int = 3,
) -> pd.DataFrame:
    """Build per-asset relation features summarizing group hybrid structure."""
    metrics = compute_group_hybrid_metrics(price_df, groups, lookback=lookback, include_within_group=True)
    features = []
    for asset in sorted({row["asset_a"] for _, row in metrics.iterrows()}):
        asset_rows = metrics[metrics["asset_a"] == asset].sort_values(by="gain", ascending=False)
        top_gains = asset_rows.head(top_n)["gain"].tolist()
        top_splice = asset_rows.head(top_n)["splice_pct"].tolist()
        avg_gain = float(asset_rows["gain"].mean()) if not asset_rows.empty else 0.0
        avg_splice = float(asset_rows["splice_pct"].mean()) if not asset_rows.empty else 0.0
        features.append(
            {
                "asset": asset,
                "top_gain_1": float(top_gains[0]) if len(top_gains) > 0 else 0.0,
                "top_gain_2": float(top_gains[1]) if len(top_gains) > 1 else 0.0,
                "top_gain_3": float(top_gains[2]) if len(top_gains) > 2 else 0.0,
                "top_splice_1": float(top_splice[0]) if len(top_splice) > 0 else 0.0,
                "avg_gain": avg_gain,
                "avg_splice_pct": avg_splice,
            }
        )
    return pd.DataFrame(features)

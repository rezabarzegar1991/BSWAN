import pandas as pd

from src.data.hybrid_relations import (
    compute_delta_kinetic,
    compute_group_hybrid_metrics,
    compute_pairwise_hybrid_metrics,
    extract_group_relation_features,
)


def test_compute_delta_kinetic_shapes_and_values():
    prices = pd.DataFrame(
        {
            "STK1": [100.0, 101.0, 102.0, 103.0],
            "STK2": [50.0, 49.0, 51.0, 52.0],
            "FX1": [1.1, 1.2, 1.15, 1.18],
        },
        index=pd.date_range("2025-01-01", periods=4),
    )
    dk = compute_delta_kinetic(prices)
    assert dk.shape == prices.shape
    assert not dk.isna().any().any()
    assert abs(dk.mean().max()) < 1e-6


def test_compute_pairwise_hybrid_metrics_runs():
    prices = pd.DataFrame(
        {
            "STK1": [10.0, 10.5, 10.3, 10.4, 10.6, 10.8],
            "STK2": [20.0, 20.1, 20.3, 20.6, 20.5, 20.7],
        },
        index=pd.date_range("2025-01-01", periods=6),
    )
    result = compute_pairwise_hybrid_metrics(prices, ["STK1", "STK2"], lookback=3)
    assert list(result.columns) == ["asset_a", "asset_b", "base_sync", "hybrid_sync", "gain", "splice_pct"]
    assert len(result) == 2
    assert result["splice_pct"].between(0, 100).all()


def test_compute_group_hybrid_metrics_and_feature_extraction():
    prices = pd.DataFrame(
        {
            "STK1": [10, 10.5, 10.3, 10.4, 10.6, 10.8],
            "STK2": [20, 20.1, 20.3, 20.6, 20.5, 20.7],
            "CMD1": [5, 5.1, 5.2, 5.15, 5.18, 5.2],
            "FX1": [1.0, 1.02, 1.01, 1.03, 1.04, 1.05],
        },
        index=pd.date_range("2025-01-01", periods=6),
    )
    groups = {
        "equities": ["STK1", "STK2"],
        "commodities": ["CMD1"],
        "fx": ["FX1"],
    }
    metrics = compute_group_hybrid_metrics(prices, groups, lookback=3)
    assert "group_a" in metrics.columns
    assert "group_b" in metrics.columns
    assert metrics.shape[0] > 0

    features = extract_group_relation_features(prices, groups, lookback=3, top_n=2)
    assert "asset" in features.columns
    assert "top_gain_1" in features.columns
    assert len(features) == 4

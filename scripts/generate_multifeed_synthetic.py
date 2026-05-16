"""Generate synthetic FX, equity, commodity, and Polymarket feed data."""
import argparse
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.data.polymarket import simulate_polymarket_signals


def generate_prices(start_time, seconds, asset_bases, vol_scales):
    rng = np.random.default_rng(42)
    times = [start_time + timedelta(seconds=i) for i in range(seconds)]
    prices = {asset: [base] for asset, base in asset_bases.items()}
    for i in range(1, seconds):
        for asset, scale in vol_scales.items():
            prev = prices[asset][-1]
            prices[asset].append(prev * (1.0 + rng.normal(loc=0.0, scale=scale)))
    rows = []
    for idx, t in enumerate(times):
        row = {"timestamp": t}
        for asset in asset_bases:
            row[asset] = float(prices[asset][idx])
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=3600, help="Number of seconds to simulate")
    parser.add_argument("--out", type=str, default="data/multifeed_synthetic.csv")
    args = parser.parse_args()

    asset_bases = {
        "EURUSD": 1.10,
        "EURJPY": 140.0,
        "EURGBP": 0.88,
        "USDJPY": 132.0,
        "DAX": 16000.0,
        "FTSE": 7600.0,
        "SP500": 4700.0,
        "N225": 39500.0,
        "XAUUSD": 1900.0,
        "BRENT": 85.0,
        "WTI": 80.0,
    }
    vol_scales = {
        "EURUSD": 0.0003,
        "EURJPY": 0.0004,
        "EURGBP": 0.00035,
        "USDJPY": 0.00035,
        "DAX": 0.0008,
        "FTSE": 0.0007,
        "SP500": 0.0006,
        "N225": 0.0009,
        "XAUUSD": 0.0005,
        "BRENT": 0.001,
        "WTI": 0.0012,
    }
    feed_df = generate_prices(datetime.utcnow(), args.seconds, asset_bases, vol_scales)
    pm_df = simulate_polymarket_signals(datetime.utcnow(), args.seconds, ["EURUSD_UP", "OIL_UP", "GOLD_RISE"])
    merged = pd.merge_asof(
        feed_df.sort_values("timestamp"),
        pm_df.sort_values("timestamp"),
        on="timestamp",
        direction="backward",
        tolerance=pd.Timedelta("1s"),
    )
    merged.to_csv(args.out, index=False)
    print(f"Wrote {len(merged)} rows to {args.out}")


if __name__ == "__main__":
    main()

"""Generate synthetic 1-second resolution multi-asset price data for testing.
"""
import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def generate_prices(start_time, seconds, assets):
    rng = np.random.default_rng(42)
    times = [start_time + timedelta(seconds=i) for i in range(seconds)]
    rows = []
    # initialize base prices
    base = {a: 1.0 + i * 0.1 for i, a in enumerate(assets)}
    for t in times:
        for a in assets:
            # random walk step
            step = rng.normal(loc=0.0, scale=0.0005)
            base[a] = base[a] * (1 + step)
        row = {"timestamp": t}
        for a in assets:
            row[a] = base[a]
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=int, default=36000, help="Number of seconds to simulate")
    p.add_argument("--out", type=str, default="data/synthetic_prices.csv")
    args = p.parse_args()
    assets = ["EURUSD", "EURJPY", "EURGBP", "XAUUSD", "BRENT"]
    start = datetime.utcnow()
    df = generate_prices(start, args.seconds, assets)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()

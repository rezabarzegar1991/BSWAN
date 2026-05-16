"""Fetch real market data and train a model on it."""
import argparse
import subprocess
from pathlib import Path

import pandas as pd

from src.data.polymarket import fetch_polymarket_history
from src.data.real_feeds import build_real_multifeed


def main():
    parser = argparse.ArgumentParser(description="Fetch real market data and train a model.")
    parser.add_argument("--out", type=str, default="data/real_multifeed.csv", help="Output CSV path for fetched data")
    parser.add_argument("--period", type=str, default="2d", help="History period for yfinance")
    parser.add_argument("--interval", type=str, default="1m", help="Data interval for yfinance")
    parser.add_argument("--epochs", type=int, default=1, help="Training epochs")
    parser.add_argument("--max-rows", type=int, default=2000, help="Maximum rows to use for training")
    parser.add_argument("--label-symbol", type=str, default="EURUSD=X", help="Label asset symbol for direction prediction")
    parser.add_argument("--fx", type=str, default="EURUSD=X,EURJPY=X,EURGBP=X,USDJPY=X,GBPUSD=X", help="Comma-separated FX tickers")
    parser.add_argument("--equities", type=str, default="^GDAXI,^FTSE,^GSPC,^N225", help="Comma-separated equity tickers")
    parser.add_argument("--commodities", type=str, default="GC=F,CL=F,SI=F", help="Comma-separated commodity tickers")
    parser.add_argument("--polymarket-markets", type=str, default="", help="Comma-separated Polymarket market IDs to fetch historic midpoint prices for")
    parser.add_argument("--polymarket-interval", type=str, default="1m", help="Polymarket history interval")
    parser.add_argument("--polymarket-fidelity", type=int, default=1, help="Polymarket history fidelity in minutes")
    args = parser.parse_args()

    fx_symbols = [s.strip() for s in args.fx.split(",") if s.strip()]
    equity_symbols = [s.strip() for s in args.equities.split(",") if s.strip()]
    commodity_symbols = [s.strip() for s in args.commodities.split(",") if s.strip()]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = build_real_multifeed(
        fx_symbols=fx_symbols,
        equity_symbols=equity_symbols,
        commodity_symbols=commodity_symbols,
        period=args.period,
        interval=args.interval,
    )

    polymarket_markets = [s.strip() for s in args.polymarket_markets.split(",") if s.strip()]
    if polymarket_markets:
        start_ts = int(df["timestamp"].min().timestamp())
        end_ts = int(df["timestamp"].max().timestamp())
        pm_df = fetch_polymarket_history(
            market_ids=polymarket_markets,
            start_ts=start_ts,
            end_ts=end_ts,
            interval=args.polymarket_interval,
            fidelity=args.polymarket_fidelity,
        )
        if pm_df is not None and not pm_df.empty:
            df = pd.merge_asof(
                df.sort_values("timestamp"),
                pm_df.sort_values("timestamp"),
                on="timestamp",
                direction="backward",
                tolerance=pd.Timedelta(args.interval),
            )

    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")

    subprocess.run(
        [
            "python3",
            "training/train.py",
            "--data",
            str(out_path),
            "--epochs",
            str(args.epochs),
            "--max-rows",
            str(args.max_rows),
            "--label-symbol",
            args.label_symbol,
        ],
        cwd=Path(__file__).resolve().parent.parent,
        check=True,
    )


if __name__ == "__main__":
    main()

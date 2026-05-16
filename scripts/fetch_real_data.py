"""Fetch live market data from public sources and save as CSV."""
import argparse
from pathlib import Path

import pandas as pd
import logging

from src.data.real_feeds import build_real_multifeed
from src.data.polymarket import fetch_polymarket_history
_LOGGER = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Fetch live market data using yfinance and optional Polymarket signals.")
    parser.add_argument("--out", type=str, default="data/real_multifeed.csv", help="Output CSV path")
    parser.add_argument("--period", type=str, default="7d", help="History period for yfinance")
    parser.add_argument("--interval", type=str, default="1m", help="Data interval for yfinance")
    parser.add_argument(
        "--fx",
        type=str,
        default="EURUSD=X,EURJPY=X,EURGBP=X,USDJPY=X,GBPUSD=X",
        help="Comma-separated FX tickers for yfinance",
    )
    parser.add_argument(
        "--equities",
        type=str,
        default="^GDAXI,^FTSE,^GSPC,^N225",
        help="Comma-separated equity tickers for yfinance",
    )
    parser.add_argument(
        "--commodities",
        type=str,
        default="GC=F,CL=F,SI=F",
        help="Comma-separated commodity tickers for yfinance",
    )
    parser.add_argument(
        "--polymarket-markets",
        type=str,
        default="",
        help="Comma-separated Polymarket market IDs to fetch historic midpoint prices for",
    )
    parser.add_argument("--polymarket-interval", type=str, default="1m", help="Polymarket history interval")
    parser.add_argument("--polymarket-fidelity", type=int, default=1, help="Polymarket history fidelity in minutes")
    args = parser.parse_args()

    fx_symbols = [s.strip() for s in args.fx.split(",") if s.strip()]
    equity_symbols = [s.strip() for s in args.equities.split(",") if s.strip()]
    commodity_symbols = [s.strip() for s in args.commodities.split(",") if s.strip()]
    polymarket_markets = [s.strip() for s in args.polymarket_markets.split(",") if s.strip()]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = build_real_multifeed(
        fx_symbols=fx_symbols,
        equity_symbols=equity_symbols,
        commodity_symbols=commodity_symbols,
        period=args.period,
        interval=args.interval,
    )

    if polymarket_markets:
        start_ts = int(pd.to_datetime(df["timestamp"].min()).timestamp())
        end_ts = int(pd.to_datetime(df["timestamp"].max()).timestamp())
        try:
            pm_df = fetch_polymarket_history(
                market_ids=polymarket_markets,
                start_ts=start_ts,
                end_ts=end_ts,
                interval=args.polymarket_interval,
                fidelity=args.polymarket_fidelity,
            )
        except Exception as exc:  # defensive - fetch_polymarket_history should return empty on errors
            _LOGGER.warning("Polymarket history fetch raised error: %s", exc)
            pm_df = pd.DataFrame()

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


if __name__ == "__main__":
    main()

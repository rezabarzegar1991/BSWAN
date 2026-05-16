# BSWAN

A research prototype for FX forecasting using multi-asset real market data and Polymarket-style signals.

## Install

```bash
python3 -m pip install -r requirements.txt
```

## Fetch real market data

The repository includes a live data fetcher for FX, equities, and commodities via Yahoo Finance.

```bash
PYTHONPATH=/workspaces/BSWAN python3 scripts/fetch_real_data.py --out data/real_multifeed.csv --period 1d --interval 1m --polymarket-markets EURUSD_UP,GBPUSD_UP
```

Default symbols include:
- FX: `EURUSD=X`, `EURJPY=X`, `EURGBP=X`, `USDJPY=X`, `GBPUSD=X`
- Equities: `^GDAXI`, `^FTSE`, `^GSPC`, `^N225`
- Commodities: `GC=F`, `CL=F`, `SI=F`

## Train

```bash
PYTHONPATH=/workspaces/BSWAN python3 training/train.py --data data/real_multifeed.csv --epochs 1 --max-rows 2000
```

## Notes

- Polymarket signal integration uses the official `py-clob-client-v2` SDK when available, with an HTTP fallback for batch history and midpoints.
- The feature builder constructs a 4500-dimensional vector from asset price windows and optional Polymarket columns.

## Polymarket SDK integration plan

1. Prefer official `py-clob-client-v2` SDK calls for history and midpoint endpoints.
2. Use `fetch_polymarket_history(...)` for time-aligned market price history and `fetch_polymarket_midpoints(...)` for live token midpoints.
3. Maintain defensive fallback to raw HTTP endpoints when the SDK is unavailable or requests fail.
4. Keep all signal merges strictly aligned on observed timestamps to avoid look-ahead bias.
5. Extend the SDK path later with authenticated orderbook/market info if higher-fidelity Polymarket state is needed.

## Fetch and train

```bash
PYTHONPATH=/workspaces/BSWAN python3 scripts/fetch_and_train_real.py --out data/real_multifeed.csv --period 2d --interval 1m --epochs 1 --label-symbol EURUSD=X --polymarket-markets EURUSD_UP,GBPUSD_UP
```

## Visualize fetched data

Once the CSV is fetched, inspect the price series and Polymarket signals:

```bash
PYTHONPATH=/workspaces/BSWAN python3 scripts/visualize_real_data.py --data data/real_multifeed.csv --asset EURUSD=X --pm PM_EURUSD=X --show
```

This saves a PNG in the `data/` folder and optionally shows the plot interactively.

This script fetches the live dataset, optionally merges Polymarket market history, and immediately runs the training pipeline on it.

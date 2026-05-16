"""Load a fetched real dataset and visualize prices + Polymarket signals."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Visualize real market and Polymarket data from a CSV.")
    parser.add_argument("--data", type=str, default="data/real_multifeed.csv", help="Path to the multifeed CSV")
    parser.add_argument("--asset", type=str, default="EURUSD=X", help="Primary asset to plot")
    parser.add_argument("--pm", type=str, default="", help="Comma-separated Polymarket columns to plot")
    parser.add_argument("--start", type=str, default=None, help="Start timestamp filter")
    parser.add_argument("--end", type=str, default=None, help="End timestamp filter")
    parser.add_argument("--show", action="store_true", help="Show the plot interactively")
    args = parser.parse_args()

    path = Path(args.data)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    df = pd.read_csv(path, parse_dates=["timestamp"]).sort_values("timestamp")
    if args.start:
        df = df[df["timestamp"] >= pd.to_datetime(args.start)]
    if args.end:
        df = df[df["timestamp"] <= pd.to_datetime(args.end)]

    if args.asset not in df.columns:
        raise ValueError(f"Asset {args.asset} not found in dataset columns")

    pm_cols = [c.strip() for c in args.pm.split(",") if c.strip()]
    pm_cols = [c for c in pm_cols if c in df.columns]

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(df["timestamp"], df[args.asset], label=args.asset, color="tab:red", linewidth=2)
    ax.set_title(f"Market data visualization: {args.asset}")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Price")

    if pm_cols:
        ax2 = ax.twinx()
        for col in pm_cols:
            ax2.plot(df["timestamp"], df[col], label=col, linewidth=1.5, alpha=0.8)
        ax2.set_ylabel("Polymarket probability")
        ax2.legend(loc="upper right")

    labels = [args.asset] + pm_cols
    ax.legend(labels=labels, loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    out_path = path.parent / f"visualize_{path.stem}.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved visualization to {out_path}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()

"""Train a simple model on synthetic data using the feature builder."""
import os
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader

from src.features.feature_builder import build_4500_vector
from src.models.model import SimpleMLP, PatchTransformer, BookSequenceTransformer


class FXDataset(Dataset):
    def __init__(self, df, assets, polymarket_cols=None, window_size=120, horizon=10, label_symbol="EURUSD"):
        self.df = df.copy()
        self.assets = assets
        self.polymarket_cols = polymarket_cols or []
        self.window_size = window_size
        self.horizon = horizon
        self.label_symbol = label_symbol

        if "timestamp" in self.df.columns:
            self.df = self.df.set_index("timestamp")

    def __len__(self):
        return len(self.df) - self.window_size - self.horizon

    def __getitem__(self, idx):
        start = idx
        end = idx + self.window_size
        window = self.df.iloc[start:end]
        vec = build_4500_vector(window, self.assets, self.polymarket_cols)
        cur = self.df.iloc[end][self.label_symbol]
        future = self.df.iloc[end + self.horizon][self.label_symbol]
        label = 1 if future > cur else 0
        return torch.from_numpy(vec).float(), torch.tensor(label, dtype=torch.long)


class BookSequenceDataset(Dataset):
    def __init__(self, df, assets, polymarket_cols=None, window_size=120, sequence_len=8, horizon=10, label_symbol="EURUSD"):
        self.df = df.copy()
        self.assets = assets
        self.polymarket_cols = polymarket_cols or []
        self.window_size = window_size
        self.sequence_len = sequence_len
        self.horizon = horizon
        self.label_symbol = label_symbol

        if "timestamp" in self.df.columns:
            self.df = self.df.set_index("timestamp")

    def __len__(self):
        return len(self.df) - (self.window_size + self.sequence_len - 1) - self.horizon

    def __getitem__(self, idx):
        books = []
        for j in range(self.sequence_len):
            start = idx + j
            end = start + self.window_size
            window = self.df.iloc[start:end]
            books.append(build_4500_vector(window, self.assets, self.polymarket_cols))
        x = torch.from_numpy(np.stack(books, axis=0)).float()
        last_end = idx + self.window_size + self.sequence_len - 2
        cur = float(self.df.iloc[last_end][self.label_symbol])
        future = float(self.df.iloc[last_end + self.horizon][self.label_symbol])
        label = 1 if future > cur else 0
        return x, torch.tensor(label, dtype=torch.long)


def train(args):
    df = pd.read_csv(args.data, parse_dates=["timestamp"])[: args.max_rows]
    df = df.dropna(axis=1, how="all")
    polymarket_cols = [c for c in df.columns if c.startswith("PM_")]
    assets = [
        c
        for c in df.columns
        if c != "timestamp" and c not in polymarket_cols and pd.api.types.is_numeric_dtype(df[c])
    ]
    if args.label_symbol not in assets:
        raise ValueError(f"Label symbol {args.label_symbol} not found in dataset assets: {assets}")
    if args.model_type == "bookseq":
        ds = BookSequenceDataset(
            df,
            assets,
            polymarket_cols=polymarket_cols,
            window_size=args.window_size,
            sequence_len=args.sequence_len,
            horizon=args.horizon,
            label_symbol=args.label_symbol,
        )
    else:
        ds = FXDataset(
            df,
            assets,
            polymarket_cols=polymarket_cols,
            window_size=args.window_size,
            horizon=args.horizon,
            label_symbol=args.label_symbol,
        )
    train_idx, val_idx = train_test_split(range(len(ds)), test_size=0.2, random_state=42)

    def subset_loader(idxs):
        subset = torch.utils.data.Subset(ds, idxs)
        return DataLoader(subset, batch_size=32, shuffle=True)

    train_loader = subset_loader(train_idx)
    val_loader = subset_loader(val_idx)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.model_type == "simplemlp":
        model = SimpleMLP(input_dim=4500).to(device)
    elif args.model_type == "bookseq":
        model = BookSequenceTransformer(input_dim=4500, num_patches=50, dim=128, nhead=4, num_layers=2, seq_len=args.sequence_len).to(device)
    else:
        model = PatchTransformer(input_dim=4500, num_patches=50, dim=128, nhead=4, num_layers=2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()

    for epoch in range(args.epochs):
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += loss.item() * x.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += x.size(0)
        train_acc = correct / total if total else 0.0
        val_acc = evaluate(model, val_loader, device)
        print(f"Epoch {epoch+1} loss={loss_sum/total:.4f} train_acc={train_acc:.4f} val_acc={val_acc:.4f}")


def evaluate(model, loader, device):
    model.eval()
    total, correct = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += x.size(0)
    return correct / total if total else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, default="data/real_multifeed.csv")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-rows", type=int, default=20000)
    p.add_argument("--window-size", type=int, default=120)
    p.add_argument("--sequence-len", type=int, default=8, help="Number of historical book vectors in the sequence")
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--label-symbol", type=str, default="EURUSD=X")
    p.add_argument("--model-type", type=str, default="transformer", choices=["transformer", "simplemlp", "bookseq"], help="Model architecture to use")
    args = p.parse_args()
    args.window_size = args.window_size
    args.sequence_len = args.sequence_len
    args.horizon = args.horizon
    args.label_symbol = args.label_symbol
    train(args)


if __name__ == "__main__":
    main()

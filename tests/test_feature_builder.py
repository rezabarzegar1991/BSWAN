import pandas as pd
import numpy as np
from src.features.feature_builder import build_4500_vector


def test_vector_length():
    times = pd.date_range(end=pd.Timestamp.utcnow(), periods=200, freq="s")
    df = pd.DataFrame({"timestamp": times})
    df["EURUSD=X"] = 1.1 + np.cumsum(np.random.normal(scale=0.0005, size=len(times)))
    df["USDJPY=X"] = 140.0 + np.cumsum(np.random.normal(scale=0.01, size=len(times)))
    df["^GSPC"] = 4200 + np.cumsum(np.random.normal(scale=1.5, size=len(times)))
    df["GC=F"] = 1900 + np.cumsum(np.random.normal(scale=0.05, size=len(times)))
    df["PM_EURUSD=X"] = np.clip(0.5 + np.cumsum(np.random.normal(scale=0.001, size=len(times))), 0.01, 0.99)
    df.set_index("timestamp", inplace=True)
    vec = build_4500_vector(
        df,
        ["EURUSD=X", "USDJPY=X", "^GSPC", "GC=F"],
        polymarket_cols=["PM_EURUSD=X"],
    )
    assert vec.shape[0] == 4500


if __name__ == "__main__":
    test_vector_length()
    print("OK")

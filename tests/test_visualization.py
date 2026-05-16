import os
import subprocess
import tempfile
from pathlib import Path

import pandas as pd


def test_visualize_real_data_creates_png():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        csv_path = tmp_path / "real_multifeed.csv"
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range(start="2026-05-01T00:00:00Z", periods=10, freq="H"),
                "EURUSD=X": [1.05 + 0.001 * i for i in range(10)],
                "PM_EURUSD=X": [0.5 + 0.01 * ((-1) ** i) for i in range(10)],
            }
        )
        df.to_csv(csv_path, index=False)

        env = os.environ.copy()
        env["PYTHONPATH"] = os.getcwd()
        env["MPLBACKEND"] = "Agg"

        output = subprocess.run(
            [
                "python3",
                "scripts/visualize_real_data.py",
                "--data",
                str(csv_path),
                "--asset",
                "EURUSD=X",
                "--pm",
                "PM_EURUSD=X",
            ],
            cwd=os.getcwd(),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )

        png_path = tmp_path / "visualize_real_multifeed.png"
        assert png_path.exists(), f"Expected PNG output at {png_path}; stdout={output.stdout} stderr={output.stderr}"
        assert png_path.stat().st_size > 0

import unittest
from unittest.mock import patch

import pandas as pd

from src.data.polymarket import fetch_polymarket_history, fetch_polymarket_midpoints


class FakeResponse:
    def __init__(self, json_data):
        self._json = json_data

    def raise_for_status(self):
        return None

    def json(self):
        return self._json


class FakeClient:
    def __init__(self, data):
        self.data = data

    def get_prices_history(self, params):
        return self.data


class TestPolymarketHistory(unittest.TestCase):
    def test_sdk_history_returns_dataframe(self):
        data = {"history": [{"t": 1680000000, "p": 0.55}]}
        with patch("src.data.polymarket._build_polymarket_client", return_value=FakeClient(data)):
            df = fetch_polymarket_history(["EURUSD_UP"], 1680000000, 1680000600)

        self.assertEqual(df.shape[0], 1)
        self.assertIn("PM_EURUSD_UP", df.columns)
        self.assertAlmostEqual(df.iloc[0]["PM_EURUSD_UP"], 0.55)

    def test_http_fallback_returns_dataframe(self):
        with patch("src.data.polymarket._build_polymarket_client", return_value=None):
            fake_resp = FakeResponse({"history": {"EURUSD_UP": [{"t": 1680000000, "p": 0.55}]}})
            with patch("src.data.polymarket.requests.post", return_value=fake_resp):
                df = fetch_polymarket_history(["EURUSD_UP"], 1680000000, 1680000600)

        self.assertEqual(df.shape[0], 1)
        self.assertIn("PM_EURUSD_UP", df.columns)
        self.assertAlmostEqual(df.iloc[0]["PM_EURUSD_UP"], 0.55)

    def test_midpoints_sdk_preferred(self):
        fake_reply = {"midpoints": [{"token_id": "EURUSD_UP", "price": 0.53}]}
        class FakeMidpointClient:
            def get_midpoints(self, params):
                return fake_reply

        with patch("src.data.polymarket._build_polymarket_client", return_value=FakeMidpointClient()):
            result = fetch_polymarket_midpoints(["EURUSD_UP"])

        self.assertEqual(result, fake_reply)

    def test_empty_market_ids_returns_empty_dataframe(self):
        df = fetch_polymarket_history([], 1680000000, 1680000600)
        self.assertTrue(df.empty)


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np
import pandas as pd

from src.forecasting import compare_forecasts, feature_frame, forecast_next_days


class ForecastingTests(unittest.TestCase):
    def test_rolling_features_only_use_prior_observations(self) -> None:
        index = pd.date_range("2020-01-01", periods=40, freq="D")
        series = pd.Series(np.arange(1, 41, dtype=float), index=index)

        features = feature_frame(series)
        target_date = index[7]

        self.assertEqual(features.loc[target_date, "lag_1"], 7.0)
        self.assertEqual(features.loc[target_date, "rolling_mean_7"], 4.0)

    def test_backtest_and_recursive_outlook_return_expected_shapes(self) -> None:
        index = pd.date_range("2020-01-01", periods=120, freq="D")
        values = 100 + np.arange(120) * 0.2 + 10 * np.sin(
            2 * np.pi * index.dayofweek.to_numpy() / 7
        )
        series = pd.Series(values, index=index)

        metrics, holdout, model = compare_forecasts(series)
        future = forecast_next_days(model, series, horizon=30)

        self.assertEqual(len(metrics), 2)
        self.assertGreaterEqual(len(holdout), 14)
        self.assertEqual(len(future), 30)
        self.assertTrue((future["forecast"] >= 0).all())

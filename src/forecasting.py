from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


FEATURE_COLUMNS = (
    "lag_1",
    "lag_7",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
    "weekday_sin",
    "weekday_cos",
    "annual_sin",
    "annual_cos",
)


def build_daily_sales_series(sales: pd.DataFrame) -> pd.Series:
    eligible = (
        (sales["transaction_type"] == "Sale")
        & sales["quantity"].gt(0)
        & sales["unit_price"].gt(0)
    )
    if not eligible.any():
        raise ValueError("No positive sale lines are available in this filter slice.")

    positive_revenue = sales["revenue"].where(eligible, 0.0)
    daily = positive_revenue.groupby(sales["date"], observed=True).sum().sort_index()
    calendar = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    return daily.reindex(calendar, fill_value=0.0).astype(float)


def feature_frame(series: pd.Series) -> pd.DataFrame:
    index = pd.DatetimeIndex(series.index)
    day_of_year = index.dayofyear.to_numpy()
    weekday = index.dayofweek.to_numpy()
    prior_values = series.shift(1)
    features = pd.DataFrame(
        {
            "lag_1": series.shift(1),
            "lag_7": series.shift(7),
            "lag_28": series.shift(28),
            "rolling_mean_7": prior_values.rolling(7, min_periods=7).mean(),
            "rolling_mean_28": prior_values.rolling(28, min_periods=28).mean(),
            "weekday_sin": np.sin(2 * np.pi * weekday / 7),
            "weekday_cos": np.cos(2 * np.pi * weekday / 7),
            "annual_sin": np.sin(2 * np.pi * (day_of_year - 1) / 365.25),
            "annual_cos": np.cos(2 * np.pi * (day_of_year - 1) / 365.25),
        },
        index=index,
    )
    return features.loc[:, list(FEATURE_COLUMNS)]


def _metric_values(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    errors = predicted - actual
    absolute_errors = np.abs(errors)
    nonzero = actual != 0
    mape = (
        float(np.mean(absolute_errors[nonzero] / np.abs(actual[nonzero])) * 100)
        if nonzero.any()
        else float("nan")
    )
    denominator = np.abs(actual) + np.abs(predicted)
    smape_values = np.divide(
        2 * absolute_errors,
        denominator,
        out=np.zeros_like(absolute_errors, dtype=float),
        where=denominator != 0,
    )
    return {
        "MAE": float(np.mean(absolute_errors)),
        "RMSE": float(np.sqrt(np.mean(np.square(errors)))),
        "MAPE (non-zero actuals, %)": mape,
        "sMAPE (%)": float(np.mean(smape_values) * 100),
    }


def compare_forecasts(
    series: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, object]:
    if len(series) < 70:
        raise ValueError(
            "At least 70 calendar days are required for a lag-based holdout. "
            "Widen the date range or remove the product search."
        )

    features = feature_frame(series)
    test_size = min(28, max(14, int(round(len(series) * 0.2))))
    split_position = len(series) - test_size
    train_mask = features.notna().all(axis=1)
    train_mask.iloc[split_position:] = False
    test_mask = features.notna().all(axis=1)
    test_mask.iloc[:split_position] = False

    if int(train_mask.sum()) < 40 or int(test_mask.sum()) < 14:
        raise ValueError(
            "There is not enough usable history after feature engineering. "
            "Widen the date range or choose a broader product slice."
        )

    training_features = features.loc[train_mask]
    training_target = series.loc[train_mask]
    test_features = features.loc[test_mask]
    actual = series.loc[test_mask]

    design = sm.add_constant(training_features, has_constant="add")
    model = sm.OLS(training_target, design).fit()
    predicted_ols = np.maximum(
        0.0,
        model.predict(sm.add_constant(test_features, has_constant="add")).to_numpy(),
    )
    predicted_seasonal = series.shift(7).loc[test_mask].to_numpy(dtype=float)

    evaluation = pd.DataFrame(
        {
            "date": actual.index,
            "Actual": actual.to_numpy(dtype=float),
            "Seasonal naive": predicted_seasonal,
            "Lag-feature OLS": predicted_ols,
        }
    )
    rows = []
    for name, prediction in (
        ("Seasonal naive (lag 7)", predicted_seasonal),
        ("Lag-feature OLS", predicted_ols),
    ):
        rows.append({"Model": name, **_metric_values(actual.to_numpy(), prediction)})
    metrics = pd.DataFrame(rows)
    return metrics, evaluation, model


def _features_for_next_day(history: pd.Series, target_date: pd.Timestamp) -> pd.DataFrame:
    if len(history) < 28:
        raise ValueError("At least 28 daily observations are needed for forecasting.")
    values = history.to_numpy(dtype=float)
    weekday = target_date.dayofweek
    day_of_year = target_date.dayofyear
    row = {
        "lag_1": values[-1],
        "lag_7": values[-7],
        "lag_28": values[-28],
        "rolling_mean_7": float(np.mean(values[-7:])),
        "rolling_mean_28": float(np.mean(values[-28:])),
        "weekday_sin": np.sin(2 * np.pi * weekday / 7),
        "weekday_cos": np.cos(2 * np.pi * weekday / 7),
        "annual_sin": np.sin(2 * np.pi * (day_of_year - 1) / 365.25),
        "annual_cos": np.cos(2 * np.pi * (day_of_year - 1) / 365.25),
    }
    return pd.DataFrame([row], index=[target_date]).loc[:, list(FEATURE_COLUMNS)]


def forecast_next_days(
    fitted_model: object,
    history: pd.Series,
    horizon: int = 30,
) -> pd.DataFrame:
    extended = history.astype(float).copy()
    predictions: list[float] = []
    future_dates = pd.date_range(
        history.index.max() + pd.Timedelta(days=1), periods=horizon, freq="D"
    )
    for target_date in future_dates:
        feature_row = _features_for_next_day(extended, target_date)
        design = sm.add_constant(feature_row, has_constant="add")
        prediction = float(fitted_model.predict(design).iloc[0])
        prediction = max(0.0, prediction)
        predictions.append(prediction)
        extended.loc[target_date] = prediction

    return pd.DataFrame({"forecast": predictions}, index=future_dates)

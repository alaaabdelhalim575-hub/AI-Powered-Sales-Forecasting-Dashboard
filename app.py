from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data import read_uci_workbook
from src.forecasting import (
    build_daily_sales_series,
    compare_forecasts,
    forecast_next_days,
)
from scripts.fetch_data import fetch_workbook


ROOT = Path(__file__).resolve().parent
WORKBOOK_PATH = ROOT / "data" / "raw" / "online_retail_II.xlsx"
PALETTE = {
    "navy": "#17324D",
    "blue": "#2878A5",
    "teal": "#28A99A",
    "gold": "#D99A36",
    "red": "#C45B5B",
    "muted": "#66788A",
}

st.set_page_config(
    page_title="Retail Signal | Executive BI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner="Loading and validating the UCI workbook...")
def load_transactions(workbook_path: str, modified_ns: int) -> pd.DataFrame:
    return read_uci_workbook(Path(workbook_path))


def filter_transactions(
    transactions: pd.DataFrame,
    start_date: date,
    end_date: date,
    countries: list[str],
    transaction_types: list[str],
    product_query: str,
) -> pd.DataFrame:
    mask = transactions["date"].between(
        pd.Timestamp(start_date), pd.Timestamp(end_date)
    )
    mask &= transactions["country"].isin(countries)
    mask &= transactions["transaction_type"].isin(transaction_types)

    query = product_query.strip()
    if query:
        product_match = transactions["description"].str.contains(
            re.escape(query), case=False, na=False, regex=True
        )
        code_match = transactions["stock_code"].str.contains(
            re.escape(query), case=False, na=False, regex=True
        )
        mask &= product_match | code_match

    if bool(mask.all()):
        return transactions
    return transactions.loc[mask]


def summarize_transactions(frame: pd.DataFrame) -> dict[str, float]:
    return {
        "revenue": float(frame["revenue"].sum()),
        "invoices": float(frame["invoice"].nunique()),
        "units": float(frame["quantity"].sum()),
        "lines": float(len(frame)),
    }


def metric_delta(current: float, previous: float) -> tuple[str, str]:
    if np.isclose(current, previous):
        return "0.0% vs prior period", "off"
    if np.isclose(previous, 0.0):
        return "n/a (prior period was zero)", "off"
    change_pct = (current - previous) / abs(previous) * 100
    return f"{change_pct:+.1f}% vs prior period", "normal"


def format_currency(value: float) -> str:
    return f"£{value:,.0f}"


def daily_revenue(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby("date", as_index=True)["revenue"].sum().sort_index()
    if grouped.empty:
        return pd.DataFrame(columns=["date", "revenue", "rolling_7d"])
    calendar = pd.date_range(grouped.index.min(), grouped.index.max(), freq="D")
    grouped = grouped.reindex(calendar, fill_value=0.0)
    result = grouped.rename_axis("date").rename("revenue").reset_index()
    result["rolling_7d"] = result["revenue"].rolling(7, min_periods=1).mean()
    return result


def selected_countries_from_event(event: object) -> list[str]:
    selection = getattr(event, "selection", {})
    points = selection.get("points", []) if hasattr(selection, "get") else []
    selected: list[str] = []
    for point in points:
        custom_data = point.get("customdata") if hasattr(point, "get") else None
        if isinstance(custom_data, (list, tuple, np.ndarray)) and len(custom_data):
            selected.append(str(custom_data[0]))
        elif isinstance(custom_data, str):
            selected.append(custom_data)
    return list(dict.fromkeys(selected))


def render_insights(frame: pd.DataFrame) -> None:
    sale_mask = frame["transaction_type"].eq("Sale")
    if not sale_mask.any():
        st.info(
            "The active slice contains no positive sale lines. Select sales or all "
            "transactions to see demand and product recommendations."
        )
        return

    sale_revenue = frame["revenue"].where(sale_mask, 0.0)
    product_revenue = sale_revenue.groupby(
        [frame["stock_code"], frame["description"]], observed=True
    ).sum()
    top_product_code, top_product_description = product_revenue.idxmax()
    top_country = sale_revenue.groupby(frame["country"], observed=True).sum().sort_values(
        ascending=False
    )
    total_sales = float(sale_revenue.sum())
    leading_market = str(top_country.index[0])
    market_share = float(top_country.iloc[0] / total_sales) if total_sales else 0.0
    cancellation_rate = float(frame["is_cancellation"].mean()) if len(frame) else 0.0

    last_day = frame["date"].max()
    daily = frame.groupby("date")["revenue"].sum()
    last_week = float(
        daily.reindex(pd.date_range(last_day - pd.Timedelta(days=6), last_day), fill_value=0).sum()
    )
    prior_week = float(
        daily.reindex(
            pd.date_range(last_day - pd.Timedelta(days=13), last_day - pd.Timedelta(days=7)),
            fill_value=0,
        ).sum()
    )
    if np.isclose(prior_week, 0.0):
        trend_text = "The prior seven-day net revenue baseline is zero, so a percentage trend is unavailable."
    else:
        trend_change = (last_week - prior_week) / abs(prior_week) * 100
        trend_text = (
            f"Net revenue over the latest seven days is {trend_change:+.1f}% versus the "
            "previous seven days in the selected slice."
        )

    st.info(
        f"{trend_text} **{leading_market}** is the leading market "
        f"({market_share:.1%} of positive-line revenue). The highest-revenue product "
        f"in this slice is **{top_product_description}** ({top_product_code})."
    )

    st.markdown("#### Suggested actions from this filtered view")
    st.markdown(
        f"1. **Review product availability:** use **{top_product_code}** as a "
        "candidate for a stock-cover check; inventory on hand is not included here."
    )
    st.markdown(
        f"2. **Prioritize market operations review:** **{leading_market}** generates "
        f"{market_share:.1%} of positive-line revenue in this slice; compare service "
        "levels and delivery capacity before reallocating resources."
    )
    st.markdown(
        f"3. **Investigate transaction reversals:** {cancellation_rate:.1%} of visible "
        "lines are marked as returns/cancellations. Review the underlying invoices "
        "and product descriptions before taking action."
    )


def render_forecast(frame: pd.DataFrame) -> None:
    st.subheader("Demand outlook and scenario")
    st.caption(
        "Forecast target: daily revenue from positive sale lines. The holdout is "
        "chronological and evaluated one day ahead using prior observations."
    )
    if not frame["transaction_type"].eq("Sale").any():
        st.info("Select a slice containing sales to calculate a demand outlook.")
        return

    try:
        series = build_daily_sales_series(frame)
        metrics, holdout, fitted_model = compare_forecasts(series)
    except ValueError as exc:
        st.info(str(exc))
        return

    st.dataframe(metrics, hide_index=True, width="stretch")
    st.caption(
        "MAPE excludes zero-actual days; sMAPE is zero-safe. Lag and rolling "
        "features use prior days only. The feature model is ordinary least squares."
    )

    future = forecast_next_days(fitted_model, series, horizon=30)
    uplift = st.slider(
        "What-if daily revenue uplift (assumption, not a causal estimate)",
        min_value=0,
        max_value=50,
        value=10,
        step=5,
        format="%d%%",
    )
    scenario = future["forecast"] * (1 + uplift / 100)
    forecast_total = float(future["forecast"].sum())
    scenario_total = float(scenario.sum())
    left, right = st.columns(2)
    left.metric("30-day baseline outlook", format_currency(forecast_total))
    right.metric(
        "Scenario outlook",
        format_currency(scenario_total),
        delta=(
            f"{format_currency(scenario_total - forecast_total)} under the "
            f"{uplift}% uplift assumption"
        ),
        delta_color="off",
        border=True,
    )

    history = series.tail(180).rename("Actual daily revenue").reset_index()
    history = history.rename(columns={history.columns[0]: "date"})
    chart = go.Figure()
    chart.add_trace(
        go.Scatter(
            x=history["date"],
            y=history["Actual daily revenue"],
            name="Actual",
            mode="lines",
            line={"color": PALETTE["navy"], "width": 2},
        )
    )
    chart.add_trace(
        go.Scatter(
            x=future.index,
            y=future["forecast"],
            name="Baseline forecast",
            mode="lines",
            line={"color": PALETTE["teal"], "width": 3},
        )
    )
    chart.add_trace(
        go.Scatter(
            x=scenario.index,
            y=scenario,
            name="What-if scenario",
            mode="lines",
            line={"color": PALETTE["gold"], "dash": "dash"},
        )
    )
    chart.update_layout(
        title="Daily revenue outlook",
        xaxis_title="Invoice date",
        yaxis_title="Revenue (GBP)",
        legend_title_text="",
        margin={"l": 10, "r": 10, "t": 55, "b": 10},
    )
    st.plotly_chart(chart, width="stretch")

    with st.expander("Model comparison and holdout details"):
        st.write(
            "Seasonal-naive (same weekday from the prior week) is compared with "
            "OLS using lag-1/7/28, shifted 7/28-day rolling averages, and calendar "
            "seasonality. Metrics use the last 14–28 days as a chronological holdout."
        )
        st.dataframe(holdout.tail(28), hide_index=True, width="stretch")


if not WORKBOOK_PATH.is_file():
    try:
        with st.spinner("Fetching the public UCI workbook for first-time setup..."):
            fetch_workbook()
    except (OSError, RuntimeError) as exc:
        st.title("Retail Signal")
        st.error(
            "The public UCI workbook could not be fetched. Check network access, "
            f"or run `python scripts/fetch_data.py` from the project root. Details: {exc}"
        )
        st.stop()

try:
    transactions = load_transactions(
        str(WORKBOOK_PATH), WORKBOOK_PATH.stat().st_mtime_ns
    )
except (OSError, ValueError, ImportError) as exc:
    st.title("Retail Signal")
    st.error(f"Could not load the UCI workbook: {exc}")
    st.stop()

st.title("Retail Signal")
st.markdown(
    "### Executive performance and demand intelligence"
    "\nA transaction-level view of sales, product demand, and customer markets."
)
st.caption(
    "Source: UCI Online Retail II. Revenue is signed quantity × unit price; "
    "returns and cancellations are retained for descriptive reporting."
)

minimum_date = transactions["date"].min().date()
maximum_date = transactions["date"].max().date()
with st.sidebar:
    st.header("Explore the business")
    date_range = st.date_input(
        "Invoice date range",
        value=(minimum_date, maximum_date),
        min_value=minimum_date,
        max_value=maximum_date,
    )
    countries = sorted(transactions["country"].dropna().unique().tolist())
    selected_countries = st.multiselect(
        "Markets",
        options=countries,
        default=countries,
        help="Choose one or more invoice destination countries.",
    )
    transaction_options = [
        "Sale",
        "Returns / cancellations",
        "Adjustment",
    ]
    selected_types = st.multiselect(
        "Transaction type",
        options=transaction_options,
        default=transaction_options,
    )
    product_query = st.text_input(
        "Product search",
        placeholder="Search description or stock code",
    )

if not isinstance(date_range, (tuple, list)) or len(date_range) != 2:
    st.warning("Choose both a start and end date to continue.")
    st.stop()

start_date, end_date = date_range
if start_date > end_date:
    st.warning("The start date must be on or before the end date.")
    st.stop()

filtered_df = filter_transactions(
    transactions,
    start_date,
    end_date,
    selected_countries,
    selected_types,
    product_query,
)
if filtered_df.empty:
    st.warning(
        "No transactions match these filters. Select at least one market and "
        "transaction type, clear the product search, or widen the date range."
    )
    st.stop()

days_in_period = (end_date - start_date).days + 1
prior_start = start_date - timedelta(days=days_in_period)
prior_end = start_date - timedelta(days=1)
prior_df = filter_transactions(
    transactions,
    prior_start,
    prior_end,
    selected_countries,
    selected_types,
    product_query,
)
current_summary = summarize_transactions(filtered_df)
prior_summary = summarize_transactions(prior_df)

st.markdown("### Performance snapshot")
kpi_columns = st.columns(4)
kpis = [
    ("Net revenue", current_summary["revenue"], prior_summary["revenue"], format_currency),
    ("Invoices", current_summary["invoices"], prior_summary["invoices"], lambda value: f"{value:,.0f}"),
    ("Net units", current_summary["units"], prior_summary["units"], lambda value: f"{value:,.0f}"),
    ("Transaction lines", current_summary["lines"], prior_summary["lines"], lambda value: f"{value:,.0f}"),
]
for column, (label, current, previous, formatter) in zip(kpi_columns, kpis):
    delta, delta_color = metric_delta(current, previous)
    column.metric(
        label,
        formatter(current),
        delta=delta,
        delta_color=delta_color,
        border=True,
    )

st.subheader("Automated insight")
render_insights(filtered_df)

left_chart, right_chart = st.columns((1.5, 1))
with left_chart:
    st.subheader("Revenue trend")
    trend = daily_revenue(filtered_df)
    trend_chart = px.line(
        trend,
        x="date",
        y=["revenue", "rolling_7d"],
        labels={"date": "Invoice date", "value": "Revenue (GBP)", "variable": "Series"},
        color_discrete_sequence=[PALETTE["blue"], PALETTE["gold"]],
    )
    trend_chart.update_layout(
        legend_title_text="",
        margin={"l": 10, "r": 10, "t": 25, "b": 10},
    )
    st.plotly_chart(trend_chart, width="stretch")

with right_chart:
    st.subheader("Revenue by market")
    market_revenue = (
        filtered_df.groupby("country", as_index=False, observed=True)["revenue"]
        .sum()
        .sort_values("revenue", ascending=False)
        .head(12)
    )
    market_chart = px.bar(
        market_revenue.sort_values("revenue"),
        x="revenue",
        y="country",
        orientation="h",
        labels={"revenue": "Net revenue (GBP)", "country": "Market"},
        color_discrete_sequence=[PALETTE["teal"]],
    )
    market_chart.update_layout(
        showlegend=False,
        margin={"l": 10, "r": 10, "t": 25, "b": 10},
    )
    st.plotly_chart(market_chart, width="stretch")

st.subheader("Market relationship and drilldown")
market_relationship = (
    filtered_df.groupby("country", as_index=False, observed=True)
    .agg(
        revenue=("revenue", "sum"),
        invoices=("invoice", "nunique"),
        units=("quantity", "sum"),
        lines=("invoice", "size"),
        reversals=("is_cancellation", "sum"),
    )
)
market_relationship["revenue_per_invoice"] = (
    market_relationship["revenue"]
    / market_relationship["invoices"].replace(0, np.nan)
)
market_relationship["reversal_rate"] = (
    market_relationship["reversals"]
    / market_relationship["lines"].replace(0, np.nan)
)
relationship_chart = px.scatter(
    market_relationship,
    x="revenue_per_invoice",
    y="reversal_rate",
    size="invoices",
    color="revenue",
    custom_data=["country"],
    hover_name="country",
    hover_data={
        "revenue": ":,.0f",
        "invoices": ":,.0f",
        "units": ":,.0f",
        "reversal_rate": ":.1%",
        "revenue_per_invoice": ":.2f",
    },
    color_continuous_scale=["#B8D7E5", PALETTE["navy"]],
    labels={
        "revenue_per_invoice": "Net revenue per invoice (GBP)",
        "reversal_rate": "Return / cancellation line share",
        "revenue": "Net revenue (GBP)",
    },
)
relationship_chart.update_layout(
    coloraxis_colorbar_title="Net revenue",
    margin={"l": 10, "r": 10, "t": 25, "b": 10},
)
selection_event = st.plotly_chart(
    relationship_chart,
    width="stretch",
    on_select="rerun",
    selection_mode=("points", "box", "lasso"),
    key="market_relationship",
)
selected_markets = selected_countries_from_event(selection_event)
drilldown = filtered_df
if selected_markets:
    st.caption("Selected market(s): " + ", ".join(selected_markets))
    drilldown = filtered_df.loc[filtered_df["country"].isin(selected_markets)]
else:
    st.caption("Select or lasso a point to focus the transaction drilldown.")

st.subheader("Demand outlook")
render_forecast(filtered_df)

st.subheader("Filtered transaction view")
st.caption(
    f"Showing the first 500 of {len(drilldown):,} matching lines. "
    "The download includes every matching row."
)
display_columns = [
    "date",
    "invoice",
    "stock_code",
    "description",
    "quantity",
    "unit_price",
    "revenue",
    "country",
    "transaction_type",
]
st.dataframe(
    drilldown[display_columns].head(500),
    hide_index=True,
    width="stretch",
)
st.download_button(
    "Download filtered transactions",
    data=lambda: drilldown[display_columns].to_csv(index=False).encode("utf-8-sig"),
    file_name="retail_signal_filtered_transactions.csv",
    mime="text/csv",
    on_click="ignore",
)

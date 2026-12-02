# Retail Signal — Executive BI Dashboard

Retail Signal is an executive analytics dashboard for transaction performance and
short-horizon revenue planning. It uses the public UCI Online Retail II dataset
and does not rely on inherited or fictional business records.

> **Live app:** `https://<your-app-name>.streamlit.app`  
> **Screenshots:** replace the placeholders below with screenshots from your own run.

![Executive overview screenshot](docs/screenshots/executive-overview.png)

![Demand and scenario screenshot](docs/screenshots/demand-scenario.png)

## What it provides

- Date, market, transaction-type, and product-search filters with explicit empty-state handling.
- Four KPIs with comparison to the immediately preceding date window.
- Daily revenue trend, market comparison, and selectable market relationship/drilldown visuals.
- Filtered transaction CSV download.
- Automated, filter-aware insights and suggested operational follow-ups.
- A 30-day daily revenue outlook comparing a seasonal-naive baseline with a lag-feature OLS model.
- A what-if uplift simulator. The uplift is a user-entered assumption, not a causal estimate.

## Dataset, source, and assumptions

**Source:** Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning
Repository. DOI: [10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D). The source
describes 1,067,371 transaction lines from a UK-based online retailer, spanning
1 December 2009 through 9 December 2011. See the [UCI dataset page](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
for the schema and dataset notes.

The dataset is licensed under
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
The fetch script downloads the original workbook from UCI's public ZIP endpoint;
no credentials or manual CSV download are required. The downloaded workbook is
kept in ignored local storage at `data/raw/online_retail_II.xlsx`.

### Transformations and limitations

- `Revenue = Quantity × UnitPrice` (in GBP); source column names are normalized.
- Invoice dates are parsed and normalized to calendar days. Invalid dates and
  rows missing required transaction fields are excluded.
- Rows whose invoice number starts with `C` or whose quantity is negative are
  classified as returns/cancellations. Their signed revenue remains in
  descriptive totals; they are excluded from the positive-sales forecast.
- Forecasting aggregates positive sale lines to daily revenue. Missing calendar
  dates within the selected history are filled with zero. This assumes a missing
  date represents no recorded sales, which may not distinguish closures from
  missing records.
- Lag-1/7/28, prior-only 7/28-day rolling means, and calendar seasonality are
  used in the feature model. The chronological holdout is evaluated one day
  ahead; MAPE excludes zero-actual days, and sMAPE is zero-safe.
- This source has no inventory-on-hand, cost-of-goods, promotion exposure, or
  replenishment data. The dashboard cannot establish stockouts, profit margins,
  or causal effects. Its suggested stock-cover check is a prompt for an analyst,
  not an inventory calculation.

## Data-backed recommendations

These are baseline readings from the dashboard's default full-date, all-market
view of the downloaded UCI workbook. The callouts recalculate when filters
change; amounts are rounded:

- The prepared view contains **£19.29M net line revenue**, **53,628 invoices**,
  **10,608,492 net units**, and **1,067,371 transaction lines**.
- The **United Kingdom contributes 85.2% of positive-sale revenue**. Review
  market concentration and confirm service/delivery capacity before reallocating
  resources; this dataset does not contain delivery performance fields.
- **REGENCY CAKESTAND 3 TIER (stock code 22423)** is the leading product by
  positive-line revenue. Check on-hand stock and margin in the retailer's own
  systems before making replenishment decisions; neither measure is in this
  source.
- **2.2% of lines** are marked as returns/cancellations. Investigate invoice and
  product details for these reversals; the source does not provide their causes.

## Run locally

From the project root on Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts\fetch_data.py
python -m unittest discover -s tests -v
streamlit run app.py
```

To refresh an existing local copy of the workbook:

```powershell
python scripts\fetch_data.py --force
```

The application loads the workbook with a project-relative `pathlib.Path` and
Streamlit's data cache. The first download is about 44 MB; a Rust-backed Excel
reader limits workbook load overhead, and subsequent interactions reuse the
cached, prepared table. The raw workbook and archive are excluded from Git.

## Deploy to Streamlit Community Cloud

1. Push this project to a repository you own, including the original dataset
   citation and CC BY 4.0 attribution above.
2. In Streamlit Community Cloud, create an app from that repository and set the
   entry point to `app.py`.
3. Under **Advanced settings**, explicitly select **Python 3.11**.
4. The app fetches the workbook from UCI on first launch if it is absent. The
   deployment environment must allow outbound HTTPS to `archive.ics.uci.edu`;
   the download is cached in its local filesystem while that app instance runs.
5. Add screenshots from the deployed app to `docs/screenshots/` and replace the
   live URL placeholder at the top of this README.

## Local smoke check and screenshots

After starting the app, verify the Streamlit health endpoint from another
PowerShell window:

```powershell
$response = Invoke-WebRequest http://localhost:8501/_stcore/health
$response.StatusCode
```

Capture one screenshot of the overview and another of the forecast/scenario
section at desktop width. Replace the two screenshot links near the top of this
README with the saved images before publishing.

## Repository layout

```text
app.py                    Streamlit dashboard
src/data.py               UCI workbook loading and transaction preparation
src/forecasting.py        Feature engineering, model comparison, and outlook
scripts/fetch_data.py     Auth-free download from the official UCI endpoint
tests/                    Focused data and forecasting tests
.streamlit/config.toml    Executive visual theme and safe server defaults
data/raw/                 Downloaded workbook (ignored by Git)
```

## Attribution and project license

Dataset attribution is provided above as required by CC BY 4.0. No project-code
license is declared in this repository; choose and add one before redistributing
the code if you want to grant permissions beyond applicable law.

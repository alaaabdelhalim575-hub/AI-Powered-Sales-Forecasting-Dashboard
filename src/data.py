from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd


ALIASES = {
    "invoice": "invoice",
    "invoiceno": "invoice",
    "stockcode": "stock_code",
    "description": "description",
    "quantity": "quantity",
    "invoicedate": "invoice_date",
    "price": "unit_price",
    "unitprice": "unit_price",
    "country": "country",
}
REQUIRED_COLUMNS = (
    "invoice",
    "stock_code",
    "description",
    "quantity",
    "invoice_date",
    "unit_price",
    "country",
)
CATEGORY_COLUMNS = (
    "invoice",
    "stock_code",
    "description",
    "country",
    "transaction_type",
)


def canonical_column(name: object) -> str | None:
    key = re.sub(r"[^a-z0-9]", "", str(name).casefold())
    return ALIASES.get(key)


def prepare_transactions(raw: pd.DataFrame) -> pd.DataFrame:
    rename = {
        column: canonical_column(column)
        for column in raw.columns
        if canonical_column(column) is not None
    }
    frame = raw.rename(columns=rename).copy()
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(
            "The workbook is missing required columns: " + ", ".join(missing)
        )

    frame = frame.loc[:, list(REQUIRED_COLUMNS)]
    frame["invoice"] = frame["invoice"].astype("string").str.strip()
    frame["stock_code"] = (
        frame["stock_code"]
        .astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )
    frame["description"] = (
        frame["description"].astype("string").str.strip().fillna("Unspecified product")
    )
    frame["country"] = frame["country"].astype("string").str.strip()
    frame["quantity"] = pd.to_numeric(frame["quantity"], errors="coerce")
    frame["unit_price"] = pd.to_numeric(frame["unit_price"], errors="coerce")
    frame["invoice_date"] = pd.to_datetime(frame["invoice_date"], errors="coerce")

    frame = frame.dropna(
        subset=[
            "invoice",
            "stock_code",
            "quantity",
            "unit_price",
            "invoice_date",
            "country",
        ]
    )
    frame = frame.loc[
        frame["invoice"].ne("")
        & frame["stock_code"].ne("")
        & frame["country"].ne("")
    ].copy()

    frame["is_cancellation"] = (
        frame["invoice"].str.upper().str.startswith("C", na=False)
        | frame["quantity"].lt(0)
    )
    frame["transaction_type"] = np.select(
        [
            frame["is_cancellation"],
            frame["quantity"].gt(0) & frame["unit_price"].gt(0),
        ],
        ["Returns / cancellations", "Sale"],
        default="Adjustment",
    )
    frame["date"] = frame["invoice_date"].dt.normalize()
    frame["revenue"] = frame["quantity"] * frame["unit_price"]
    return compact_dimensions(frame.reset_index(drop=True))


def compact_dimensions(frame: pd.DataFrame) -> pd.DataFrame:
    for column in CATEGORY_COLUMNS:
        frame[column] = frame[column].astype("category")
    return frame


def read_uci_workbook(workbook_path: Path) -> pd.DataFrame:
    if not workbook_path.is_file():
        raise FileNotFoundError(f"UCI workbook not found: {workbook_path}")

    accepted_columns = set(ALIASES)
    frames: list[pd.DataFrame] = []
    with pd.ExcelFile(workbook_path, engine="calamine") as workbook:
        for sheet_name in workbook.sheet_names:
            sheet = workbook.parse(
                sheet_name=sheet_name,
                usecols=lambda name: re.sub(
                    r"[^a-z0-9]", "", str(name).casefold()
                )
                in accepted_columns,
            )
            if sheet.empty:
                continue
            normalized = {
                column: canonical_column(column)
                for column in sheet.columns
                if canonical_column(column) is not None
            }
            prepared = sheet.rename(columns=normalized)
            missing = sorted(set(REQUIRED_COLUMNS) - set(prepared.columns))
            if missing:
                raise ValueError(
                    f"Sheet {sheet_name!r} is missing required columns: "
                    + ", ".join(missing)
                )
            frames.append(
                prepare_transactions(prepared.loc[:, list(REQUIRED_COLUMNS)])
            )

    if not frames:
        raise ValueError("The UCI workbook contains no transaction rows.")
    combined = pd.concat(frames, ignore_index=True)
    return compact_dimensions(combined)

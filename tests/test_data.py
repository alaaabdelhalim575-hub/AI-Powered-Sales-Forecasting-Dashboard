import unittest

import pandas as pd

from src.data import prepare_transactions


class PrepareTransactionsTests(unittest.TestCase):
    def test_derives_signed_revenue_and_transaction_type(self) -> None:
        raw = pd.DataFrame(
            {
                "Invoice": ["10001", "C10002"],
                "StockCode": ["A1", "B2"],
                "Description": ["Item A", "Item B"],
                "Quantity": [2, -1],
                "InvoiceDate": ["2011-01-01", "2011-01-02"],
                "Price": [3.5, 4.0],
                "Country": ["United Kingdom", "United Kingdom"],
            }
        )

        result = prepare_transactions(raw)

        self.assertEqual(result["revenue"].tolist(), [7.0, -4.0])
        self.assertEqual(
            result["transaction_type"].tolist(),
            ["Sale", "Returns / cancellations"],
        )
        self.assertEqual(result["date"].dt.strftime("%Y-%m-%d").tolist(),
                         ["2011-01-01", "2011-01-02"])

    def test_drops_rows_without_valid_transaction_dates(self) -> None:
        raw = pd.DataFrame(
            {
                "Invoice": ["10001", "10002"],
                "StockCode": ["A1", "B2"],
                "Description": ["Item A", "Item B"],
                "Quantity": [1, 1],
                "InvoiceDate": ["2011-01-01", "not-a-date"],
                "Price": [3.5, 4.0],
                "Country": ["United Kingdom", "United Kingdom"],
            }
        )

        result = prepare_transactions(raw)

        self.assertEqual(len(result), 1)

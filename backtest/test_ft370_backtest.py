from unittest import TestCase, main

import numpy as np
import pandas as pd

from ft370_backtest import (
    FIRST_HOLD, attach_sentiment, build_signals, link_issuers, performance, run_portfolio,
)


def factor_clock():
    index = pd.date_range("1992-01-01", "2024-12-01", freq="MS")
    return pd.DataFrame({"RF": 0.001, "Mkt-RF": 0.01}, index=index)


class TransferTimingTests(TestCase):
    def test_cumulative_momentum_skip_month_and_forward_gap(self):
        months = pd.date_range("1999-01-01", "2000-03-01", freq="MS").delete(13)
        observed = np.array([0.02, 0.01] * 7)
        data = pd.DataFrame({
            "sid": "A", "month": months, "ret": observed,
            "delisting": False, "incomplete_delisting": False,
        })
        result = build_signals(data, factor_clock())
        prior = result.iloc[11]
        stdev = observed[:12].std(ddof=1)
        expected_growth = np.prod(1 + observed[:12]) - 1.001**12
        expected_skip = np.prod(1 + observed[:11]) - 1.001**11
        self.assertAlmostEqual(prior["twelve_month"], expected_growth / stdev)
        self.assertAlmostEqual(prior["skip_month"], expected_skip / stdev)
        self.assertEqual(prior["forward_return"], observed[12])
        self.assertTrue(np.isnan(result.iloc[12]["forward_return"]))
        self.assertTrue(np.isnan(result.iloc[13]["twelve_month"]))

    def test_share_class_choice_uses_dated_link_and_market_cap(self):
        dates = pd.Timestamp("2005-04-29")
        panel = pd.DataFrame({
            "sid": [1, 2, 3, 4], "market_cap": [50, 100, 900, 500],
            "date": dates, "holding_month": pd.Timestamp("2005-05-01"),
            "formation_eligible": True, "one_month": 0.1, "twelve_month": 0.3, "skip_month": 0.2,
            "forward_return": 0.01, "forward_delisting": False, "forward_incomplete_delisting": False,
        })
        links = pd.DataFrame({
            "sid": [1, 2, 3, 4, 4], "cik": [10, 10, 10, 11, 12],
            "start_date": pd.Timestamp("2000-01-01"),
            "end_date": pd.to_datetime(["2020-01-01", "2020-01-01", "2004-01-01", "2020-01-01", "2020-01-01"]),
        })
        selected, counts = link_issuers(panel, links)
        self.assertEqual(selected["sid"].tolist(), [2])
        self.assertEqual(counts["ambiguous_security_months_discarded"], 1)

    def test_filing_at_formation_close_is_excluded(self):
        data = pd.DataFrame({"cik": [1, 2], "date": pd.to_datetime(["2005-04-29", "2005-04-29"])})
        filings = pd.DataFrame({
            "cik": [1, 1, 2], "filing_date": pd.to_datetime(["2005-03-01", "2005-04-29", "2004-09-01"]),
            "sentiment": [0.2, 0.5, 0.9],
        })
        chosen = attach_sentiment(data, filings)["sentiment"]
        self.assertEqual(chosen.iloc[0], 0.2)
        self.assertTrue(np.isnan(chosen.iloc[1]))

    def test_unobserved_selected_holding_does_not_change_formation(self):
        month = FIRST_HOLD
        data = pd.DataFrame({
            "sid": range(10), "holding_month": month, "rank": range(10), "sentiment": range(10),
            "forward_return": [np.nan, 0, 0, 0, 0, 0, 0, 0, 0, 0.20],
            "forward_delisting": False, "forward_incomplete_delisting": False,
        })
        chosen = run_portfolio(data, factor_clock(), "rank").loc[month]
        self.assertEqual(chosen["selected"], 4)
        self.assertEqual(chosen["missing"], 1)
        self.assertTrue(np.isnan(chosen["R_bench"]))
        self.assertAlmostEqual(chosen["R_bench_cash_missing"], 0.101)

    def test_calendar_gaps_prevent_cagr_and_starting_value_counts_for_drawdown(self):
        data = pd.DataFrame({"R_bench": [-0.1, 0.2], "R_tilt": [-0.05, 0.1], "rf": 0.0},
                            index=pd.to_datetime(["2005-01-01", "2005-03-01"]))
        self.assertIsNone(performance(data)["R_bench"]["cagr"])
        data.index = pd.date_range("2005-01-01", periods=2, freq="MS")
        self.assertAlmostEqual(performance(data)["R_bench"]["max_drawdown"], -0.1)


if __name__ == "__main__":
    main()

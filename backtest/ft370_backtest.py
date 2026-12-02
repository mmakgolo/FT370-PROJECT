"""Rebuild the FT370 Part 2 comparison with exact monthly security returns."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


FIRST_HOLD = pd.Timestamp("1994-01-01")
WRDS_FIRST_HOLD = pd.Timestamp("2008-01-01")
LAST_HOLD = pd.Timestamp("2024-12-01")
SNAPSHOT = "20251214_053004"
RETURN_CAP = 5.0
FACTOR_COLUMNS = ["Mkt-RF", "SMB", "HML", "MOM"]


def month_start(dates):
    return dates.dt.to_period("M").dt.to_timestamp()


def month_number(dates):
    return dates.dt.year * 12 + dates.dt.month


def read_snapshot(raw_dir, filename, columns=None):
    return pd.read_parquet(raw_dir / f"{filename}_{SNAPSHOT}.parquet", columns=columns)


def read_inputs(raw_dir):
    factors = read_snapshot(raw_dir, "fama_factors").set_index("date").sort_index()
    if not factors.index.is_unique:
        raise ValueError("Factor months must be unique")
    filings = read_snapshot(raw_dir, "lm_10x", [
        "CIK", "FILING_DATE", "ACC_NUM", "N_Positive", "N_Negative", "N_Uncertainty",
    ]).rename(columns={"CIK": "cik", "FILING_DATE": "filing_date"})
    # The source repeats some filings after a ticker join. Count each filing once.
    filings = filings.drop_duplicates(["cik", "ACC_NUM"]).dropna(subset=["filing_date"])
    eligible = filings.loc[filings["N_Uncertainty"].gt(0)].copy()
    eligible["sentiment"] = (eligible["N_Positive"] - eligible["N_Negative"]) / eligible["N_Uncertainty"]
    # With dates alone, separate filings on the same day have no known ordering.
    sentiment = eligible.groupby(["cik", "filing_date"], as_index=False)["sentiment"].mean()
    return factors, sentiment, {
        "distinct_filings": len(filings),
        "filings_with_nonpositive_uncertainty": len(filings) - len(eligible),
    }


def read_archive(raw_dir, trading_calendar=None):
    prices = read_snapshot(raw_dir, "px_wide").set_index("Date").sort_index()
    prices.index = prices.index.to_period("M").to_timestamp()
    if not prices.index.is_unique:
        raise ValueError("Archived price months must be unique")
    prices = prices.asfreq("MS").where(prices.gt(0))
    quotes = prices.stack(future_stack=True).rename("price")
    returns = prices.pct_change(fill_method=None).stack(future_stack=True).rename("ret")
    monthly = pd.concat([quotes, returns], axis=1).dropna(subset=["price"]).reset_index()
    monthly = monthly.rename(columns={"Date": "month", "level_1": "sid"})
    monthly["date"] = monthly["month"] + pd.offsets.BMonthEnd(0)
    if trading_calendar is not None:
        monthly["date"] = monthly["month"].map(trading_calendar).fillna(monthly["date"])
    monthly["formation_eligible"] = True
    monthly["market_cap"] = np.nan
    monthly["delisting"] = False
    monthly["incomplete_delisting"] = False
    monthly["incomplete_return"] = False
    monthly["complete_formation_return"] = monthly["ret"].notna()
    links = read_snapshot(raw_dir, "sec_map", ["CIK", "TICKER"])
    links = links.rename(columns={"CIK": "cik", "TICKER": "sid"}).dropna().drop_duplicates()
    links["start_date"] = pd.Timestamp("1900-01-01")
    links["end_date"] = pd.Timestamp("2099-12-31")
    return monthly, links


def read_wrds(directory):
    monthly = pd.read_csv(
        directory / "wrds_monthly.csv.gz",
        usecols=["permno", "date", "ret", "market_cap", "delist_flag", "return_flag", "formation_eligible"],
        dtype={"permno": "int32", "delist_flag": "string", "return_flag": "string"},
        true_values=["t", "true"], false_values=["f", "false"], parse_dates=["date"],
    ).rename(columns={"permno": "sid"})
    if not pd.api.types.is_bool_dtype(monthly["formation_eligible"]):
        raise ValueError("WRDS formation eligibility must be boolean")
    monthly["month"] = month_start(monthly["date"])
    # CRSP CIZ MthRet has already applied the vendor's delisting return logic.
    delist_flag = monthly.pop("delist_flag")
    monthly["formation_eligible"] &= delist_flag.eq("N").fillna(False)
    monthly["delisting"] = delist_flag.isin(["A", "P", "V"])
    monthly["incomplete_delisting"] = delist_flag.isin(["G", "M"])
    return_flag = monthly.pop("return_flag")
    monthly["incomplete_return"] = return_flag.isin(["MP", "IP", "NS"])
    monthly["complete_formation_return"] = return_flag.eq("CR").fillna(False)
    return monthly


def read_links(link_path):
    links = pd.read_csv(link_path).rename(columns={"permno": "sid"})
    links["start_date"] = pd.to_datetime(links["start_date"], errors="coerce").fillna(pd.Timestamp("1900-01-01"))
    links["end_date"] = pd.to_datetime(links["end_date"], errors="coerce").fillna(pd.Timestamp("2099-12-31"))
    return links


def rolling_by_security(frame, values, window, statistic):
    rolling = values.groupby(frame["sid"], sort=False).rolling(window, min_periods=window)
    return getattr(rolling, statistic)().droplevel(0).reindex(frame.index)


def coalesce_intervals(links):
    links = links[["sid", "cik", "start_date", "end_date"]]
    links = links.loc[links["start_date"].le(links["end_date"])].sort_values(
        ["sid", "cik", "start_date", "end_date"]
    )
    running_end = links.groupby(["sid", "cik"], sort=False)["end_date"].cummax()
    previous = running_end.groupby([links["sid"], links["cik"]], sort=False).shift()
    same_interval = previous.notna() & previous.ge(links["start_date"] - pd.Timedelta(days=1))
    return links.groupby((~same_interval).cumsum(), sort=False).agg(
        sid=("sid", "first"), cik=("cik", "first"),
        start_date=("start_date", "first"), end_date=("end_date", "max"),
    ).reset_index(drop=True)


def build_signals(monthly, factors, only_complete_signal_returns=False):
    monthly = monthly.sort_values(["sid", "month"]).reset_index(drop=True)
    if monthly.duplicated(["sid", "month"]).any():
        raise ValueError("Monthly return data must be unique by security and calendar month")
    monthly["ret"] = monthly["ret"].where(np.isfinite(monthly["ret"]) & monthly["ret"].ge(-1))
    calendar = month_number(monthly["month"])
    contiguous = calendar.sub(calendar.groupby(monthly["sid"], sort=False).shift(11)).eq(11)
    signal_returns = monthly["ret"]
    if only_complete_signal_returns:
        signal_returns = signal_returns.where(monthly["complete_formation_return"])
    volatility = rolling_by_security(monthly, signal_returns, 12, "std").where(contiguous)
    volatility = volatility.where(volatility.gt(0))
    growth = 1 + signal_returns
    zeros = growth.eq(0).astype(float)
    log_growth = np.log(growth.mask(zeros.eq(1), 1.0))
    cum_12 = np.expm1(rolling_by_security(monthly, log_growth, 12, "sum"))
    cum_12 = cum_12.mask(rolling_by_security(monthly, zeros, 12, "sum").gt(0) & cum_12.notna(), -1)
    cum_11 = np.expm1(rolling_by_security(monthly, log_growth, 11, "sum"))
    cum_11 = cum_11.mask(rolling_by_security(monthly, zeros, 11, "sum").gt(0) & cum_11.notna(), -1)

    rf = factors["RF"].asfreq("MS")
    rf_12 = np.expm1(np.log1p(rf).rolling(12).sum())
    rf_skip = np.expm1(np.log1p(rf).rolling(11).sum().shift(1))
    monthly["one_month"] = (signal_returns - monthly["month"].map(rf)) / volatility
    monthly["twelve_month"] = (cum_12 - monthly["month"].map(rf_12)) / volatility
    monthly["skip_month"] = (cum_11.groupby(monthly["sid"], sort=False).shift(1) - monthly["month"].map(rf_skip)) / volatility

    is_next_month = calendar.groupby(monthly["sid"], sort=False).shift(-1).sub(calendar).eq(1)
    monthly["forward_return"] = monthly["ret"].groupby(monthly["sid"], sort=False).shift(-1).where(is_next_month)
    monthly["forward_delisting"] = monthly["delisting"].groupby(monthly["sid"], sort=False).shift(-1, fill_value=False) & is_next_month
    monthly["forward_incomplete_delisting"] = (
        monthly["incomplete_delisting"].groupby(monthly["sid"], sort=False).shift(-1, fill_value=False) & is_next_month
    )
    if "incomplete_return" in monthly:
        monthly["forward_incomplete"] = (
            monthly["incomplete_return"].groupby(monthly["sid"], sort=False).shift(-1, fill_value=False) & is_next_month
        )
    monthly["holding_month"] = monthly["month"] + pd.offsets.MonthBegin(1)
    return monthly


def link_issuers(monthly, links, first_hold=FIRST_HOLD):
    columns = ["sid", "date", "holding_month", "market_cap", "one_month", "twelve_month",
               "skip_month", "forward_return", "forward_delisting", "forward_incomplete_delisting"]
    if "forward_incomplete" in monthly:
        columns.append("forward_incomplete")
    rows = monthly.loc[
        monthly["formation_eligible"] & monthly["holding_month"].between(first_hold, LAST_HOLD),
        columns,
    ]
    matches = rows.merge(coalesce_intervals(links), on="sid")
    matches = matches.loc[matches["date"].between(matches["start_date"], matches["end_date"])]
    matches = matches.drop_duplicates(["sid", "holding_month", "cik"])
    ambiguous = matches.duplicated(["sid", "holding_month"], keep=False)
    ambiguous_rows = matches.loc[ambiguous, ["sid", "holding_month"]].drop_duplicates()
    matches = matches.loc[~ambiguous]
    linked_count = len(matches)
    # One security per issuer. Prefer the largest eligible class known at formation.
    matches = matches.sort_values(["holding_month", "cik", "market_cap", "sid"],
                                  ascending=[True, True, False, True], na_position="last")
    matches = matches.drop_duplicates(["holding_month", "cik"], keep="first")
    audit = {
        "formation_security_months": len(rows),
        "unambiguous_linked_security_months": linked_count,
        "ambiguous_security_months_discarded": len(ambiguous_rows),
        "secondary_share_class_months_discarded": linked_count - len(matches),
        "linked_securities": matches["sid"].nunique(),
        "linked_issuers": matches["cik"].nunique(),
    }
    return matches.drop(columns=["start_date", "end_date", "market_cap"]), audit


def attach_sentiment(monthly, filings):
    monthly["cik"] = monthly["cik"].astype("int64")
    data = pd.merge_asof(
        monthly.sort_values("date"), filings.sort_values("filing_date"),
        left_on="date", right_on="filing_date", by="cik", allow_exact_matches=False,
    )
    age = month_number(data["date"]) - month_number(data["filing_date"])
    data["sentiment"] = data["sentiment"].where(age.between(0, 6))
    return data


def leg_weights(values):
    total = values.sum()
    if total <= 0:
        return np.full(len(values), 1 / len(values))
    return values / total


def run_portfolio(data, factors, signal, gross=2.0, upper_cap=None, first_hold=FIRST_HOLD):
    months = pd.date_range(first_hold, LAST_HOLD, freq="MS")
    clock = factors.asfreq("MS")
    # The original applied a previous-month factor gate at formation (t-1).
    risk_on = (clock["Mkt-RF"].shift(2) > clock["RF"].shift(2)).reindex(months)
    sample = data.dropna(subset=[signal])
    groups = dict(tuple(sample.groupby("holding_month", sort=False)))
    records = []
    for month in months:
        rf = float(clock.at[month, "RF"])
        eligible = groups.get(month)
        n = 0 if eligible is None else len(eligible)
        live = bool(risk_on.at[month]) and n >= 10
        out = {
            "month": month, "rf": rf, "R_bench": rf, "R_tilt": rf,
            "R_bench_cash_missing": rf, "R_tilt_cash_missing": rf, "risk_on": live,
            "eligible": n, "selected": 0, "missing": 0, "delisting": 0, "incomplete_delisting": 0, "above_500pct": 0,
            "incomplete_period_return": 0,
        }
        if live:
            pool = eligible.sort_values([signal, "sid"], kind="stable")
            k = int(0.20 * n)
            score = pool["sentiment"]
            filled = score.fillna(score.median()) if score.notna().any() else score.fillna(0)
            direction = filled - filled.mean()  # sign and proportional weights equal z-score where variance is positive
            short_idx, long_idx = pool.index[:k], pool.index[-k:]
            w_tilt = np.r_[-leg_weights((-direction.loc[short_idx]).clip(lower=0)),
                           leg_weights(direction.loc[long_idx].clip(lower=0))] * (gross / 2)
            w_bench = np.r_[np.full(k, -1 / k), np.full(k, 1 / k)] * (gross / 2)
            picks = pool.loc[short_idx.append(long_idx)]
            actual = picks["forward_return"]
            realized = actual.clip(upper=upper_cap) if upper_cap is not None else actual
            observed = realized.fillna(0).to_numpy()
            out.update(
                selected=len(picks), missing=int(actual.isna().sum()),
                delisting=int((picks["forward_delisting"] & actual.notna()).sum()),
                incomplete_delisting=int((picks["forward_incomplete_delisting"] & actual.notna()).sum()),
                incomplete_period_return=int((picks["forward_incomplete"] & actual.notna()).sum())
                if "forward_incomplete" in picks else 0,
                above_500pct=int(actual.gt(RETURN_CAP).sum()),
                R_bench_cash_missing=rf + float(w_bench @ observed),
                R_tilt_cash_missing=rf + float(w_tilt @ observed),
            )
            # Keep the chosen weights fixed. An unresolved selected holding makes
            # the pair unavailable in the primary results, even when one arm has
            # assigned zero to that position.
            out["R_bench"] = np.nan if out["missing"] else out["R_bench_cash_missing"]
            out["R_tilt"] = np.nan if out["missing"] else out["R_tilt_cash_missing"]
        records.append(out)
    result = pd.DataFrame(records).set_index("month")
    return result


def baseline(path, factors):
    data = pd.read_csv(path, parse_dates=["date"])
    data["month"] = data["date"] + pd.offsets.MonthBegin(1)
    data["rf"] = data["month"].map(factors["RF"])
    return data.set_index("month").sort_index()


def active_interval(active):
    # Bartlett Newey–West, with lags measured over the actual calendar.
    n = len(active)
    residuals = (active - active.mean()).asfreq("MS").fillna(0).to_numpy()
    lrv = residuals @ residuals / n
    for lag in range(1, 4):
        lrv += 2 * (1 - lag / 4) * (residuals[lag:] @ residuals[:-lag]) / n
    margin = 1.96 * np.sqrt(max(lrv, 0) / n)
    return 12 * (active.mean() - margin), 12 * (active.mean() + margin)


def performance(data):
    data = data[["R_bench", "R_tilt", "rf"]].dropna().sort_index()
    if len(data) < 2:
        return {"months": len(data)}
    consecutive = len(pd.date_range(data.index[0], data.index[-1], freq="MS")) == len(data)
    result = {"months": len(data), "first": data.index[0].strftime("%Y-%m"),
              "last": data.index[-1].strftime("%Y-%m"), "consecutive": consecutive}
    for name in ["R_bench", "R_tilt"]:
        returns = data[name]
        excess = returns - data["rf"]
        ruined = returns.le(-1)
        periods = 1 + returns
        wealth = np.r_[1.0, periods.mask(ruined.cummax(), 0.0).cumprod().to_numpy()]
        result[name] = {
            "annualized_mean_excess": 12 * excess.mean(),
            "annualized_vol": np.sqrt(12) * returns.std(),
            "excess_sharpe": np.sqrt(12) * excess.mean() / excess.std() if excess.std() > 0 else None,
            "best_month": returns.max(), "worst_month": returns.min(),
            "months_at_or_below_minus_100pct": ruined.sum(),
            "first_ruin_month": returns.index[ruined.argmax()].strftime("%Y-%m") if ruined.any() else None,
            "cagr": wealth[-1] ** (12 / len(returns)) - 1 if consecutive and not ruined.any() else None,
            "max_drawdown": float(np.min(wealth / np.maximum.accumulate(wealth) - 1)) if consecutive else None,
        }
    active = data["R_tilt"] - data["R_bench"]
    result["active_annualized_mean"] = 12 * active.mean()
    result["active_hac95"] = active_interval(active)
    return result


def regress_performance(data, factors):
    test = data[["R_bench", "R_tilt", "rf"]].join(factors[FACTOR_COLUMNS]).dropna()
    if len(test) < 20:
        return {}
    independent = sm.add_constant(test[FACTOR_COLUMNS], has_constant="add")
    benchmark = test["R_bench"] - test["rf"]
    tilt = test["R_tilt"] - test["rf"]
    estimates = {}
    for series, label in [(benchmark, "benchmark"), (tilt, "tilt"), (tilt - benchmark, "active")]:
        model = sm.OLS(series, independent).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        estimates[label] = {
            "annualized_alpha": 12 * model.params["const"],
            "annualized_alpha_hac95": (12 * model.conf_int().loc["const"]).tolist(),
            "months": len(test),
        }
    return estimates


def matched_wrds_momentum(results):
    variants = ["wrds-1m", "wrds-12m"]
    observations = {
        variant: results[variant].dropna(subset=["R_bench", "R_tilt"])
        for variant in variants
    }
    shared = observations[variants[0]].index.intersection(observations[variants[1]].index)
    return {name: performance(data.loc[shared]) for name, data in observations.items()}


def compare(panel, links, factors, filings, tag, first_hold=FIRST_HOLD, only_complete_signal_returns=False):
    panel = build_signals(panel, factors, only_complete_signal_returns)
    invalid_return_tails = int(panel["ret"].gt(RETURN_CAP).sum())
    formation, diagnostics = link_issuers(panel, links, first_hold)
    data = attach_sentiment(formation, filings)
    count = data.loc[data["twelve_month"].notna(), "sentiment"]
    diagnostics.update(
        return_rows=len(panel),
        return_observations_above_500pct=invalid_return_tails,
        signal_eligible_months=len(count),
        eligible_with_recent_sentiment=int(count.notna().sum()),
        formation_count_by_year=data.groupby(data["holding_month"].dt.year)["cik"].size().to_dict(),
    )
    del panel, formation
    variants = {
        "1m": ("one_month", 2.0, None), "12m": ("twelve_month", 2.0, None),
        "12-2": ("skip_month", 2.0, None), "12m-capped": ("twelve_month", 2.0, RETURN_CAP),
    }
    if only_complete_signal_returns or tag == "wrds-name":
        variants = {"12m": variants["12m"]}
    elif tag == "wrds":
        variants["12m-100gross"] = ("twelve_month", 1.0, None)
    results = {}
    for name, (signal, gross, cap) in variants.items():
        series = run_portfolio(data, factors, signal, gross, cap, first_hold)
        results[f"{tag}-{name}"] = series
        diagnostics[f"holdings_{name}"] = {
            "risk_on_months": int(series["risk_on"].sum()),
            "selected_positions": int(series["selected"].sum()),
            "missing_positions": int(series["missing"].sum()),
            "months_with_missing_positions": int(series["missing"].gt(0).sum()),
            "observed_delisting_positions": int(series["delisting"].sum()),
            "observed_partial_return_only_delisting_positions": int(series["incomplete_delisting"].sum()),
            "flagged_incomplete_period_positions": int(series["incomplete_period_return"].sum()),
            "positions_above_500pct": int(series["above_500pct"].sum()),
            "median_eligible_names": float(series.loc[series["risk_on"], "eligible"].median()),
        }
    return results, diagnostics


def clean_json(data):
    if isinstance(data, dict):
        return {str(key): clean_json(value) for key, value in data.items()}
    if isinstance(data, (tuple, list)):
        return [clean_json(value) for value in data]
    if isinstance(data, np.integer):
        return int(data)
    if isinstance(data, (float, np.floating)):
        return float(data) if np.isfinite(data) else None
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="FT370 raw Parquet snapshot folder")
    parser.add_argument("--baseline", type=Path, required=True, help="CSV produced by the original notebook")
    parser.add_argument("--wrds", type=Path, help="Folder with the WRDS monthly return and CIK link extracts")
    parser.add_argument("--wrds-links", type=Path, help="Dated WRDS CIK-to-PERMNO link file")
    parser.add_argument("--name-links", type=Path, help="Optional separate historical name crosswalk sensitivity")
    parser.add_argument("--check-complete-returns", action="store_true", help="Require fully compounded CRSP signal months")
    parser.add_argument("--series-out", type=Path, help="Optional local CSV containing aggregate monthly returns only")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    factors, filings, filing_audit = read_inputs(args.archive)
    original = baseline(args.baseline, factors)
    trading_calendar = None
    if args.wrds:
        link_path = args.wrds_links or (args.wrds / "wrds_ccm_links.csv.gz")
        monthly, links = read_wrds(args.wrds), read_links(link_path)
        trading_calendar = monthly[["month", "date"]].drop_duplicates().set_index("month")["date"]
        if not trading_calendar.index.is_unique:
            raise ValueError("WRDS holding months must share a common market close")
    archive_results, archive_audit = compare(*read_archive(args.archive, trading_calendar), factors, filings, "archive")
    results = {"original": original, **archive_results}
    diagnostics = {"filings": filing_audit, "archive": archive_audit}
    if args.wrds:
        wrds_results, wrds_audit = compare(monthly, links, factors, filings, "wrds", WRDS_FIRST_HOLD)
        results.update(wrds_results)
        diagnostics["wrds"] = wrds_audit
        if args.check_complete_returns:
            complete_results, complete_audit = compare(monthly, links, factors, filings, "wrds-complete", WRDS_FIRST_HOLD,
                                                       only_complete_signal_returns=True)
            results["wrds-complete-12m"] = complete_results["wrds-complete-12m"]
            diagnostics["wrds_complete_return_sensitivity"] = complete_audit
        if args.name_links:
            name_links = read_links(args.name_links)
            name_results, name_audit = compare(monthly, name_links, factors, filings, "wrds-name")
            results.update(name_results)
            diagnostics["wrds_name_link_sensitivity"] = name_audit

    primary_runs = ["original", "archive-1m", "archive-12m"]
    if args.wrds:
        primary_runs.append("wrds-12m")
    common = results["original"].dropna(subset=["R_bench", "R_tilt"]).index
    for run in primary_runs[1:]:
        common = common.intersection(results[run].dropna(subset=["R_bench", "R_tilt"]).index)
    output = {
        "baseline_clock_warning": "Original dates are nominal holding labels, with many returns realized in other months.",
        "diagnostics": diagnostics,
        "full_period": {name: performance(data) for name, data in results.items()},
        "common_window_2008_2024": {name: performance(data.loc[WRDS_FIRST_HOLD:]) for name, data in results.items()},
        "common_months": {name: performance(data.reindex(common)) for name, data in results.items()},
        "subperiods": {
            name: {"2008-2015": performance(data.loc["2008-01":"2015-12"]),
                   "2016-2024": performance(data.loc["2016-01":])}
            for name, data in results.items()
            if name != "original"
        },
        "missing_outcome_zero_return_sensitivity": {
            name: performance(data[["R_bench_cash_missing", "R_tilt_cash_missing", "rf"]]
                              .rename(columns={"R_bench_cash_missing": "R_bench", "R_tilt_cash_missing": "R_tilt"}))
            for name, data in results.items() if name != "original"
        },
        "developed_four_factor_excess_regressions_hac3": {
            name: regress_performance(data.loc[WRDS_FIRST_HOLD:], factors)
            for name, data in results.items() if name.startswith("wrds")
        },
    }
    if args.wrds:
        output["matched_wrds_momentum"] = matched_wrds_momentum(results)
    args.out.write_text(json.dumps(clean_json(output), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.series_out:
        pd.concat({name: data[["R_bench", "R_tilt", "rf"]] for name, data in results.items()},
                  names=["run", "month"]).to_csv(args.series_out)
    print(f"Saved {args.out.name}, {len(results)} variants, {len(common)} common calendar labels")


if __name__ == "__main__":
    main()

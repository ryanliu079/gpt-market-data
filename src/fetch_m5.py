"""Pull the extra LSEG inputs for M5, one Parquet file per ticker per dataset.

Needs Workspace open and signed in, and LSEG_APP_KEY in .env (see fetch_lseg.py).

Usage (from the repo root):
    uv run python src/fetch_m5.py --datasets iv earnings          # stage 1
    uv run python src/fetch_m5.py --datasets fundamentals estimates short   # stage 2
    uv run python src/fetch_m5.py --datasets iv --rics AAPL.OQ JPM.N        # a few names

Output: data/m5/<dataset>/<ric>.parquet, plus _summary.csv and _failed.json per
dataset. All gitignored. Only coverage is printed, never values. Files already
on disk are skipped, so an interrupted pull can simply be run again.

What each dataset is, and the leakage rule that M5 must apply to it
(found in the test pull of 2026-12-02):

iv            At-the-money implied volatility, 30/60/90 days, calls and puts.
              History starts 2006-05-08. Only stocks still listed have it: the
              instrument code is "<ticker>ATMIV.U" and delisted ones are gone.
              Rule: the value for day t is known at the close of day t.
earnings      Quarterly EPS: report date, period end, actual, mean estimate,
              surprise. From 1995. The report date is the ACTUAL date, not the
              date scheduled in advance (LSEG returns no historical expected
              date). Rule: "earnings tomorrow" built from it is a mild look-ahead;
              surprise and actual enter the day after the report date.
fundamentals  Quarterly revenue, net income, total assets, with the original
              announcement date-time. From 1995, including delisted stocks.
              Rule: a figure enters from its announcement date, never its
              period end. Rows without an announcement date cannot be used.
estimates     Mean EPS estimate for the next fiscal year and the number of
              estimates, one row per date the mean changed. From 1995.
              Rule: value at day t is known at the close of day t.
short         Short interest, % of float, days to cover. From 1995, stocks
              still listed only. The date is the SETTLEMENT date (mid-month and
              month-end). Rule: exchanges publish about 8 business days later,
              so lag every row by at least 10 trading days.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_lseg import ROOT, open_session

M5_DIR = ROOT / "data" / "m5"
START, IV_START = "1995-01-01", "2006-01-01"
QUARTERLY = {"Period": "FQ0", "Frq": "FQ"}


def _get_data(ld, ric, fields, params, names, end):
    df = ld.get_data(ric, fields, {"SDate": START, "EDate": end, **params})
    if df is None or df.empty:
        raise ValueError("no data returned")
    df = df.drop(columns=["Instrument"])
    if len(df.columns) != len(names):
        raise ValueError(f"expected {len(names)} columns, got {list(df.columns)}")
    df.columns = names
    return df.replace("", pd.NA)


def fetch_iv(ld, ric, end):
    if "^" in ric:
        raise ValueError("delisted: no implied-volatility instrument")
    code = ric.split(".")[0] + "ATMIV.U"
    fields = ["30D_A_IM_C", "30D_A_IM_P", "60D_A_IM_C", "60D_A_IM_P", "90D_A_IM_C", "90D_A_IM_P"]
    raw = ld.get_history(universe=code, fields=fields, interval="daily", start=IV_START, end=end)
    if raw is None or raw.empty:
        raise ValueError("no data returned")
    df = raw.apply(pd.to_numeric, errors="coerce")
    df.columns = ["iv30_call", "iv30_put", "iv60_call", "iv60_put", "iv90_call", "iv90_put"]
    df.insert(0, "date", pd.to_datetime(raw.index))
    return df.dropna(how="all", subset=df.columns[1:]).reset_index(drop=True)


def fetch_earnings(ld, ric, end):
    df = _get_data(ld, ric,
                   ["TR.EPSActValue.date", "TR.EPSActValue.periodenddate", "TR.EPSActValue",
                    "TR.EPSMeanEstimate", "TR.EPSActSurprise"],
                   QUARTERLY, ["report_date", "period_end", "eps_actual", "eps_mean_estimate", "eps_surprise"], end)
    df = df.dropna(subset=["report_date"])
    return _dates(df, ["report_date", "period_end"]).drop_duplicates("report_date")


def fetch_fundamentals(ld, ric, end):
    df = _get_data(ld, ric,
                   ["TR.F.TotRevenue.date", "TR.F.TotRevenue", "TR.F.NetIncAfterTax", "TR.F.TotAssets",
                    "TR.F.OriginalAnnouncementDate"],
                   QUARTERLY, ["period_end", "revenue", "net_income", "total_assets", "announced"], end)
    df = df.dropna(subset=["period_end"]).dropna(how="all", subset=["revenue", "net_income", "total_assets"])
    return _dates(df, ["period_end", "announced"]).drop_duplicates("period_end")


def fetch_estimates(ld, ric, end):
    df = _get_data(ld, ric, ["TR.EPSMean.date", "TR.EPSMean", "TR.EPSNumIncEstimates"],
                   {"Frq": "D", "Period": "FY1"}, ["date", "eps_mean_fy1", "n_estimates"], end)
    df = df.dropna(subset=["date", "eps_mean_fy1"])
    return _dates(df, ["date"]).drop_duplicates("date")  # one row per change


def fetch_short(ld, ric, end):
    if "^" in ric:
        raise ValueError("delisted: no short-interest history")
    df = _get_data(ld, ric,
                   ["TR.ShortInterest.date", "TR.ShortInterest", "TR.ShortInterestPct", "TR.ShortInterestDTC"],
                   {"Frq": "D"}, ["settlement_date", "short_interest", "short_pct_float", "days_to_cover"], end)
    df = _dates(df.dropna(subset=["settlement_date", "short_interest"]), ["settlement_date"])
    changed = df["short_interest"].ne(df["short_interest"].shift())  # the daily series repeats each figure
    return df[changed]


def _dates(df, cols):
    df = df.copy()
    for c in cols:
        df[c] = pd.to_datetime(df[c], errors="coerce", utc=True).dt.tz_localize(None)
    for c in df.columns.difference(cols):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if df.empty:
        raise ValueError("no usable rows")
    return df.sort_values(cols[0]).reset_index(drop=True)


DATASETS = {"iv": fetch_iv, "earnings": fetch_earnings, "fundamentals": fetch_fundamentals,
            "estimates": fetch_estimates, "short": fetch_short}


def coverage(ric, df) -> dict:
    d = df.iloc[:, 0]
    return {"ric": ric, "rows": len(df), "first": d.min().date(), "last": d.max().date(),
            "nonnull_frac": round(float(df.iloc[:, 1:].notna().mean().mean()), 3)}


def pull(ld, name, rics, end, refetch=False):
    out = M5_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    rows, failed, skipped = [], [], 0
    for i, ric in enumerate(rics, 1):
        path = out / f"{ric}.parquet"
        if path.exists() and not refetch:
            skipped += 1
            continue
        for attempt in range(3):
            try:
                df = DATASETS[name](ld, ric, end)
                df.to_parquet(path, index=False)
                rows.append(coverage(ric, df))
                break
            except ValueError as e:      # no data: retrying will not help
                failed.append((ric, str(e)[:160]))
                break
            except Exception as e:       # network or server trouble: wait and retry
                if attempt == 2:
                    failed.append((ric, f"{type(e).__name__}: {str(e)[:160]}"))
                else:
                    time.sleep(10 * (attempt + 1))
        if i % 100 == 0:
            print(f"[{name}] {i}/{len(rics)} done, {len(rows)} saved, {len(failed)} without data", flush=True)

    if rows:
        summary = out / "_summary.csv"
        pd.DataFrame(rows).to_csv(summary, index=False, mode="a", header=not summary.exists())
    (out / "_failed.json").write_text(json.dumps(failed, indent=1))
    delisted_ok = sum("^" in r["ric"] for r in rows)
    print(f"[{name}] saved {len(rows)} ({delisted_ok} delisted), {skipped} already present, "
          f"{len(failed)} without data, of {len(rics)}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--datasets", nargs="+", choices=list(DATASETS), required=True)
    p.add_argument("--rics", nargs="+", default=None, help="default: the whole S&P 500 universe")
    p.add_argument("--end", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    p.add_argument("--refetch", action="store_true")
    a = p.parse_args()

    rics = a.rics or pd.read_parquet(ROOT / "data" / "universe" / "sp500.parquet")["ric"].tolist()
    ld = open_session()
    try:
        for name in a.datasets:
            pull(ld, name, rics, a.end, a.refetch)
    finally:
        ld.close_session()


if __name__ == "__main__":
    main()

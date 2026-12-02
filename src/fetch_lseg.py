"""Pull daily closes from LSEG and store one Parquet file per ticker.

Needs Workspace open and signed in on this machine, and LSEG_APP_KEY in .env.

Usage (from the repo root):
    uv run python src/fetch_lseg.py --check          # one small test pull, saves nothing
    uv run python src/fetch_lseg.py                  # the 12-ETF sanity-check set
    uv run python src/fetch_lseg.py --rics AAPL.O MSFT.O
    uv run python src/fetch_lseg.py --universe sp500 # S&P 500, past and present

Raw data goes to data/raw/ (gitignored). Only summary statistics are printed,
never the prices themselves.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

# 11 SPDR sector ETFs plus SPY. ".P" is NYSE Arca.
# XLRE starts in 2015 and XLC in 2018, so those two have shorter histories.
ETF_RICS = [
    "SPY.P", "XLB.P", "XLE.P", "XLF.P", "XLI.P", "XLK.P",
    "XLP.P", "XLU.P", "XLV.P", "XLY.P", "XLRE.P", "XLC.P",
]

# Daily close. LSEG applies split/capital-change adjustments by default.
DEFAULT_FIELD = "TRDPRC_1"


def open_session():
    import lseg.data as ld

    load_dotenv(ROOT / ".env")
    key = os.environ.get("LSEG_APP_KEY", "").strip()
    if not key:
        sys.exit(
            "LSEG_APP_KEY is not set. Copy .env.example to .env and paste your "
            "app key (Workspace > APPKEY)."
        )
    ld.open_session(app_key=key)
    return ld


def fetch_one(ld, ric: str, field: str, start: str, end: str | None) -> pd.DataFrame:
    """Return a tidy frame with columns [date, ric, close], sorted by date."""
    raw = ld.get_history(universe=ric, fields=[field], interval="daily", start=start, end=end)
    if raw is None or raw.empty:
        raise ValueError("no data returned")
    close = pd.to_numeric(raw.iloc[:, 0], errors="coerce")
    df = pd.DataFrame({"date": pd.to_datetime(raw.index), "ric": ric, "close": close.to_numpy()})
    df = df.dropna(subset=["close"]).sort_values("date").reset_index(drop=True)
    return df


def sp500_universe(ld, since: str, until: str) -> pd.DataFrame:
    """Every RIC that has been in the S&P 500 between `since` and `until`.

    Union of today's constituents and every joiner or leaver in the period.
    Delisted names come back with LSEG's "^" suffix (e.g. "XYZ.N^F09") and
    their price history is still available under that code.
    """
    current = ld.get_data("0#.SPX", ["TR.RIC"])["RIC"].dropna()
    events = ld.get_data(
        ".SPX",
        ["TR.IndexJLConstituentChangeDate", "TR.IndexJLConstituentRIC", "TR.IndexJLConstituentRIC.change"],
        {"SDate": since, "EDate": until, "IC": "B"},
    )
    changed = events["Constituent RIC"].dropna()
    current, changed = set(current) - {""}, set(changed) - {""}
    rics = sorted(current | changed)
    return pd.DataFrame({
        "ric": rics,
        "current": [r in current for r in rics],
        "delisted": ["^" in r for r in rics],
    })


def fetch_with_retry(ld, ric, field, start, end, tries: int = 3) -> pd.DataFrame:
    for attempt in range(tries):
        try:
            return fetch_one(ld, ric, field, start, end)
        except ValueError:
            raise  # "no data returned" will not improve on retry
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(5 * (attempt + 1))


def summarise(df: pd.DataFrame) -> dict:
    """Quality checks that reveal problems without printing any prices."""
    r = np.log(df["close"]).diff().dropna()
    gaps = df["date"].diff().dt.days.dropna()
    return {
        "rows": len(df),
        "start": df["date"].iloc[0].date(),
        "end": df["date"].iloc[-1].date(),
        "dup_dates": int(df["date"].duplicated().sum()),
        "nonpos": int((df["close"] <= 0).sum()),
        "max_gap_days": int(gaps.max()) if len(gaps) else 0,
        "max_abs_logret": round(float(r.abs().max()), 3) if len(r) else float("nan"),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rics", nargs="+", default=ETF_RICS, help="RICs to pull (default: ETF set)")
    p.add_argument("--field", default=DEFAULT_FIELD)
    p.add_argument("--start", default="2005-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--out", type=Path, default=RAW_DIR)
    p.add_argument("--check", action="store_true", help="test the connection with SPY only; save nothing")
    p.add_argument("--universe", choices=["sp500"], default=None,
                   help="pull a whole index, past and present members, into data/raw_<universe>/")
    p.add_argument("--refetch", action="store_true", help="pull again even if the file exists")
    args = p.parse_args()
    # Without an explicit end date LSEG returns only the latest 20 points.
    if args.end is None:
        args.end = pd.Timestamp.today().strftime("%Y-%m-%d")

    ld = open_session()
    try:
        if args.check:
            df = fetch_one(ld, "SPY.P", args.field, "2024-01-01", "2024-03-31")
            print("Connection OK:", summarise(df))
            return

        quiet = args.universe is not None
        if args.universe == "sp500":
            if args.out == RAW_DIR:
                args.out = ROOT / "data" / "raw_sp500"
            uni = sp500_universe(ld, args.start, args.end)
            (ROOT / "data" / "universe").mkdir(parents=True, exist_ok=True)
            uni.to_parquet(ROOT / "data" / "universe" / "sp500.parquet", index=False)
            args.rics = uni["ric"].tolist()
            print(f"S&P 500 universe: {len(uni)} names, {int(uni['current'].sum())} current, "
                  f"{int(uni['delisted'].sum())} delisted", flush=True)

        args.out.mkdir(parents=True, exist_ok=True)
        rows, failed, skipped = [], [], 0
        for i, ric in enumerate(args.rics, 1):
            path = args.out / f"{ric}.parquet"
            if path.exists() and not args.refetch:
                skipped += 1
                continue
            try:
                df = fetch_with_retry(ld, ric, args.field, args.start, args.end)
            except Exception as e:  # keep going; report at the end
                failed.append((ric, str(e)[:200]))
                if not quiet:
                    print(f"FAILED {ric}: {e}")
                continue
            df.to_parquet(path, index=False)
            rows.append({"ric": ric, **summarise(df)})
            if quiet and i % 100 == 0:
                print(f"{i}/{len(args.rics)} done, {len(failed)} failed", flush=True)

        if rows:
            table = pd.DataFrame(rows)
            if quiet:  # too long to print: save it, show the aggregate
                table.to_csv(args.out / "_summary.csv", index=False,
                             mode="a", header=not (args.out / "_summary.csv").exists())
                print(table[["rows", "max_gap_days", "max_abs_logret"]].describe().round(3).to_string())
            else:
                print(table.to_string(index=False))
        (args.out / "_failed.json").write_text(json.dumps(failed, indent=1))
        print(f"\nSaved {len(rows)} of {len(args.rics)} tickers to {args.out} "
              f"({skipped} already present, {len(failed)} failed)")
        if failed and not quiet:
            sys.exit(f"{len(failed)} failed: {[r for r, _ in failed]}")
    finally:
        ld.close_session()


if __name__ == "__main__":
    main()

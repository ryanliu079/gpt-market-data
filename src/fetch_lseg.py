"""Pull daily closes from LSEG and store one Parquet file per ticker.

Needs Workspace open and signed in on this machine, and LSEG_APP_KEY in .env.

Usage (from the repo root):
    uv run python src/fetch_lseg.py --check          # one small test pull, saves nothing
    uv run python src/fetch_lseg.py                  # the 12-ETF sanity-check set
    uv run python src/fetch_lseg.py --rics AAPL.O MSFT.O

Raw data goes to data/raw/ (gitignored). Only summary statistics are printed,
never the prices themselves.
"""

import argparse
import os
import sys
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

        args.out.mkdir(parents=True, exist_ok=True)
        rows, failed = [], []
        for ric in args.rics:
            try:
                df = fetch_one(ld, ric, args.field, args.start, args.end)
            except Exception as e:  # keep going; report at the end
                failed.append((ric, str(e)))
                print(f"FAILED {ric}: {e}")
                continue
            df.to_parquet(args.out / f"{ric}.parquet", index=False)
            rows.append({"ric": ric, **summarise(df)})

        if rows:
            print(pd.DataFrame(rows).to_string(index=False))
        print(f"\nSaved {len(rows)} of {len(args.rics)} tickers to {args.out}")
        if failed:
            sys.exit(f"{len(failed)} failed: {[r for r, _ in failed]}")
    finally:
        ld.close_session()


if __name__ == "__main__":
    main()

"""M5 stage 2: the one-month target and the slow inputs that belong with it.

Target (row = stock, day t):
    m21   the return over the next 21 trading days of the same series,
          log(P_{t+21} / P_t), divided by sigma_{t+1} * sqrt(21) (the
          tokeniser's past-only volatility forecast made at the close of t),
          then clipped and binned exactly like the daily tokens. -1 (no target)
          when the 21 days leave the series or cross into another split, so no
          train target uses validation returns and no validation target uses
          test returns.
    m21x  the same, market-relative: from each stock's 21-day log return,
          subtract the equal-weighted mean of the 21-day log returns of all
          stocks with a target on that date, then scale by sigma_{t+1}*sqrt(21).
          Revisions, surprises and short interest are known to predict how a
          stock does against other stocks, not where the market goes, and the
          raw one-month return is dominated by the market.

Inputs, each known at the close of day t:
    rev     analyst estimate revisions (data/m5/estimates, FY1 mean EPS):
            rev21, rev63  sum of daily changes in the mean estimate over the
                          last 21 / 63 trading days, divided by the close on t.
                          The estimate is taken as of day t-1 (a change dated t
                          enters on t+1). Changes in the 5 trading days from a
                          fiscal-year-end report are left out: that is where
                          FY1 rolls to the next year and jumps for no news.
            n_est         log(1 + number of estimates).
            has_est       1 if the stock has an estimate.
    surp    the last earnings surprise (data/m5/earnings), from the day after
            the report date, like earn_since:
            surp_pct      sign(s) * log(1 + |s|), s = surprise in percent.
            surp_px       (actual - mean estimate) / close on day t.
            has_surp      1 once there is a past report with a surprise.
    short   short interest (data/m5/short, stocks still listed only). Rows are
            dated by settlement; exchanges publish about 8 business days later,
            so a row enters 14 calendar days after settlement:
            short_pct     log(short interest as % of float).
            short_chg     log change in short interest since the previous release.
            dtc           log(days to cover).
            has_short     1 if a release is available.
    fund    quarterly fundamentals (data/m5/fundamentals), from the trading day
            after the original announcement (rows without one are dropped):
            sales_g       log(revenue / revenue four quarters earlier).
            roa           net income over the last four quarters / total assets.
            has_fund      1 if a figure is available.

Fiscal-year end: for each stock, the quarter-end month whose reports are
followed by the largest typical jump in the FY1 estimate. This is a fixed,
publicly known property of the company, not a return.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m5_features import M5_DIR, RAW_DIR, _tok_config, sigma_next
from tokenise import bin_z

HORIZON = 21
SHORT_LAG_DAYS = 14
ROLL_WINDOW = 5

REV_COLS = ["rev21", "rev63", "n_est", "has_est"]
SURP_COLS = ["surp_pct", "surp_px", "has_surp"]
SHORT_COLS = ["short_pct", "short_chg", "dtc", "has_short"]
FUND_COLS = ["sales_g", "roa", "has_fund"]
FLAGS = {"has_est", "has_surp", "has_short", "has_fund"}


def _closes(rows: pd.DataFrame, ric: str) -> np.ndarray:
    raw = pd.read_parquet(RAW_DIR / f"{ric}.parquet").set_index("date")["close"]
    return raw.reindex(pd.DatetimeIndex(rows["date"])).to_numpy(np.float64)


def month_target(df: pd.DataFrame, tokens: str, horizon: int = HORIZON, relative: bool = False):
    """(z_month, token_month) per row; token -1 where there is no valid target."""
    cfg = _tok_config(tokens)
    s_next = sigma_next(df, tokens)
    r21 = np.full(len(df), np.nan)
    for ric, idx in df.groupby("ric", sort=False).indices.items():
        rows = df.iloc[idx]
        logp = np.log(_closes(rows, ric))
        seg, split = rows["segment"].to_numpy(), rows["split"].to_numpy()
        n = len(idx)
        if n <= horizon:
            continue
        a, b = np.arange(n - horizon), np.arange(horizon, n)
        ok = (seg[a] == seg[b]) & (split[a] == split[b])
        r = logp[b] - logp[a]
        r21[idx[a[ok]]] = r[ok]
    if relative:
        r21 = r21 - pd.Series(r21).groupby(df["date"].to_numpy()).transform("mean").to_numpy()
    zm = r21 / (s_next * np.sqrt(horizon))
    valid = np.isfinite(zm)
    tok = np.full(len(df), -1, dtype=np.int64)
    tok[valid] = bin_z(zm[valid], cfg.vocab_size, cfg.clip)
    return zm, tok


def _asof(event_dates: np.ndarray, values: np.ndarray, dates: np.ndarray, strict: bool = True):
    """Value of the last event dated before (strict) or on each date; index -1 if none."""
    k = np.searchsorted(event_dates, dates, side="left" if strict else "right") - 1
    out = np.where(k >= 0, values[np.clip(k, 0, None)], np.nan)
    return out, k


def fiscal_year_end_month(est: pd.DataFrame, rep: pd.DataFrame) -> int | None:
    """Quarter-end month (1-12) after whose reports the FY1 estimate jumps most."""
    if est.empty or rep.empty:
        return None
    d, v = est["date"].to_numpy(), est["eps_mean_fy1"].to_numpy(np.float64)
    jumps = {}
    for rd, pe in zip(rep["report_date"].dt.normalize(), rep["period_end"]):
        if pd.isna(pe):
            continue
        before, _ = _asof(d, v, np.array([rd.to_datetime64()]), strict=True)
        after, _ = _asof(d, v, np.array([(rd + pd.Timedelta(days=10)).to_datetime64()]), strict=False)
        if np.isfinite(before[0]) and np.isfinite(after[0]) and before[0] != 0:
            jumps.setdefault(pe.month, []).append(abs(after[0] / before[0] - 1))
    jumps = {m: np.median(j) for m, j in jumps.items() if len(j) >= 2}
    return max(jumps, key=jumps.get) if jumps else None


def revision_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=df.index, columns=REV_COLS)
    out["has_est"] = 0.0
    for ric, idx in df.groupby("ric", sort=False).indices.items():
        path = M5_DIR / "estimates" / f"{ric}.parquet"
        if not path.exists():
            continue
        est = pd.read_parquet(path).dropna(subset=["eps_mean_fy1"]).sort_values("date")
        if est.empty:
            continue
        rep_path = M5_DIR / "earnings" / f"{ric}.parquet"
        rep = pd.read_parquet(rep_path) if rep_path.exists() else pd.DataFrame(columns=["report_date", "period_end"])
        rows = df.iloc[idx]
        dates = rows["date"].to_numpy()
        eps, k = _asof(est["date"].to_numpy(), est["eps_mean_fy1"].to_numpy(np.float64), dates, strict=True)
        n_est, _ = _asof(est["date"].to_numpy(), est["n_estimates"].to_numpy(np.float64), dates, strict=True)
        seg = rows["segment"].to_numpy()
        same = np.concatenate([[False], seg[1:] == seg[:-1]])
        d = np.where(same, np.diff(eps, prepend=np.nan), np.nan)
        d = np.where(np.isfinite(d), d, 0.0)
        # drop the FY1 roll: changes in the ROLL_WINDOW trading days from a fiscal-year-end report
        fy = fiscal_year_end_month(est, rep)
        if fy is not None:
            fy_reports = rep.loc[rep["period_end"].dt.month == fy, "report_date"].dt.normalize().to_numpy()
            start = np.searchsorted(dates, fy_reports, side="left")
            for s in start[start < len(dates)]:
                d[s:s + ROLL_WINDOW] = 0.0
        close = _closes(rows, ric)
        has = k >= 0
        csum = pd.Series(d).groupby(seg).cumsum().to_numpy()
        for j, w in enumerate((21, 63)):
            lagged = pd.Series(csum).groupby(seg).shift(w).fillna(0.0).to_numpy()
            out.iloc[idx, j] = np.where(has, (csum - lagged) / close, np.nan)
        out.iloc[idx, 2] = np.where(has, np.log1p(n_est), np.nan)
        out.iloc[idx, 3] = has.astype(float)
    return out


def surprise_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=df.index, columns=SURP_COLS)
    out["has_surp"] = 0.0
    for ric, idx in df.groupby("ric", sort=False).indices.items():
        path = M5_DIR / "earnings" / f"{ric}.parquet"
        if not path.exists():
            continue
        rep = pd.read_parquet(path).dropna(subset=["report_date", "eps_surprise"])
        rep = rep.assign(day=rep["report_date"].dt.normalize()).sort_values("day").drop_duplicates("day", keep="last")
        if rep.empty:
            continue
        rows = df.iloc[idx]
        dates = rows["date"].to_numpy()
        ev = rep["day"].to_numpy()
        s, k = _asof(ev, rep["eps_surprise"].to_numpy(np.float64), dates, strict=True)
        diff = (rep["eps_actual"].astype(float) - rep["eps_mean_estimate"].astype(float)).to_numpy()
        dpx, _ = _asof(ev, diff, dates, strict=True)
        out.iloc[idx, 0] = np.sign(s) * np.log1p(np.abs(s))
        out.iloc[idx, 1] = dpx / _closes(rows, ric)
        out.iloc[idx, 2] = (k >= 0).astype(float)
    return out


def short_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=df.index, columns=SHORT_COLS)
    out["has_short"] = 0.0
    for ric, idx in df.groupby("ric", sort=False).indices.items():
        path = M5_DIR / "short" / f"{ric}.parquet"
        if not path.exists():
            continue
        sh = pd.read_parquet(path).dropna(subset=["settlement_date", "short_interest"]).sort_values("settlement_date")
        if sh.empty:
            continue
        avail = (sh["settlement_date"] + pd.Timedelta(days=SHORT_LAG_DAYS)).to_numpy()
        si = sh["short_interest"].to_numpy(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            chg = np.log(si / np.concatenate([[np.nan], si[:-1]]))
            pct = np.log(sh["short_pct_float"].to_numpy(np.float64))
            dtc = np.log(sh["days_to_cover"].astype(float).to_numpy())
        dates = df["date"].iloc[idx].to_numpy()
        for j, v in enumerate((pct, chg, dtc)):
            val, k = _asof(avail, np.where(np.isfinite(v), v, np.nan), dates, strict=False)
            out.iloc[idx, j] = val
        out.iloc[idx, 3] = (k >= 0).astype(float)
    return out


def fundamental_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=df.index, columns=FUND_COLS)
    out["has_fund"] = 0.0
    for ric, idx in df.groupby("ric", sort=False).indices.items():
        path = M5_DIR / "fundamentals" / f"{ric}.parquet"
        if not path.exists():
            continue
        f = pd.read_parquet(path).sort_values("period_end").reset_index(drop=True)
        rev = f["revenue"].astype(float)
        ni = f["net_income"].astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            f["sales_g"] = np.log((rev / rev.shift(4)).to_numpy())
            f["roa"] = ni.rolling(4, min_periods=4).sum().to_numpy() / f["total_assets"].astype(float).to_numpy()
        f = f.dropna(subset=["announced"])
        # enter on the first day after the announcement date (it may be after the close)
        f = f.assign(day=f["announced"].dt.normalize()).sort_values("day").drop_duplicates("day", keep="last")
        if f.empty:
            continue
        dates = df["date"].iloc[idx].to_numpy()
        ev = f["day"].to_numpy()
        for j, c in enumerate(("sales_g", "roa")):
            v = f[c].to_numpy(np.float64)
            out.iloc[idx, j] = _asof(ev, np.where(np.isfinite(v), v, np.nan), dates, strict=True)[0]
        out.iloc[idx, 2] = (_asof(ev, np.ones(len(ev)), dates, strict=True)[1] >= 0).astype(float)
    return out


STAGE2 = {"rev": revision_features, "surp": surprise_features, "short": short_features,
          "fund": fundamental_features}


def write_target(dataset: str, tokens: str, target: str) -> None:
    """Add a one-month target to an existing dataset (its features are unchanged)."""
    from dataset import load_tokens
    root = M5_DIR.parent
    df = load_tokens(tokens)
    y = month_target(df, tokens, relative=(target == "m21x"))[1]
    out = root / dataset
    for split in ["train", "val"]:
        ys = y[(df["split"] == split).to_numpy()].astype(np.int16)
        assert len(ys) == len(np.memmap(out / f"{split}.bin", dtype=np.uint16, mode="r"))
        ys.tofile(out / f"{split}_y_{target}.bin")
    np.save(out / f"all_y_{target}.npy", y.astype(np.int16))
    print(f"{dataset}: {target} targets train {int(((y >= 0) & (df['split'] == 'train')).sum()):,}, "
          f"val {int(((y >= 0) & (df['split'] == 'val')).sum()):,}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="add a one-month target to built datasets")
    p.add_argument("--tokens", default="sp500_v256")
    p.add_argument("--target", default="m21x", choices=["m21", "m21x"])
    p.add_argument("datasets", nargs="+")
    a = p.parse_args()
    for d in a.datasets:
        write_target(d, a.tokens, a.target)

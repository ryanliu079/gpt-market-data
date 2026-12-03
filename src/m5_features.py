"""M5 stage 1 inputs: option implied volatility and earnings timing.

Every feature on day t uses only what is known at the close of day t, and is
fed alongside the token of day t to predict the token of day t+1.

Implied volatility (data/m5/iv, at-the-money, stocks still listed, from 2006):
    iv_rv    log(iv30 / (sigma_{t+1} * sqrt(252))): option-implied volatility
             against the tokeniser's own past-only forecast for day t+1.
             Tokens are returns divided by that forecast, so this is the
             market's view of how wide the next token will be.
    iv_term  log(iv30 / iv90): short-dated options get dearer ahead of events.
    iv_chg   log(iv30_t / iv30_{t-1}): a jump in implied volatility.
    has_iv   1 if the stock has an implied-volatility value for day t.
    (iv30 and iv90 are the mean of call and put; a value is carried forward at
    most 3 trading days.)

Earnings (data/m5/earnings, actual report dates from 1995):
    earn_since  calendar days since the last report dated before day t, / 91.
                Reports dated t itself are excluded: an after-close report is
                not known at the close of t.
    earn_due    exp(-((days_since - 91) / 7)^2): close to 1 when the next
                quarterly report is due (reports are 89-94 days apart in the
                middle half of all gaps).
    has_earn    1 once the stock has a past report.
    earn_next   ORACLE, not leak-free: 1 if a report is dated t or t+1, so the
                move from t to t+1 contains the announcement. LSEG has no
                historical scheduled dates, so this uses actual dates and only
                shows what scheduled dates would be worth. Never a result.

sigma_{t+1} is rebuilt from raw closes exactly as tokenise.py builds sigma_t,
and the rebuilt z is checked against the token table.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokenise import TokeniserConfig, ewma_sigma

ROOT = Path(__file__).resolve().parent.parent
M5_DIR = ROOT / "data" / "m5"
RAW_DIR = ROOT / "data" / "raw_sp500"
IV_FFILL = 3
EARN_CYCLE, EARN_WIDTH = 91.0, 7.0

IV_COLS = ["iv_rv", "iv_term", "iv_chg", "has_iv"]
EARN_COLS = ["earn_since", "earn_due", "has_earn"]
ORACLE_COLS = ["earn_next"]


def _tok_config(tokens: str) -> TokeniserConfig:
    cfg = json.loads((ROOT / "data" / "tokens" / f"{tokens}.json").read_text())["config"]
    return TokeniserConfig(**cfg)


def sigma_next(df: pd.DataFrame, tokens: str) -> np.ndarray:
    """Past-only volatility forecast for day t+1, for every row (ric, date t) of df.

    sigma_{t+1}^2 = lam * sigma_t^2 + (1 - lam) * r_t^2, which uses r up to day t.
    """
    cfg = _tok_config(tokens)
    out = np.full(len(df), np.nan)
    for ric, idx in df.groupby("ric", sort=False).indices.items():
        raw = pd.read_parquet(RAW_DIR / f"{ric}.parquet")
        dates = pd.DatetimeIndex(raw["date"])
        closes = raw["close"].to_numpy(np.float64)
        gap = np.diff(dates.values).astype("timedelta64[D]").astype(np.int64)
        cuts = np.concatenate([[0], np.where(gap > cfg.max_gap_days)[0] + 1, [len(dates)]])
        d_all, z_all, s_all = [], [], []
        for a, b in zip(cuts[:-1], cuts[1:]):
            p = closes[a:b]
            if len(p) < cfg.burn_in + 2:
                continue
            r = np.diff(np.log(p))
            s = ewma_sigma(r, cfg.ewma_lambda, cfg.burn_in)
            keep = np.isfinite(s) & (s > 0)
            s_next = np.sqrt(cfg.ewma_lambda * s ** 2 + (1 - cfg.ewma_lambda) * r ** 2)
            d_all.append(dates[a + 1:b][keep])
            z_all.append(r[keep] / s[keep])
            s_all.append(s_next[keep])
        rebuilt = pd.DataFrame({"date": np.concatenate(d_all), "z": np.concatenate(z_all),
                                "s": np.concatenate(s_all)}).set_index("date")
        rows = df.iloc[idx]
        m = rebuilt.reindex(rows["date"])
        if not np.allclose(m["z"].to_numpy(), rows["z"].to_numpy(), atol=1e-9):
            raise ValueError(f"{ric}: rebuilt z does not match the token table")
        out[idx] = m["s"].to_numpy()
    return out


def iv_features(df: pd.DataFrame, tokens: str) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=df.index, columns=IV_COLS)
    out["has_iv"] = 0.0
    s_next = sigma_next(df, tokens)
    for ric, idx in df.groupby("ric", sort=False).indices.items():
        path = M5_DIR / "iv" / f"{ric}.parquet"
        if not path.exists():
            continue
        iv = pd.read_parquet(path).set_index("date").astype(float) / 100.0  # percent -> fraction
        iv30 = iv[["iv30_call", "iv30_put"]].mean(axis=1)
        iv90 = iv[["iv90_call", "iv90_put"]].mean(axis=1)
        rows = df.iloc[idx]
        dates = pd.DatetimeIndex(rows["date"])
        # align on the stock's own trading days, carrying a value forward at most IV_FFILL days
        a30 = iv30.reindex(iv30.index.union(dates)).ffill(limit=IV_FFILL).reindex(dates).to_numpy()
        a90 = iv90.reindex(iv90.index.union(dates)).ffill(limit=IV_FFILL).reindex(dates).to_numpy()
        ok = np.isfinite(a30) & (a30 > 0) & np.isfinite(a90) & (a90 > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            prev = np.concatenate([[np.nan], a30[:-1]])
            same_seg = np.concatenate([[False], rows["segment"].to_numpy()[1:] == rows["segment"].to_numpy()[:-1]])
            out.iloc[idx, 0] = np.where(ok, np.log(a30 / (s_next[idx] * np.sqrt(252))), np.nan)
            out.iloc[idx, 1] = np.where(ok, np.log(a30 / a90), np.nan)
            out.iloc[idx, 2] = np.where(ok & same_seg & (prev > 0), np.log(a30 / prev), np.nan)
        out.iloc[idx, 3] = ok.astype(float)
    return out


def earnings_features(df: pd.DataFrame) -> pd.DataFrame:
    cols = EARN_COLS + ORACLE_COLS
    out = pd.DataFrame(np.nan, index=df.index, columns=cols)
    out[["has_earn", "earn_next"]] = 0.0
    for ric, idx in df.groupby("ric", sort=False).indices.items():
        path = M5_DIR / "earnings" / f"{ric}.parquet"
        if not path.exists():
            continue
        rep = np.sort(pd.read_parquet(path)["report_date"].dropna().dt.normalize().unique())
        if len(rep) == 0:
            continue
        dates = df["date"].iloc[idx].dt.normalize().to_numpy()
        # last report strictly before day t
        k = np.searchsorted(rep, dates, side="left") - 1
        has = k >= 0
        days = np.where(has, (dates - rep[np.clip(k, 0, None)]).astype("timedelta64[D]").astype(float), np.nan)
        out.iloc[idx, 0] = days / EARN_CYCLE
        out.iloc[idx, 1] = np.exp(-((days - EARN_CYCLE) / EARN_WIDTH) ** 2)
        out.iloc[idx, 2] = has.astype(float)
        # oracle: a report dated t or the stock's next trading day
        nxt = np.concatenate([dates[1:], dates[-1:] + np.timedelta64(1, "D")])
        on_t = np.isin(dates, rep)
        on_next = np.isin(nxt, rep)
        out.iloc[idx, 3] = (on_t | on_next).astype(float)
    return out

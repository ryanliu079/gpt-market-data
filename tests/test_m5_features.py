"""M5 stage 1 feature tests on synthetic files: timing, no look-ahead, alignment."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import m5_features as m5  # noqa: E402
from aux_features import shuffle_features, standardise  # noqa: E402
from tokenise import TokeniserConfig, tokenise_series  # noqa: E402


@pytest.fixture
def world(tmp_path, monkeypatch):
    """One stock with closes, implied volatility and two earnings reports."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2017-01-02", periods=500)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
    raw, m5dir, tok = tmp_path / "raw", tmp_path / "m5", tmp_path / "tokens"
    for d in [raw, m5dir / "iv", m5dir / "earnings", tok]:
        d.mkdir(parents=True)
    pd.DataFrame({"date": dates, "ric": "X.N", "close": closes}).to_parquet(raw / "X.N.parquet")
    iv = pd.DataFrame({"date": dates[100:450]})
    for c in ["iv30_call", "iv30_put", "iv60_call", "iv60_put", "iv90_call", "iv90_put"]:
        iv[c] = 20 + rng.uniform(0, 10, len(iv))
    iv.to_parquet(m5dir / "iv" / "X.N.parquet")
    reports = pd.DataFrame({"report_date": [dates[200], dates[263]], "period_end": [dates[180], dates[243]],
                            "eps_actual": [1.0, 1.1], "eps_mean_estimate": [1.0, 1.0], "eps_surprise": [0.0, 0.1]})
    reports.to_parquet(m5dir / "earnings" / "X.N.parquet")
    cfg = TokeniserConfig()
    (tok / "toy.json").write_text(json.dumps({"config": cfg.__dict__}))
    monkeypatch.setattr(m5, "RAW_DIR", raw)
    monkeypatch.setattr(m5, "M5_DIR", m5dir)
    monkeypatch.setattr(m5, "ROOT", tmp_path)
    (tmp_path / "data" / "tokens").mkdir(parents=True)
    (tmp_path / "data" / "tokens" / "toy.json").write_text(json.dumps({"config": cfg.__dict__}))
    df = tokenise_series(dates, closes, cfg)
    df.insert(0, "ric", "X.N")
    return df.reset_index(drop=True), dates, reports, m5dir


def test_sigma_next_is_next_days_scale(world):
    """sigma_{t+1} built on day t equals the sigma the tokeniser used on day t+1."""
    df, dates, *_ = world
    s = m5.sigma_next(df, "toy")
    r = np.diff(np.log(pd.read_parquet(m5.RAW_DIR / "X.N.parquet")["close"].to_numpy()))
    r_next = r[len(r) - len(df) + 1:]               # return of day t+1 for rows 0 .. n-2
    assert np.allclose(df["z"].to_numpy()[1:], r_next / s[:-1])


def test_earnings_excludes_report_dated_today(world):
    df, dates, reports, _ = world
    e = m5.earnings_features(df).set_index(df["date"])
    d0 = reports["report_date"][0]
    assert e.loc[d0, "has_earn"] == 0.0                 # the report on day t is not yet known
    nxt = dates[dates.get_loc(d0) + 1]
    assert e.loc[nxt, "has_earn"] == 1.0
    assert np.isclose(e.loc[nxt, "earn_since"] * m5.EARN_CYCLE, (nxt - d0).days)


def test_oracle_marks_day_before_and_day_of_report(world):
    df, dates, reports, _ = world
    e = m5.earnings_features(df).set_index(df["date"])
    d0 = reports["report_date"][0]
    i = dates.get_loc(d0)
    assert e.loc[dates[i - 1], "earn_next"] == 1.0
    assert e.loc[d0, "earn_next"] == 1.0
    assert e.loc[dates[i + 1], "earn_next"] == 0.0


def test_iv_no_lookahead(world):
    """Changing implied volatility after day t never changes a feature on day t or earlier."""
    df, dates, _, m5dir = world
    base = m5.iv_features(df, "toy")
    iv = pd.read_parquet(m5dir / "iv" / "X.N.parquet")
    cut = dates[300]
    iv.loc[iv["date"] > cut, ["iv30_call", "iv30_put", "iv90_call", "iv90_put"]] *= 3
    iv.to_parquet(m5dir / "iv" / "X.N.parquet")
    new = m5.iv_features(df, "toy")
    early = (df["date"] <= cut).to_numpy()
    assert np.allclose(base[early].fillna(-99), new[early].fillna(-99))


def test_iv_coverage_and_carry_forward(world):
    df, dates, _, m5dir = world
    f = m5.iv_features(df, "toy").set_index(df["date"])
    assert f.loc[dates[150], "has_iv"] == 1.0
    assert f.loc[dates[50], "has_iv"] == 0.0           # before the IV history starts
    assert f.loc[dates[452], "has_iv"] == 1.0          # carried forward up to 3 days
    assert f.loc[dates[455], "has_iv"] == 0.0


def test_flags_not_standardised_and_shuffled_together(world):
    df, *_ = world
    df["split"] = np.where(df.index < 300, "train", "val")
    f = pd.concat([m5.iv_features(df, "toy"), m5.earnings_features(df)[m5.EARN_COLS]], axis=1)
    s = standardise(f, (df["split"] == "train").to_numpy())
    assert set(np.unique(s["has_iv"])) <= {0.0, 1.0}
    sh = shuffle_features(df, s, seed=0)
    # a row with an implied-volatility value keeps all of it after shuffling
    assert ((sh["has_iv"] == 0) <= (sh["iv_rv"] == 0)).all()


def test_linear_returns_summary_no_lookahead():
    from linear_m5 import returns_summary
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"ric": np.repeat(["A", "B"], 200), "segment": 0,
                       "z": rng.normal(size=400)})
    base = returns_summary(df)
    df2 = df.copy()
    df2.loc[150:199, "z"] += 5.0          # stock A after row 149
    df2.loc[350:, "z"] += 5.0             # stock B after its row 149
    new = returns_summary(df2)
    early = np.r_[0:150, 200:350]
    assert np.allclose(base[early], new[early])

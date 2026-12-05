"""M5 stage 2 tests on synthetic files: one-month target, timing of slow inputs, scoring alignment."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import m5_features  # noqa: E402
import m5_stage2 as s2  # noqa: E402
from tokenise import TokeniserConfig, assign_split, tokenise_series  # noqa: E402


@pytest.fixture
def world(tmp_path, monkeypatch):
    """One stock from mid-2017 to 2019, so it spans the train/validation boundary."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2017-06-01", periods=600)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
    raw, m5dir = tmp_path / "raw", tmp_path / "m5"
    for d in [raw, *(m5dir / x for x in ["estimates", "earnings", "short", "fundamentals"])]:
        d.mkdir(parents=True)
    pd.DataFrame({"date": dates, "ric": "X.N", "close": closes}).to_parquet(raw / "X.N.parquet")
    cfg = TokeniserConfig()
    (tmp_path / "data" / "tokens").mkdir(parents=True)
    (tmp_path / "data" / "tokens" / "toy.json").write_text(json.dumps({"config": cfg.__dict__}))
    for mod in (m5_features, s2):
        monkeypatch.setattr(mod, "RAW_DIR", raw)
        monkeypatch.setattr(mod, "M5_DIR", m5dir)
    monkeypatch.setattr(m5_features, "ROOT", tmp_path)
    df = tokenise_series(dates, closes, cfg)
    df.insert(0, "ric", "X.N")
    df["split"] = assign_split(df["date"], cfg)
    return df.reset_index(drop=True), dates, closes, m5dir


def test_month_target_value_and_split_boundary(world):
    df, dates, closes, _ = world
    zm, tok = s2.month_target(df, "toy")
    sig = m5_features.sigma_next(df, "toy")
    logp = pd.Series(np.log(closes), index=dates).reindex(df["date"]).to_numpy()
    i = 10
    assert np.isclose(zm[i], (logp[i + 21] - logp[i]) / (sig[i] * np.sqrt(21)))
    split = df["split"].to_numpy()
    for j in np.flatnonzero(tok >= 0):
        assert split[j + 21] == split[j]            # no train target reaches into validation
    last_train = np.flatnonzero(split == "train")[-1]
    assert (tok[last_train - 20:last_train + 1] == -1).all()
    assert (tok[-21:] == -1).all()


def test_revisions_no_lookahead_and_lag(world):
    df, dates, _, m5dir = world
    est = pd.DataFrame({"date": dates[::5], "eps_mean_fy1": np.linspace(1, 2, len(dates[::5])),
                        "n_estimates": 10})
    est.to_parquet(m5dir / "estimates" / "X.N.parquet")
    base = s2.revision_features(df)
    cut = dates[300]
    est.loc[est["date"] >= cut, "eps_mean_fy1"] += 5.0       # a change dated on `cut` and after
    est.to_parquet(m5dir / "estimates" / "X.N.parquet")
    new = s2.revision_features(df)
    upto = (df["date"] <= cut).to_numpy()                     # a change dated t enters on t+1
    assert np.allclose(base[upto].fillna(-99), new[upto].fillna(-99))
    assert not np.allclose(base[~upto].fillna(-99), new[~upto].fillna(-99))


def test_revisions_drop_fiscal_year_roll(world):
    df, dates, _, m5dir = world
    # flat estimate, with a jump of +1 right after each December-quarter report (the FY1 roll)
    reports = [d for d in dates if d.month in (1, 4, 7, 10) and d.day <= 3]
    reports = pd.DatetimeIndex(reports).to_series().groupby(lambda d: (d.year, d.month)).first()
    pe = [pd.Timestamp(r.year, r.month, 1) - pd.Timedelta(days=1) for r in reports]
    pd.DataFrame({"report_date": reports.to_numpy(), "period_end": pe, "eps_actual": 1.0,
                  "eps_mean_estimate": 1.0, "eps_surprise": 0.0}).to_parquet(m5dir / "earnings" / "X.N.parquet")
    jump_days = [r for r, p in zip(reports, pe) if p.month == 12]
    eps = np.array([1.0 + sum(d > j for j in jump_days) for d in dates])
    pd.DataFrame({"date": dates, "eps_mean_fy1": eps, "n_estimates": 10}).to_parquet(
        m5dir / "estimates" / "X.N.parquet")
    f = s2.revision_features(df)
    assert np.nanmax(np.abs(f["rev63"])) == 0.0               # the roll is the only change, and it is removed


def test_surprise_excludes_report_dated_today(world):
    df, dates, _, m5dir = world
    d0 = dates[200]
    pd.DataFrame({"report_date": [d0 + pd.Timedelta(hours=16)], "period_end": [dates[180]], "eps_actual": [1.2],
                  "eps_mean_estimate": [1.0], "eps_surprise": [20.0]}).to_parquet(m5dir / "earnings" / "X.N.parquet")
    f = s2.surprise_features(df).set_index(df["date"])
    assert f.loc[d0, "has_surp"] == 0.0
    nxt = dates[201]
    assert f.loc[nxt, "has_surp"] == 1.0 and np.isclose(f.loc[nxt, "surp_pct"], np.log1p(20.0))


def test_short_interest_waits_for_publication(world):
    df, dates, _, m5dir = world
    settle = dates[300]
    pd.DataFrame({"settlement_date": [settle], "short_interest": [1000], "short_pct_float": [2.0],
                  "days_to_cover": [1.5]}).to_parquet(m5dir / "short" / "X.N.parquet")
    f = s2.short_features(df).set_index(df["date"])
    avail = settle + pd.Timedelta(days=s2.SHORT_LAG_DAYS)
    assert (f.loc[f.index < avail, "has_short"] == 0).all()
    assert (f.loc[f.index >= avail, "has_short"] == 1).all()


def test_fundamentals_enter_after_announcement(world):
    df, dates, _, m5dir = world
    pe = pd.date_range("2016-03-31", periods=10, freq="QE")
    ann = [p + pd.Timedelta(days=35, hours=21) for p in pe]
    ann[2] = pd.NaT
    pd.DataFrame({"period_end": pe, "revenue": np.arange(10, 20), "net_income": 1, "total_assets": 100,
                  "announced": ann}).to_parquet(m5dir / "fundamentals" / "X.N.parquet")
    f = s2.fundamental_features(df).set_index(df["date"])
    a = ann[5].normalize()
    before = f.index[f.index <= a][-1]
    after = f.index[f.index > a][0]
    assert np.isclose(f.loc[after, "sales_g"], np.log(15 / 11))   # quarter 5 against quarter 1
    assert np.isclose(f.loc[before, "sales_g"], np.log(14 / 10))


class _Echo(torch.nn.Module):
    """Puts all probability on the input token at each position."""
    def __init__(self, vocab):
        super().__init__()
        self.config = type("C", (), {"vocab_size": vocab})()

    def forward(self, x, f=None):
        return torch.nn.functional.one_hot(x, self.config.vocab_size).float() * 50.0, None


def test_month_scoring_reads_output_at_the_row_itself():
    from evaluate_aux import score_split
    n = 300
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"ric": "A", "segment": 0, "split": ["train"] * 200 + ["val"] * 100})
    toks = rng.integers(0, 16, n)
    y = toks.copy()          # target of row p := its own token, so an aligned echo scores ~0 bits
    y[-21:] = -1
    rows, logp, _ = score_split(_Echo(16), toks, None, df, "val", 64, 16, "cpu", y_all=y)
    assert set(rows) == set(range(200, n - 21))
    assert np.allclose(logp, 0.0, atol=1e-6)
    # the daily path is unchanged: the echo predicts row p from row p-1, so it is mostly wrong
    rows_d, logp_d, _ = score_split(_Echo(16), toks, None, df, "val", 64, 16, "cpu")
    assert set(rows_d) == set(range(200, n)) and logp_d.mean() < -10


def test_relative_month_target_removes_the_common_move(world):
    df, *_ = world
    two = pd.concat([df, df.assign(ric="Y.N")], ignore_index=True)      # Y.N is X.N shifted up by 10%
    zm_raw, tok_raw = s2.month_target(df, "toy")
    raw = pd.read_parquet(s2.RAW_DIR / "X.N.parquet")
    raw.assign(ric="Y.N", close=raw["close"] * 1.1).to_parquet(s2.RAW_DIR / "Y.N.parquet")
    zm, tok = s2.month_target(two, "toy", relative=True)
    assert ((tok >= 0) == np.r_[tok_raw >= 0, tok_raw >= 0]).all()  # same rows have a target
    assert np.allclose(zm[tok >= 0], 0.0)                              # identical stocks: nothing relative left

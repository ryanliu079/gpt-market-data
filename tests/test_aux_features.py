"""M4b feature tests: no look-ahead, correct market average, working control."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from aux_features import MOM_SKIP, compute_features, shuffle_features, standardise  # noqa: E402
from model_aux import GPTAux, GPTAuxConfig  # noqa: E402


def toy_tokens(n_days=400, tickers=("A", "B", "C"), seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", periods=n_days)
    rows = []
    for k, ric in enumerate(tickers):
        start = 0 if k < 2 else 50  # C starts later: absent from early market averages
        for d in dates[start:]:
            rows.append((ric, d, 0, rng.normal()))
    df = pd.DataFrame(rows, columns=["ric", "date", "segment", "z"])
    df["split"] = np.where(df["date"] < dates[300], "train", "val")
    return df.sort_values(["ric", "segment", "date"]).reset_index(drop=True)


def test_market_is_mean_of_stocks_trading_that_day():
    df = toy_tokens()
    f = compute_features(df)
    d = df["date"].iloc[10]  # only A and B trade
    sel = df["date"] == d
    assert sel.sum() == 2
    assert np.allclose(f.loc[sel, "mkt"], df.loc[sel, "z"].mean())


def test_no_lookahead():
    """Changing z on day t+1 onwards never changes any feature on day t or earlier."""
    df = toy_tokens()
    base = compute_features(df)
    cut = df["date"].unique()[200]
    later = df["date"] > cut
    df2 = df.copy()
    df2.loc[later, "z"] += 10.0
    new = compute_features(df2)
    early = ~later.to_numpy()
    assert np.allclose(base[early].fillna(-99), new[early].fillna(-99))


def test_momentum_skips_last_month():
    """mom at t ignores the most recent MOM_SKIP days, including day t itself."""
    df = toy_tokens()
    base = compute_features(df)
    a = np.flatnonzero(df["ric"] == "A")
    t = a[350]
    df2 = df.copy()
    df2.loc[a[350 - MOM_SKIP + 1]:t, "z"] += 10.0
    assert np.isclose(compute_features(df2).loc[t, "mom"], base.loc[t, "mom"])


def test_shuffle_keeps_distribution_breaks_dates():
    df = toy_tokens()
    f = standardise(compute_features(df), (df["split"] == "train").to_numpy())
    s = shuffle_features(df, f, seed=0)
    for split in ["train", "val"]:
        m = (df["split"] == split).to_numpy()
        # mom is permuted row by row; mkt date by date (one value per date)
        assert np.allclose(np.sort(f.loc[m, "mom"]), np.sort(s.loc[m, "mom"]))
        per_date = lambda x: np.sort(x.loc[m, "mkt"].groupby(df.loc[m, "date"]).first())
        assert np.allclose(per_date(f), per_date(s))
    assert not np.allclose(f["mkt"], s["mkt"])
    # every stock still sees the same (wrong) market value on a given date
    assert (s.groupby(df["date"])["mkt"].nunique() == 1).all()


def test_aux_model_starts_as_returns_only():
    torch.manual_seed(0)
    cfg = dict(n_layer=1, n_head=1, n_embd=8, block_size=16, vocab_size=32, dropout=0.0, bias=False)
    m0 = GPTAux(GPTAuxConfig(**cfg))
    torch.manual_seed(0)
    m2 = GPTAux(GPTAuxConfig(**cfg, n_aux=2))
    x = torch.randint(0, 32, (2, 16))
    a = torch.randn(2, 16, 2)
    assert torch.allclose(m0(x)[0], m2(x, a)[0])

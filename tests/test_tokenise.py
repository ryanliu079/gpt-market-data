"""Tests for src/tokenise.py. Synthetic data only; no LSEG data needed."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from tokenise import (TokeniserConfig, assign_split, bin_centres, bin_z,
                      ewma_sigma, tokenise_series)

CFG = TokeniserConfig()


def make_prices(n=600, seed=0, start="2017-01-02"):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    closes = 100 * np.exp(np.cumsum(rng.standard_t(4, n) * 0.01))
    return dates, closes


# ------------------------------------------------------------------ leakage

@pytest.mark.parametrize("t", [25, 100, 311, 598])
def test_changing_price_at_t_leaves_earlier_tokens_unchanged(t):
    dates, closes = make_prices()
    base = tokenise_series(dates, closes, CFG)
    bumped = closes.copy()
    bumped[t] *= 1.25
    new = tokenise_series(dates, bumped, CFG)

    before = base["date"] < dates[t]
    assert before.sum() > 0
    pd.testing.assert_frame_equal(base[before], new[new["date"] < dates[t]])
    # and the change must be visible from day t onward, or the test proves nothing
    assert not base[~before]["z"].reset_index(drop=True).equals(
        new[new["date"] >= dates[t]]["z"].reset_index(drop=True))


@pytest.mark.parametrize("i", [20, 21, 150, 400])
def test_sigma_at_i_ignores_return_i_and_later(i):
    r = np.random.default_rng(1).normal(0, 0.01, 500)
    base = ewma_sigma(r, CFG.ewma_lambda, CFG.burn_in)
    r2 = r.copy()
    r2[i:] = 0.5  # wreck return i and everything after it
    new = ewma_sigma(r2, CFG.ewma_lambda, CFG.burn_in)
    np.testing.assert_array_equal(base[: i + 1], new[: i + 1])
    assert new[i + 1] != base[i + 1]


def test_future_data_does_not_change_past_tokens():
    """Tokenising a truncated history gives the same tokens as the full history."""
    dates, closes = make_prices()
    full = tokenise_series(dates, closes, CFG)
    part = tokenise_series(dates[:300], closes[:300], CFG)
    pd.testing.assert_frame_equal(full.iloc[: len(part)], part)


# --------------------------------------------------------------------- EWMA

def test_ewma_matches_direct_formula():
    r = np.random.default_rng(2).normal(0, 0.02, 60)
    lam, burn = 0.9, 10
    s = ewma_sigma(r, lam, burn)
    assert np.all(np.isnan(s[:burn]))
    assert s[burn] == pytest.approx(np.sqrt(np.mean(r[:burn] ** 2)))
    # closed form for i = burn + 3
    v = np.mean(r[:burn] ** 2)
    for k in range(burn, burn + 3):
        v = lam * v + (1 - lam) * r[k] ** 2
    assert s[burn + 3] == pytest.approx(np.sqrt(v))


def test_scaling_gives_roughly_unit_variance():
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2000-01-03", periods=5000)
    vol = np.where(np.arange(5000) < 2500, 0.005, 0.03)  # regime change
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 1, 5000) * vol))
    z = tokenise_series(dates, closes, CFG)["z"]
    assert 0.9 < z.std() < 1.2


# ------------------------------------------------------------------ binning

def test_bin_edges_and_clipping():
    z = np.array([-100, -4, -3.99, -1e-9, 0, 1e-9, 3.99, 4, 100])
    np.testing.assert_array_equal(
        bin_z(z, 256, 4.0), [0, 0, 0, 127, 128, 128, 255, 255, 255])


@pytest.mark.parametrize("v", [64, 256, 1024])
def test_bin_centres_round_trip(v):
    c = bin_centres(v, 4.0)
    np.testing.assert_array_equal(bin_z(c, v, 4.0), np.arange(v))
    z = np.random.default_rng(4).uniform(-4, 4, 1000)
    assert np.max(np.abs(c[bin_z(z, v, 4.0)] - z)) <= 4.0 / v + 1e-12


def test_tokens_in_range_and_consistent_with_z():
    df = tokenise_series(*make_prices(), CFG)
    assert df["token"].between(0, CFG.vocab_size - 1).all()
    np.testing.assert_array_equal(df["token"], bin_z(df["z"].to_numpy(), 256, 4.0))


# ----------------------------------------------------------- splits and gaps

def test_split_boundaries():
    d = pd.Series(pd.to_datetime(
        ["2018-12-31", "2019-01-02", "2021-12-31", "2022-01-03"]))
    assert list(assign_split(d, CFG)) == ["train", "val", "val", "test"]


def test_burn_in_returns_get_no_token():
    dates, closes = make_prices(n=100)
    df = tokenise_series(dates, closes, CFG)
    assert len(df) == 100 - 1 - CFG.burn_in
    assert df["date"].iloc[0] == dates[CFG.burn_in + 1]


def test_long_gap_starts_new_segment_and_no_return_spans_it():
    d1, c1 = make_prices(n=100, seed=5, start="2015-01-05")
    d2, c2 = make_prices(n=100, seed=6, start="2016-01-04")  # months later
    c2 = c2 * 50  # a huge jump across the gap; it must never become a token
    df = tokenise_series(d1.append(d2), np.concatenate([c1, c2]), CFG)
    assert df["segment"].nunique() == 2
    assert len(df) == 2 * (100 - 1 - CFG.burn_in)
    assert df["z"].abs().max() < 20
    # the second segment re-seeds: its first token is burn_in+1 days in
    assert df[df["segment"] == 1]["date"].iloc[0] == d2[CFG.burn_in + 1]


def test_short_gap_is_one_multi_day_return():
    dates, closes = make_prices(n=100)
    keep = np.ones(100, bool)
    keep[50] = False  # one missing trading day
    df = tokenise_series(dates[keep], closes[keep], CFG)
    assert df["segment"].nunique() == 1
    assert len(df) == 99 - 1 - CFG.burn_in


def test_too_short_series_gives_no_tokens():
    dates, closes = make_prices(n=CFG.burn_in + 1)
    assert tokenise_series(dates, closes, CFG).empty


@pytest.mark.parametrize("bad", ["nan", "zero", "unsorted", "dup"])
def test_bad_input_is_rejected(bad):
    dates, closes = make_prices(n=50)
    if bad == "nan":
        closes[10] = np.nan
    elif bad == "zero":
        closes[10] = 0.0
    elif bad == "unsorted":
        dates = dates[::-1]
    else:
        dates = dates[:25].append(dates[:25])
    with pytest.raises(ValueError):
        tokenise_series(dates, closes, CFG)

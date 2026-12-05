"""M7b market-turbulence feature: known at the close of t, one value per date."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from aux_features import market_turbulence  # noqa: E402


def _panel(seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", periods=80)
    rows = [{"ric": r, "segment": 0, "date": d, "z": rng.normal()} for r in "ABC" for d in dates]
    return pd.DataFrame(rows), dates


def test_value_and_same_for_every_stock():
    df, dates = _panel()
    f = market_turbulence(df)
    d = dates[30]
    daily = df.assign(z2=np.clip(df.z, -4, 4) ** 2).groupby("date").z2.mean()
    expect = np.log(daily.loc[dates[26]:d].mean())
    vals = f.loc[df.date == d, "turb5"].to_numpy()
    assert np.allclose(vals, expect)
    assert f.loc[df.date == dates[3], "turb5"].isna().all()          # not enough history


def test_no_lookahead():
    df, dates = _panel()
    base = market_turbulence(df)
    cut = dates[40]
    bumped = df.copy()
    bumped.loc[bumped.date > cut, "z"] *= 5.0                         # change only the future
    new = market_turbulence(bumped)
    upto = (df.date <= cut).to_numpy()
    assert np.allclose(base[upto].fillna(-9), new[upto].fillna(-9))
    bumped.loc[bumped.date == cut, "z"] += 3.0                        # day t itself is known at its close
    assert not np.allclose(base.loc[df.date == cut, "turb5"], market_turbulence(bumped).loc[df.date == cut, "turb5"])

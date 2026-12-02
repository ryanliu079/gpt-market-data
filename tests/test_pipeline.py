"""Tests for dataset.py and evaluate.py. Synthetic data only."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from dataset import shuffle_in_time, split_arrays
from evaluate import cluster_bootstrap_ci, histogram_logp, plan_windows, score_split
from model import GPT, GPTConfig

BLOCK = 16


def make_table(lengths=(120, 90, 10), seed=0):
    """Tickers of different lengths; each ticker's tokens carry its own id in the
    high digits so a window that crosses tickers is easy to detect."""
    rng = np.random.default_rng(seed)
    frames = []
    for k, n in enumerate(lengths):
        dates = pd.bdate_range("2017-06-01", periods=n)
        split = np.where(np.arange(n) < n * 0.6, "train", np.where(np.arange(n) < n * 0.8, "val", "test"))
        frames.append(pd.DataFrame({
            "ric": f"T{k}", "date": dates, "segment": 0,
            "z": rng.normal(size=n), "token": k * 10 + rng.integers(0, 10, n), "split": split,
        }))
    return pd.concat(frames, ignore_index=True)


# ------------------------------------------------------------------ dataset

@pytest.mark.parametrize("split", ["train", "val"])
def test_windows_never_cross_tickers(split):
    df = make_table()
    tokens, starts = split_arrays(df, split, BLOCK)
    assert len(starts) > 0
    for s in starts:
        window = tokens[s:s + BLOCK + 1]
        assert len(window) == BLOCK + 1
        assert len(set(window // 10)) == 1  # one ticker id throughout


def test_window_count_and_short_series_skipped():
    df = make_table()
    for split in ["train", "val"]:
        _, starts = split_arrays(df, split, BLOCK)
        expected = sum(max(0, n - BLOCK) for n in df[df.split == split].groupby("ric").size())
        assert len(starts) == expected
        assert len(np.unique(starts)) == len(starts)


def test_shuffle_keeps_histograms_and_dates_but_changes_order():
    df = make_table()
    sh = shuffle_in_time(df, seed=0)
    assert sh["date"].equals(df["date"]) and sh["split"].equals(df["split"])
    for key, g in df.groupby(["ric", "split"]):
        h = sh[(sh.ric == key[0]) & (sh.split == key[1])]
        assert sorted(g["token"]) == sorted(h["token"])
    assert not sh["token"].equals(df["token"])
    # z and token must move together
    moved = sh.merge(df, on=["ric", "z"], suffixes=("", "_orig"))
    assert (moved["token"] == moved["token_orig"]).all()


# ----------------------------------------------------------------- evaluate

@pytest.mark.parametrize("stride", [1, 5, 16, 40])
def test_plan_windows_scores_each_target_once(stride):
    is_target = np.zeros(200, bool)
    is_target[70:150] = True
    seen = []
    for a, hi, lo in plan_windows(is_target, BLOCK, stride):
        assert 0 <= a and hi - a <= BLOCK          # input fits in the context
        assert lo - a >= min(lo, BLOCK - stride + 1)  # enough context
        seen.extend(range(lo, hi + 1))
    assert seen == list(range(70, 150))


def test_plan_windows_skips_position_zero_and_empty():
    is_target = np.ones(30, bool)
    seen = [p for a, hi, lo in plan_windows(is_target, BLOCK, 4) for p in range(lo, hi + 1)]
    assert seen == list(range(1, 30))
    assert list(plan_windows(np.zeros(30, bool), BLOCK, 4)) == []


def test_score_split_matches_brute_force():
    """Windowed scoring equals predicting each token alone from its own context."""
    torch.manual_seed(0)
    df = make_table()
    df["token"] = df["token"] % 32
    model = GPT(GPTConfig(block_size=BLOCK, vocab_size=32, n_layer=2, n_head=2,
                          n_embd=16, dropout=0.0, bias=False)).eval()
    got = score_split(model, df, "val", BLOCK, stride=1, device="cpu")
    fast = score_split(model, df, "val", BLOCK, stride=1, device="cpu", batch_size=3)
    np.testing.assert_allclose(got["logp_model"], fast["logp_model"], atol=1e-5)

    is_val = (df["split"] == "val").to_numpy()
    assert list(got["row"]) == list(np.flatnonzero(is_val))  # every val token, once

    for row in got["row"][::7]:
        g = df[df.ric == df.ric[row]]
        pos = row - g.index[0]
        toks = torch.tensor(g["token"].to_numpy())
        ctx = toks[max(0, pos - BLOCK):pos][None]
        with torch.no_grad():
            logits, _ = model(ctx)
        want = torch.log_softmax(logits[0, -1], -1)[toks[pos]].item() / np.log(2)
        assert got["logp_model"][list(got["row"]).index(row)] == pytest.approx(want, abs=1e-4)


def test_context_reaches_back_into_train_split():
    """The first val token is predicted from train-period tokens, not from nothing."""
    torch.manual_seed(0)
    df = make_table(lengths=(120,))
    df["token"] = df["token"] % 32
    model = GPT(GPTConfig(block_size=BLOCK, vocab_size=32, n_layer=1, n_head=1,
                          n_embd=16, dropout=0.0, bias=False)).eval()
    base = score_split(model, df, "val", BLOCK, 8, "cpu")["logp_model"][0]
    df2 = df.copy()
    first_val = int(np.flatnonzero(df["split"] == "val")[0])
    df2.loc[first_val - 3, "token"] = (df2.loc[first_val - 3, "token"] + 7) % 32
    assert score_split(model, df2, "val", BLOCK, 8, "cpu")["logp_model"][0] != base


def test_histogram_logp_is_a_distribution():
    lp = histogram_logp(np.array([0, 0, 1, 3]), 8)
    assert np.isclose((2.0 ** lp).sum(), 1.0) and np.all(np.isfinite(lp))
    assert lp[0] > lp[1] > lp[2]


def test_bootstrap_ci_brackets_mean_and_widens_with_clustering():
    rng = np.random.default_rng(0)
    day = np.repeat(np.arange(200), 10)
    indep = rng.normal(0.1, 1, 2000)
    lo, hi = cluster_bootstrap_ci(indep, np.arange(2000))
    assert lo < indep.mean() < hi
    clustered = np.repeat(rng.normal(0.1, 1, 200), 10)  # all tickers move together
    lo2, hi2 = cluster_bootstrap_ci(clustered, day)
    assert (hi2 - lo2) > 2 * (hi - lo)

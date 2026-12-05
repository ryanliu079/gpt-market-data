"""M6 tokeniser variants: binning matches the M4 tokeniser, quantile edges use train only."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import m6_tokenisers as m6  # noqa: E402
from tokenise import bin_z  # noqa: E402


def test_uniform_edges_reproduce_bin_z():
    z = np.random.default_rng(0).standard_t(3, 200_000) * 1.5
    for vocab, clip in [(64, 4.0), (256, 4.0), (1024, 4.0), (256, 3.0), (256, 6.0)]:
        assert np.array_equal(m6.bin_with_edges(z, m6.uniform_edges(vocab, clip)), bin_z(z, vocab, clip))


def _frame(seed=0):
    rng = np.random.default_rng(seed)
    z = rng.standard_t(4, 60_000)
    z[::50] = 0.0                                  # unchanged closes
    split = np.array(["train"] * 40_000 + ["val"] * 20_000)
    return pd.DataFrame({"z": z, "split": split})


def test_quantile_bins_balance_train_and_keep_sign():
    df = _frame()
    edges = m6.quantile_edges(df.loc[df.split == "train", "z"].to_numpy(), 256, 4.0)
    assert len(edges) == 257 and edges[128] == 0.0 and np.all(np.diff(edges) > 0)
    tok = m6.bin_with_edges(df["z"].to_numpy(), edges)
    assert np.array_equal(tok >= 128, df["z"].to_numpy() >= 0)  # sign is still token >= V/2
    assert (tok[df["z"].to_numpy() == 0] == 128).all()
    tr = df.split == "train"
    nz = tr & (df["z"] != 0)
    counts = np.bincount(tok[nz], minlength=256)[1:-1]   # end bins also hold the clipped tail
    assert counts.min() > 0.8 * counts.mean() and counts.max() < 1.2 * counts.mean()


def test_quantile_edges_ignore_validation():
    df = _frame()
    e1 = m6.quantile_edges(df.loc[df.split == "train", "z"].to_numpy(), 256, 4.0)
    df.loc[df.split == "val", "z"] *= 3.0
    e2 = m6.quantile_edges(df.loc[df.split == "train", "z"].to_numpy(), 256, 4.0)
    assert np.array_equal(e1, e2)

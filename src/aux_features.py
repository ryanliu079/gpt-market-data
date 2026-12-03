"""M4b: extra inputs beyond a stock's own past returns, from data already pulled.

Each token row (ticker, day t) gets a small vector of continuous features that
the model sees alongside the return token of day t, to predict the token of
day t+1. Every feature at day t uses only closes up to day t.

Features:
    mkt  market return on day t: the mean vol-scaled return z across all stocks
         that traded that day (each stock's z is already past-only scaled).
    mom  12-1 month momentum: mean z over days t-251 .. t-21 of the same series,
         i.e. the past year skipping the most recent month.

Each feature is standardised with its train-split mean and std, clipped to
[-5, 5], and missing values (not enough history for mom) are set to 0, the
train mean.

The control (--shuffle-seed) breaks the link between a feature and the day it
belongs to while keeping its distribution: mkt values are permuted across dates
within each split (every stock gets the same wrong day), mom values are
permuted in time within each series and split.

Usage (from the repo root):
    uv run python src/aux_features.py --tokens sp500_v256
    uv run python src/aux_features.py --tokens sp500_v256 --shuffle-seed 0

Output: data/<tokens>_aux[_fshuf<seed>]/ with train.bin, val.bin and window
starts exactly as dataset.py writes them, plus {split}_aux.npy (float32, one
row per token, columns in meta.pkl["aux_features"]).
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import SERIES_KEYS, load_tokens, split_arrays

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ["mkt", "mom"]
MOM_LONG, MOM_SKIP, MOM_MIN = 252, 21, 126
CLIP = 5.0


def market_return(df: pd.DataFrame) -> pd.Series:
    """Mean z across the stocks that have a token on each date."""
    return df.groupby("date")["z"].transform("mean")


def momentum(df: pd.DataFrame) -> pd.Series:
    """Mean z over [t-251, t-21] within each series; NaN without enough history.

    Rows must be sorted by series then date (load_tokens does this).
    """
    window = MOM_LONG - MOM_SKIP
    roll = (df.groupby(SERIES_KEYS, sort=False)["z"]
              .transform(lambda s: s.shift(MOM_SKIP).rolling(window, min_periods=MOM_MIN).mean()))
    return roll


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw (unstandardised) features, one row per token row of df."""
    return pd.DataFrame({"mkt": market_return(df), "mom": momentum(df)}, index=df.index)


def standardise(feats: pd.DataFrame, is_train: np.ndarray) -> pd.DataFrame:
    out = feats.copy()
    for c in feats.columns:
        mu = feats.loc[is_train, c].mean()
        sd = feats.loc[is_train, c].std()
        out[c] = ((feats[c] - mu) / sd).clip(-CLIP, CLIP).fillna(0.0)
    return out


def shuffle_features(df: pd.DataFrame, feats: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Control: keep each feature's distribution, break its link to the date."""
    rng = np.random.default_rng(seed)
    out = feats.copy()
    # mkt: one value per date, so permute dates within each split
    by_date = df[["date", "split"]].assign(mkt=feats["mkt"].to_numpy()).drop_duplicates("date")
    mapping = {}
    for _, g in by_date.groupby("split"):
        perm = rng.permutation(len(g))
        mapping.update(zip(g["date"].to_numpy(), g["mkt"].to_numpy()[perm]))
    out["mkt"] = df["date"].map(mapping).to_numpy()
    # mom: per series, so permute in time within each series and split
    vals = feats["mom"].to_numpy().copy()
    for _, idx in df.groupby(SERIES_KEYS + ["split"], sort=False).indices.items():
        vals[idx] = vals[rng.permutation(idx)]
    out["mom"] = vals
    return out


def build(tokens_name: str, block_size: int, shuffle_seed: int | None) -> str:
    df = load_tokens(tokens_name)
    with open(ROOT / "data" / tokens_name / "meta.pkl", "rb") as f:
        vocab_size = pickle.load(f)["vocab_size"]

    feats = standardise(compute_features(df), (df["split"] == "train").to_numpy())
    name = f"{tokens_name}_aux"
    if shuffle_seed is not None:
        feats = shuffle_features(df, feats, shuffle_seed)
        name += f"_fshuf{shuffle_seed}"

    out = ROOT / "data" / name
    out.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val"]:
        tokens, starts = split_arrays(df, split, block_size)
        aux = feats.loc[(df["split"] == split).to_numpy(), FEATURES].to_numpy(np.float32)
        assert len(aux) == len(tokens)
        tokens.tofile(out / f"{split}.bin")
        np.save(out / f"{split}_starts_b{block_size}.npy", starts)
        np.save(out / f"{split}_aux.npy", aux)
        print(f"{name} {split}: {len(tokens):,} tokens, {len(starts):,} windows, "
              f"aux mean {aux.mean(0).round(3)}, std {aux.std(0).round(3)}")
    with open(out / "meta.pkl", "wb") as f:
        pickle.dump({"vocab_size": vocab_size, "tokens": tokens_name,
                     "aux_features": FEATURES, "shuffle_seed": shuffle_seed}, f)
    return name


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tokens", required=True)
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--shuffle-seed", type=int, default=None)
    a = p.parse_args()
    build(a.tokens, a.block_size, a.shuffle_seed)


if __name__ == "__main__":
    main()

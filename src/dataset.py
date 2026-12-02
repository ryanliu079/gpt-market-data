"""Build nanoGPT training files from a token table, without mixing tickers.

nanoGPT samples windows at random offsets of one long token array. Here the
array is many tickers laid end to end, so we also save the list of offsets
whose window (block_size inputs + 1 target) stays inside a single
ticker / segment / split. train.py samples only from that list.

Usage (from the repo root):
    uv run python src/dataset.py --tokens etf_v256
    uv run python src/dataset.py --tokens etf_v256 --shuffle-seed 0   # control
    uv run python src/dataset.py --tokens etf_v256 --synthetic-ar 0.3 # positive control

The control shuffles tokens in time within each ticker and split. That keeps
every histogram identical but destroys all temporal structure, so a model
trained on it shows what "learned nothing about time" looks like.

Output: data/<name>/{train,val}.bin, {train,val}_starts_b<block>.npy, meta.pkl.
The test split is deliberately not written: nothing in training can touch it.
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
TOKEN_DIR = ROOT / "data" / "tokens"
SERIES_KEYS = ["ric", "segment"]


def load_tokens(name: str) -> pd.DataFrame:
    df = pd.read_parquet(TOKEN_DIR / f"{name}.parquet")
    return df.sort_values(SERIES_KEYS + ["date"]).reset_index(drop=True)


def shuffle_in_time(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Permute (z, token) within each ticker / segment / split; dates stay put."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    for _, idx in df.groupby(SERIES_KEYS + ["split"], sort=False).indices.items():
        perm = rng.permutation(idx)
        out.loc[idx, ["z", "token"]] = df.loc[perm, ["z", "token"]].to_numpy()
    out["token"] = out["token"].astype(df["token"].dtype)
    return out


def synthetic_ar1(df: pd.DataFrame, rho: float, seed: int, vocab_size: int, clip: float = 4.0) -> pd.DataFrame:
    """Positive control: replace each series with a Gaussian AR(1) of unit variance.

    Same tickers, dates and splits as `df`, but z_t = rho * z_{t-1} + noise.
    The best possible gain over a histogram is known: -0.5 * log2(1 - rho^2)
    bits per token, so this checks that the pipeline can detect real structure.
    """
    from tokenise import bin_z
    rng = np.random.default_rng(seed)
    out = df.copy()
    for _, idx in df.groupby(SERIES_KEYS, sort=False).indices.items():
        eps = rng.normal(size=len(idx)) * np.sqrt(1 - rho ** 2)
        z = np.empty(len(idx))
        z[0] = rng.normal()
        for t in range(1, len(idx)):
            z[t] = rho * z[t - 1] + eps[t]
        out.loc[idx, "z"] = z
    out["token"] = bin_z(out["z"].to_numpy(), vocab_size, clip)
    return out


def split_arrays(df: pd.DataFrame, split: str, block_size: int):
    """Return (tokens, starts) for one split.

    tokens: every token of the split, tickers laid end to end.
    starts: offsets i such that tokens[i : i + block_size + 1] lies in one series.
    """
    part = df[df["split"] == split]
    tokens = part["token"].to_numpy(dtype=np.uint16)
    starts, offset = [], 0
    for _, g in part.groupby(SERIES_KEYS, sort=False):
        n_valid = len(g) - block_size  # windows need block_size + 1 tokens
        if n_valid > 0:
            starts.append(offset + np.arange(n_valid, dtype=np.int64))
        offset += len(g)
    starts = np.concatenate(starts) if starts else np.zeros(0, dtype=np.int64)
    return tokens, starts


def build(tokens_name: str, block_size: int, shuffle_seed: int | None, vocab_size: int,
          synthetic_rho: float | None = None) -> str:
    df = load_tokens(tokens_name)
    name = tokens_name
    if synthetic_rho is not None:
        name = f"{tokens_name}_ar{int(round(synthetic_rho * 100)):02d}"
        df = synthetic_ar1(df, synthetic_rho, seed=0, vocab_size=vocab_size)
        df.to_parquet(TOKEN_DIR / f"{name}.parquet", index=False)
    if shuffle_seed is not None:
        name = f"{tokens_name}_shuf{shuffle_seed}"
        df = shuffle_in_time(df, shuffle_seed)
        df.to_parquet(TOKEN_DIR / f"{name}.parquet", index=False)

    out = ROOT / "data" / name
    out.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val"]:
        tokens, starts = split_arrays(df, split, block_size)
        if len(starts) == 0:
            raise SystemExit(f"No {split} window of {block_size + 1} tokens fits in any series.")
        tokens.tofile(out / f"{split}.bin")
        np.save(out / f"{split}_starts_b{block_size}.npy", starts)
        print(f"{name} {split}: {len(tokens):,} tokens, {len(starts):,} valid windows")
    with open(out / "meta.pkl", "wb") as f:
        pickle.dump({"vocab_size": vocab_size, "tokens": name}, f)
    return name


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tokens", required=True, help="name of a table in data/tokens/")
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--vocab-size", type=int, default=256)
    p.add_argument("--shuffle-seed", type=int, default=None)
    p.add_argument("--synthetic-ar", type=float, default=None,
                   help="positive control: AR(1) series with this correlation")
    a = p.parse_args()
    build(a.tokens, a.block_size, a.shuffle_seed, a.vocab_size, a.synthetic_ar)


if __name__ == "__main__":
    main()

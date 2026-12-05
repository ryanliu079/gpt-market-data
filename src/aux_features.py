"""Extra inputs beyond a stock's own past returns (M4b, M5).

Each token row (ticker, day t) gets a small vector of features that the model
sees alongside the return token of day t, to predict the token of day t+1.
Every feature at day t uses only what is known at the close of day t.

Feature groups:
    mkt     market return on day t: the mean vol-scaled return z across all
            stocks that traded that day (M4b).
    mom     12-1 month momentum: mean z over days t-251 .. t-21 of the same
            series (M4b).
    iv      option implied volatility (M5 stage 1; see m5_features.py).
    earn    time since the last earnings report (M5 stage 1).
    oracle  earnings on day t or t+1 from ACTUAL dates: not leak-free, a ceiling
            only (see m5_features.py).
    rev, surp, short, fund
            estimate revisions, earnings surprise, short interest and
            fundamentals (M5 stage 2; see m5_stage2.py).
    turb    market turbulence (M7b): log of the cross-sectional mean of z^2
            (z clipped to +-4) over the last 5 and 21 dates up to and
            including t (turb5, turb21). One value per date.

--target m21 also writes the one-month target (m5_stage2.month_target):
{split}_y_m21.bin (int16, -1 where there is no target) aligned with
{split}.bin, and all_y_m21.npy for the full token table.

Continuous features are standardised with their train-split mean and std,
clipped to [-5, 5], and missing values are set to 0 (the train mean); 0/1
flags (has_*, earn_next) are kept as they are.

The control (--shuffle-seed) breaks the link between features and dates while
keeping their distribution: market-wide features are permuted across dates
within each split (every stock gets the same wrong day); per-stock features
are permuted together in time within each series and split.

Usage (from the repo root):
    uv run python src/aux_features.py --tokens sp500_v256                      # M4b: mkt, mom
    uv run python src/aux_features.py --tokens sp500_v256 --groups mkt mom iv earn oracle --name m5
    uv run python src/aux_features.py ... --shuffle-seed 0                     # control
    uv run python src/aux_features.py --tokens sp500_v256 \
        --groups mkt iv earn rev surp short fund --name m5s2 --target m21     # stage 2

Output: data/<tokens>_<name>[_fshuf<seed>]/ with train.bin, val.bin and window
starts as dataset.py writes them, {split}_aux.npy (one float32 row per token of
the split), all_aux.npy (one row per row of the full token table, for
evaluation) and meta.pkl (feature names in column order).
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
FEATURES = ["mkt", "mom"]  # the M4b set, kept as the default
MOM_LONG, MOM_SKIP, MOM_MIN = 252, 21, 126
CLIP = 5.0
DATE_FEATURES = {"mkt", "turb5", "turb21"}                      # one value per date, same for every stock
FLAGS = {"has_iv", "has_earn", "earn_next", "has_est", "has_surp", "has_short", "has_fund"}  # 0/1, kept as is


def market_return(df: pd.DataFrame) -> pd.Series:
    """Mean z across the stocks that have a token on each date."""
    return df.groupby("date")["z"].transform("mean")


def market_turbulence(df: pd.DataFrame, windows=(5, 21)) -> pd.DataFrame:
    """log mean over the last w dates (up to and including t) of the cross-sectional mean z^2."""
    z2 = np.clip(df["z"].to_numpy(), -4.0, 4.0) ** 2
    daily = pd.Series(z2, index=df["date"].to_numpy()).groupby(level=0).mean().sort_index()
    out = {}
    for w in windows:
        roll = np.log(daily.rolling(w, min_periods=w).mean())
        out[f"turb{w}"] = df["date"].map(roll).to_numpy()
    return pd.DataFrame(out, index=df.index)


def momentum(df: pd.DataFrame) -> pd.Series:
    """Mean z over [t-251, t-21] within each series; NaN without enough history.

    Rows must be sorted by series then date (load_tokens does this).
    """
    window = MOM_LONG - MOM_SKIP
    return (df.groupby(SERIES_KEYS, sort=False)["z"]
              .transform(lambda s: s.shift(MOM_SKIP).rolling(window, min_periods=MOM_MIN).mean()))


def compute_features(df: pd.DataFrame, groups=("mkt", "mom"), tokens: str | None = None) -> pd.DataFrame:
    """Raw (unstandardised) features, one row per token row of df."""
    unknown = set(groups) - {"mkt", "mom", "iv", "earn", "oracle", "rev", "surp", "short", "fund", "turb"}
    if unknown:
        raise ValueError(f"unknown feature groups {sorted(unknown)}")
    parts = []
    if "mkt" in groups:
        parts.append(pd.DataFrame({"mkt": market_return(df)}, index=df.index))
    if "mom" in groups:
        parts.append(pd.DataFrame({"mom": momentum(df)}, index=df.index))
    if "turb" in groups:
        parts.append(market_turbulence(df))
    if "iv" in groups:
        from m5_features import iv_features
        parts.append(iv_features(df, tokens))
    if "earn" in groups or "oracle" in groups:
        from m5_features import EARN_COLS, ORACLE_COLS, earnings_features
        keep = (EARN_COLS if "earn" in groups else []) + (ORACLE_COLS if "oracle" in groups else [])
        parts.append(earnings_features(df)[keep])
    for g in ("rev", "surp", "short", "fund"):
        if g in groups:
            from m5_stage2 import STAGE2
            parts.append(STAGE2[g](df))
    return pd.concat(parts, axis=1)


def standardise(feats: pd.DataFrame, is_train: np.ndarray) -> pd.DataFrame:
    out = feats.copy()
    for c in feats.columns:
        if c in FLAGS:
            out[c] = feats[c].fillna(0.0)
            continue
        mu = feats.loc[is_train, c].mean()
        sd = feats.loc[is_train, c].std()
        out[c] = ((feats[c] - mu) / sd).clip(-CLIP, CLIP).fillna(0.0)
    return out


def shuffle_features(df: pd.DataFrame, feats: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Control: keep each feature's distribution, break its link to the date."""
    rng = np.random.default_rng(seed)
    out = feats.copy()
    for c in [c for c in feats.columns if c in DATE_FEATURES]:
        by_date = df[["date", "split"]].assign(v=feats[c].to_numpy()).drop_duplicates("date")
        mapping = {}
        for _, g in by_date.groupby("split"):
            perm = rng.permutation(len(g))
            mapping.update(zip(g["date"].to_numpy(), g["v"].to_numpy()[perm]))
        out[c] = df["date"].map(mapping).to_numpy()
    series_cols = [c for c in feats.columns if c not in DATE_FEATURES]
    if series_cols:
        vals = feats[series_cols].to_numpy().copy()
        for _, idx in df.groupby(SERIES_KEYS + ["split"], sort=False).indices.items():
            vals[idx] = vals[rng.permutation(idx)]  # same permutation for every column
        out[series_cols] = vals
    return out


def build(tokens_name: str, block_size: int, shuffle_seed: int | None,
          groups=("mkt", "mom"), name: str = "aux", target: str = "") -> str:
    df = load_tokens(tokens_name)
    with open(ROOT / "data" / tokens_name / "meta.pkl", "rb") as f:
        vocab_size = pickle.load(f)["vocab_size"]

    feats = standardise(compute_features(df, groups, tokens_name), (df["split"] == "train").to_numpy())
    base = f"{tokens_name}_{name}"
    out_name = base
    if shuffle_seed is not None:
        feats = shuffle_features(df, feats, shuffle_seed)
        out_name += f"_fshuf{shuffle_seed}"
    cols = list(feats.columns)
    y = None
    if target in ("m21", "m21x"):
        from m5_stage2 import month_target
        y = month_target(df, tokens_name, relative=(target == "m21x"))[1]
    elif target:
        raise ValueError(f"unknown target {target!r}")

    out = ROOT / "data" / out_name
    out.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val"]:
        tokens, starts = split_arrays(df, split, block_size)
        aux = feats.loc[(df["split"] == split).to_numpy(), cols].to_numpy(np.float32)
        assert len(aux) == len(tokens)
        tokens.tofile(out / f"{split}.bin")
        np.save(out / f"{split}_starts_b{block_size}.npy", starts)
        np.save(out / f"{split}_aux.npy", aux)
        if y is not None:
            ys = y[(df["split"] == split).to_numpy()].astype(np.int16)
            ys.tofile(out / f"{split}_y_{target}.bin")
            print(f"{out_name} {split}: {int((ys >= 0).sum()):,} {target} targets")
        print(f"{out_name} {split}: {len(tokens):,} tokens, {len(starts):,} windows")
    np.save(out / "all_aux.npy", feats[cols].to_numpy(np.float32))
    if y is not None:
        np.save(out / f"all_y_{target}.npy", y.astype(np.int16))
    val = (df["split"] == "val").to_numpy()
    print("val coverage:", {c: round(float(feats.loc[val, c].mean()), 3) for c in cols if c in FLAGS})
    with open(out / "meta.pkl", "wb") as f:
        pickle.dump({"vocab_size": vocab_size, "tokens": tokens_name, "aux_features": cols,
                     "groups": list(groups), "shuffle_seed": shuffle_seed, "base": base,
                     "target": target}, f)
    return out_name


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tokens", required=True)
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--groups", nargs="+", default=["mkt", "mom"])
    p.add_argument("--name", default="aux")
    p.add_argument("--shuffle-seed", type=int, default=None)
    p.add_argument("--target", default="", choices=["", "m21", "m21x"], help="also write a one-month target")
    a = p.parse_args()
    build(a.tokens, a.block_size, a.shuffle_seed, a.groups, a.name, a.target)


if __name__ == "__main__":
    main()

"""M6 tokeniser variants: re-bin the M4 z values with other bin counts, clips and edges.

z = r / sigma_EWMA does not depend on the bins or the clip, so every variant is
built from data/tokens/sp500_v256.parquet by changing only the `token` column.
Each variant changes one thing from the M4 tokeniser (V=256, clip +-4, equal width):

    sp500_v64     V = 64
    sp500_v1024   V = 1024
    sp500_v256q   quantile bins: edges at quantiles of TRAIN z, half the bins on
                  each side of zero, so token >= V/2 still means z >= 0
    sp500_v256c3  clip +-3
    sp500_v256c6  clip +-6

    uv run python src/m6_tokenisers.py            # build all variants + their datasets

Writes data/tokens/<name>.{parquet,json} (the json holds the bin edges) and the
real and shuffled-in-time datasets data/<name>, data/<name>_shuf0 via dataset.py.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokenise import entropy_bits

ROOT = Path(__file__).resolve().parent.parent
TOKEN_DIR = ROOT / "data" / "tokens"
BASE = "sp500_v256"

VARIANTS = {
    "sp500_v256": dict(vocab=256, clip=4.0, kind="uniform"),   # M4, already built
    "sp500_v64": dict(vocab=64, clip=4.0, kind="uniform"),
    "sp500_v1024": dict(vocab=1024, clip=4.0, kind="uniform"),
    "sp500_v256q": dict(vocab=256, clip=4.0, kind="quantile"),
    "sp500_v256c3": dict(vocab=256, clip=3.0, kind="uniform"),
    "sp500_v256c6": dict(vocab=256, clip=6.0, kind="uniform"),
}


def uniform_edges(vocab: int, clip: float) -> np.ndarray:
    return np.linspace(-clip, clip, vocab + 1)


def quantile_edges(z_train: np.ndarray, vocab: int, clip: float) -> np.ndarray:
    """V/2 bins of equal train mass on each side of zero, outer edges at +-clip.

    Unchanged closes (z == 0 exactly; 6% of train, mostly pre-2001 tick sizes)
    are left out of the fit so they cannot collapse edges onto zero. They fall in
    bin V/2, as with equal-width bins. Quantiles are of the z inside +-clip; the
    clipped tail is added to the two end bins, as with equal-width bins.
    """
    half = vocab // 2
    q = np.linspace(0, 1, half + 1)[1:-1]
    neg = np.quantile(z_train[(z_train < 0) & (z_train > -clip)], q)
    pos = np.quantile(z_train[(z_train > 0) & (z_train < clip)], q)
    edges = np.concatenate([[-clip], neg, [0.0], pos, [clip]])
    if np.any(np.diff(edges) <= 0):
        raise ValueError("quantile edges are not strictly increasing")
    return edges


def bin_with_edges(z: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin k holds edges[k] <= z < edges[k+1]; z beyond the outer edges goes to the end bins."""
    idx = np.searchsorted(edges, z, side="right") - 1
    return np.clip(idx, 0, len(edges) - 2).astype(np.int64)


def variant_edges(name: str, df: pd.DataFrame | None = None) -> np.ndarray:
    v = VARIANTS[name]
    if v["kind"] == "uniform":
        return uniform_edges(v["vocab"], v["clip"])
    if df is None:
        return np.array(json.loads((TOKEN_DIR / f"{name}.json").read_text())["edges"])
    return quantile_edges(df.loc[df["split"] == "train", "z"].to_numpy(), v["vocab"], v["clip"])


def build_variant(name: str, base: pd.DataFrame) -> pd.DataFrame:
    v = VARIANTS[name]
    edges = variant_edges(name, base)
    out = base.copy()
    out["token"] = bin_with_edges(out["z"].to_numpy(), edges)
    out.to_parquet(TOKEN_DIR / f"{name}.parquet", index=False)
    tr = out.loc[out["split"] == "train", "token"].to_numpy()
    meta = {"variant": v, "base": BASE, "edges": edges.tolist(),
            "train_entropy_bits": round(entropy_bits(tr, v["vocab"]), 4),
            "frac_in_end_bins_val": round(float(np.isin(out.loc[out["split"] == "val", "token"],
                                                        [0, v["vocab"] - 1]).mean()), 5)}
    (TOKEN_DIR / f"{name}.json").write_text(json.dumps(meta, indent=1))
    print(name, {k: meta[k] for k in ["train_entropy_bits", "frac_in_end_bins_val"]}, flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--variants", default=",".join(k for k in VARIANTS if k != BASE))
    p.add_argument("--no-datasets", action="store_true")
    a = p.parse_args()
    base = pd.read_parquet(TOKEN_DIR / f"{BASE}.parquet")
    from dataset import build
    for name in a.variants.split(","):
        build_variant(name, base)
        if not a.no_datasets:
            build(name, 256, None, VARIANTS[name]["vocab"])
            build(name, 256, 0, VARIANTS[name]["vocab"])


if __name__ == "__main__":
    main()

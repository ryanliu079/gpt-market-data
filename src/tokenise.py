"""Turn daily closes into integer tokens with no look-ahead.

Pipeline per ticker (brief, section 3):
    1. log return        r_t = ln(P_t / P_{t-1})
    2. volatility-scale  z_t = r_t / sigma_t, sigma_t from returns up to t-1 only
    3. clip              z_t in [-clip, clip]
    4. bin               V equal-width bins; the bin index is the token

Usage (from the repo root):
    uv run python src/tokenise.py                    # all files in data/raw/
    uv run python src/tokenise.py --name etf_v256    # choose the output name

Output: data/tokens/<name>.parquet (one long table) and <name>.json (settings
and summary statistics). Both are gitignored.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
TOKEN_DIR = ROOT / "data" / "tokens"


@dataclass(frozen=True)
class TokeniserConfig:
    vocab_size: int = 256
    clip: float = 4.0
    ewma_lambda: float = 0.94    # RiskMetrics daily decay; half-life about 11 days
    burn_in: int = 20            # returns used to seed sigma; these get no token
    max_gap_days: int = 10       # a longer calendar gap starts a new segment
    train_end: str = "2018-12-31"
    val_end: str = "2021-12-31"  # test is everything after this


# ---------------------------------------------------------------- core maths

def ewma_sigma(r: np.ndarray, lam: float, burn_in: int) -> np.ndarray:
    """Past-only EWMA volatility.

    sigma[i] is the volatility forecast for return i and depends only on
    r[0..i-1]. The first `burn_in` entries are NaN: those returns seed the
    estimate and are never tokenised.
    """
    n = len(r)
    sigma2 = np.full(n, np.nan)
    if n <= burn_in:
        return sigma2
    sigma2[burn_in] = np.mean(r[:burn_in] ** 2)
    for i in range(burn_in + 1, n):
        sigma2[i] = lam * sigma2[i - 1] + (1.0 - lam) * r[i - 1] ** 2
    return np.sqrt(sigma2)


def bin_z(z: np.ndarray, vocab_size: int, clip: float) -> np.ndarray:
    """Clip z to [-clip, clip] and map to bin indices 0 .. vocab_size-1."""
    zc = np.clip(z, -clip, clip)
    idx = np.floor((zc + clip) / (2 * clip) * vocab_size).astype(np.int64)
    return np.clip(idx, 0, vocab_size - 1)  # z == +clip lands in the top bin


def bin_centres(vocab_size: int, clip: float) -> np.ndarray:
    """z value at the centre of each bin (for turning tokens back into moves)."""
    width = 2 * clip / vocab_size
    return -clip + width * (np.arange(vocab_size) + 0.5)


# ------------------------------------------------------------ one ticker

def tokenise_series(dates, closes, cfg: TokeniserConfig) -> pd.DataFrame:
    """Tokenise one ticker. Returns columns [date, segment, z, token, split].

    The series is cut into segments wherever two consecutive observations are
    more than `max_gap_days` calendar days apart. Each segment has its own
    burn-in, so no return ever spans a long gap. Shorter gaps (holidays, the odd
    day without a trade) are kept as a single multi-day return.
    """
    dates = pd.DatetimeIndex(pd.to_datetime(np.asarray(dates)))
    closes = np.asarray(closes, dtype=np.float64)
    if len(dates) != len(closes):
        raise ValueError("dates and closes differ in length")
    if not dates.is_monotonic_increasing or dates.has_duplicates:
        raise ValueError("dates must be strictly increasing")
    if not np.all(np.isfinite(closes)) or np.any(closes <= 0):
        raise ValueError("closes must be finite and positive")

    gap = np.diff(dates.values).astype("timedelta64[D]").astype(np.int64)
    starts = np.concatenate([[0], np.where(gap > cfg.max_gap_days)[0] + 1, [len(dates)]])

    parts = []
    for seg, (a, b) in enumerate(zip(starts[:-1], starts[1:])):
        p = closes[a:b]
        if len(p) < cfg.burn_in + 2:
            continue  # too short to give even one token
        r = np.diff(np.log(p))
        sigma = ewma_sigma(r, cfg.ewma_lambda, cfg.burn_in)
        keep = np.isfinite(sigma) & (sigma > 0)
        z = r[keep] / sigma[keep]
        parts.append(pd.DataFrame({
            "date": dates[a + 1:b][keep],
            "segment": seg,
            "z": z,
            "token": bin_z(z, cfg.vocab_size, cfg.clip),
        }))

    if not parts:
        return pd.DataFrame(columns=["date", "segment", "z", "token", "split"])
    out = pd.concat(parts, ignore_index=True)
    out["split"] = assign_split(out["date"], cfg)
    return out


def assign_split(dates: pd.Series, cfg: TokeniserConfig) -> np.ndarray:
    """Label each token train / val / test by its own date."""
    d = pd.to_datetime(dates)
    return np.where(d <= pd.Timestamp(cfg.train_end), "train",
                    np.where(d <= pd.Timestamp(cfg.val_end), "val", "test"))


# ------------------------------------------------------------ summary stats

def entropy_bits(tokens: np.ndarray, vocab_size: int) -> float:
    """Entropy of the token histogram in bits (H0 of the brief, in-sample)."""
    p = np.bincount(tokens, minlength=vocab_size) / len(tokens)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def summarise(df: pd.DataFrame, cfg: TokeniserConfig) -> dict:
    z, tok = df["z"].to_numpy(), df["token"].to_numpy()
    zc = np.clip(z, -cfg.clip, cfg.clip)
    return {
        "tokens": int(len(df)),
        "by_split": {k: int(v) for k, v in df["split"].value_counts().items()},
        "z_std": round(float(z.std()), 4),
        "z_excess_kurtosis_clipped": round(float(((zc - zc.mean()) ** 4).mean() / zc.var() ** 2 - 3), 3),
        "frac_clipped_low": round(float((z <= -cfg.clip).mean()), 5),
        "frac_clipped_high": round(float((z >= cfg.clip).mean()), 5),
        "frac_up": round(float((z > 0).mean()), 4),
        "entropy_bits": round(entropy_bits(tok, cfg.vocab_size), 4),
        "max_entropy_bits": round(float(np.log2(cfg.vocab_size)), 4),
    }


# ------------------------------------------------------------------- main

def tokenise_dir(raw_dir: Path, cfg: TokeniserConfig, start: str | None = None):
    """Tokenise every Parquet file in raw_dir. Returns (table, skipped).

    A file that fails validation (for example a non-positive price) or is too
    short to give a token is skipped and listed, never silently repaired.
    """
    frames, skipped = [], []
    for path in sorted(raw_dir.glob("*.parquet")):
        raw = pd.read_parquet(path)
        if start is not None:
            raw = raw[raw["date"] >= pd.Timestamp(start)]
        try:
            t = tokenise_series(raw["date"], raw["close"], cfg)
        except ValueError as e:
            skipped.append((path.stem, str(e)))
            continue
        if t.empty:
            skipped.append((path.stem, "too short"))
            continue
        t.insert(0, "ric", path.stem)
        frames.append(t)
    if not frames:
        raise SystemExit(f"No usable Parquet files in {raw_dir}. Run fetch_lseg.py first.")
    return pd.concat(frames, ignore_index=True), skipped


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--raw", type=Path, default=RAW_DIR)
    p.add_argument("--out", type=Path, default=TOKEN_DIR)
    p.add_argument("--name", default=None, help="output name (default: tok_v<vocab>)")
    p.add_argument("--start", default=None, help="ignore prices before this date")
    for f, v in asdict(TokeniserConfig()).items():
        p.add_argument(f"--{f}", type=type(v), default=v)
    args = p.parse_args()
    cfg = TokeniserConfig(**{f: getattr(args, f) for f in asdict(TokeniserConfig())})
    name = args.name or f"tok_v{cfg.vocab_size}"

    df, skipped = tokenise_dir(args.raw, cfg, args.start)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out / f"{name}.parquet", index=False)

    per_ric = df.groupby("ric").agg(
        tokens=("token", "size"), segments=("segment", "nunique"),
        first=("date", "min"), last=("date", "max"), z_std=("z", "std"),
    )
    meta = {"config": asdict(cfg), "tickers": int(df["ric"].nunique()),
            "skipped": skipped, **summarise(df, cfg)}
    (args.out / f"{name}.json").write_text(json.dumps(meta, indent=2))

    if len(per_ric) <= 30:
        print(per_ric.to_string())
    else:
        per_ric.to_csv(args.out / f"{name}_per_ticker.csv")
        print(per_ric[["tokens", "segments", "z_std"]].describe().round(3).to_string())
    print(json.dumps(meta, indent=2))
    print(f"\nSaved {len(df):,} tokens to {args.out / (name + '.parquet')}")


if __name__ == "__main__":
    main()

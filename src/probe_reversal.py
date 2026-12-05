"""Has the GPT learned short-term reversal without being asked to? (M7 probe)

Cross-entropy over 256 bins rewards the size of the next move; a direction
effect with rank correlation rho is worth only about rho^2 / (2 ln 2) bits,
far below what Δ can see. So this script measures direction directly, as a
rank correlation across stocks on each date (IC), for:

  * plain reversal signals: minus the vol-scaled return over 1 and 5 days;
  * the model's predicted mean, sum_i p_i * (centre of bin i);
  * a linear probe on the model's last hidden state (after ln_f), fitted on
    train rows from --probe-since to 2018 to predict tomorrow's rank among
    that day's stocks, and scored on validation (also a version fitted to
    tomorrow's z minus the day's mean);
  * the same probe on the stock's own last 21 z values, as ranks among that
    day's stocks (and as levels): the baseline the hidden-state probe has to
    beat. Reversal shows in ranks but hardly in levels, because large moves
    tend not to reverse, so the level probe is the weaker baseline.

The shuffled-control models (trained on returns shuffled in time) are run on
the real tokens, like every other model. Validation and train only; targets
that would reach into the next split are dropped, and the test split is never
scored.

    uv run python src/probe_reversal.py
    uv run python src/probe_reversal.py --root /path/to/checkout   # data/ and out/ live there
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataset  # noqa: E402
from aux_features import compute_features, standardise  # noqa: E402
from dataset import SERIES_KEYS, load_tokens  # noqa: E402
from evaluate import plan_windows  # noqa: E402
from model_aux import GPTAux, GPTAuxConfig  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
N_LAGS = 21
SEEDS = (1, 2, 1337)
ARMS = {  # label -> out-dir prefix
    "returns only (M4)": "sp500_v256",
    "shuffled control (M4)": "sp500_v256_shuf0",
    "+ market return (M4b)": "m4b_mkt",
}


# ---------- data ----------

def build_frame(tokens: str) -> pd.DataFrame:
    df = load_tokens(tokens)
    g = df.groupby(SERIES_KEYS, sort=False)["z"]
    df["z5"] = g.transform(lambda s: s.rolling(5).sum())
    df["y1"] = g.shift(-1)
    df["y5"] = g.transform(lambda s: s[::-1].rolling(5).sum()[::-1].shift(-1))
    split = df.groupby(SERIES_KEYS, sort=False)["split"]
    df.loc[split.shift(-1) != df["split"], "y1"] = np.nan  # target in the next split
    df.loc[split.shift(-5) != df["split"], "y5"] = np.nan
    df["y1x"] = df["y1"] - df.groupby("date")["y1"].transform("mean")  # relative to that day's stocks
    df["y1r"] = df.groupby("date")["y1"].rank(pct=True) - 0.5  # rank among that day's stocks
    return df


def lag_matrix(df: pd.DataFrame, ranked: bool = False) -> np.ndarray:
    """The stock's own last N_LAGS z values; ranked: each lag as a rank among that day's stocks."""
    g = df.groupby(SERIES_KEYS, sort=False)["z"]
    lags = pd.DataFrame({k: g.shift(k) for k in range(N_LAGS)})
    if ranked:
        lags = lags.groupby(df["date"].to_numpy()).rank(pct=True) - 0.5
    return lags.to_numpy(np.float32)


# ---------- statistics ----------

def daily_ic(dates: np.ndarray, sig: np.ndarray, tgt: np.ndarray) -> pd.Series:
    """Spearman correlation across stocks on each date (dates with > 30 stocks)."""
    d = pd.DataFrame({"date": dates, "s": sig, "t": tgt}).dropna()
    d[["s", "t"]] = d.groupby("date")[["s", "t"]].rank()
    n = d.groupby("date").size()
    ic = d.groupby("date")[["s", "t"]].corr().xs("s", level=1)["t"]
    return ic[n[n > 30].index].dropna()


def summarise(ic: pd.Series, step: int = 1) -> dict:
    """Mean IC; t and 95% interval from every step-th date (non-overlapping for 5-day targets)."""
    x = ic.iloc[::step]
    se = x.std() / np.sqrt(len(x))
    return {"ic": round(float(ic.mean()), 4), "t": round(float(x.mean() / se), 2),
            "ci95": [round(float(x.mean() - 1.96 * se), 4), round(float(x.mean() + 1.96 * se), 4)]}


def ridge(x_tr, y_tr, lam=1.0):
    mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-8
    xs = np.c_[(x_tr - mu) / sd, np.ones(len(x_tr))]
    w = np.linalg.solve(xs.T @ xs + lam * np.eye(xs.shape[1]), xs.T @ y_tr)
    return lambda x: np.c_[(x - mu) / sd, np.ones(len(x))] @ w


# ---------- model ----------

def load_model(path: Path, device):
    ckpt = torch.load(path / "ckpt.pt", map_location=device, weights_only=False)
    args = dict(ckpt["model_args"])
    args.setdefault("n_aux", 0)
    model = GPTAux(GPTAuxConfig(**args))
    state = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
    model.load_state_dict(state)
    return model.eval().to(device), ckpt


def model_features(df: pd.DataFrame, ckpt) -> np.ndarray | None:
    if not ckpt.get("aux_cols"):
        return None
    data_dir = ROOT / "data" / ckpt["dataset"]
    if (data_dir / "all_aux.npy").exists():
        return np.load(data_dir / "all_aux.npy")[:, ckpt["aux_cols"]]
    f = standardise(compute_features(df[["ric", "date", "segment", "z", "token", "split"]]),
                    (df["split"] == "train").to_numpy())
    return f[ckpt["aux_features"]].to_numpy(np.float32)


@torch.no_grad()
def run_model(model, df, feats, is_target, device, stride=32, batch_size=256):
    """For every row r with is_target[r+1] (the forecast made at the close of r):
    predicted mean of z_{r+1} and the hidden state that produced it."""
    toks = df["token"].to_numpy(np.int64)
    block = model.config.block_size
    centres = torch.tensor(-4 + (np.arange(256) + 0.5) * 8 / 256, dtype=torch.float32, device=device)
    jobs = []
    for idx in df.groupby(SERIES_KEYS, sort=False).indices.values():
        offset, n = int(idx[0]), len(idx)  # rows are sorted by series, so each series is contiguous
        assert idx[-1] == offset + n - 1
        t = is_target[offset:offset + n]
        for a, hi, lo in plan_windows(t, block, stride):
            jobs.append((offset, a, hi, lo, t))
    jobs.sort(key=lambda j: j[2] - j[1])
    rows, means, hidden = [], [], []
    i = 0
    while i < len(jobs):
        length = jobs[i][2] - jobs[i][1]
        batch = []
        while i < len(jobs) and len(batch) < batch_size and jobs[i][2] - jobs[i][1] == length:
            batch.append(jobs[i])
            i += 1
        x = torch.from_numpy(np.stack([toks[o + a:o + hi] for o, a, hi, *_ in batch])).to(device)
        h = model.transformer.wte(x) + model.transformer.wpe(torch.arange(length, device=device))
        if model.aux_proj is not None:
            f = np.stack([feats[o + a:o + hi] for o, a, hi, *_ in batch])
            h = h + model.aux_proj(torch.from_numpy(f).to(device))
        for blk in model.transformer.h:
            h = blk(h)
        h = model.transformer.ln_f(h)
        m = (torch.softmax(model.lm_head(h).float(), -1) @ centres).cpu().numpy()
        h = h.float().cpu().numpy()
        for k, (o, a, hi, lo, t) in enumerate(batch):
            pos = np.arange(lo, hi + 1)
            pos = pos[t[pos]]
            j = pos - a - 1
            rows.append(o + pos - 1)
            means.append(m[k, j])
            hidden.append(h[k, j])
    rows = np.concatenate(rows)
    order = np.argsort(rows)
    return rows[order], np.concatenate(means)[order], np.concatenate(hidden)[order]


def main():
    global ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="sp500_v256")
    ap.add_argument("--root", default=str(ROOT), help="checkout holding data/ and out/")
    ap.add_argument("--probe-since", default="2014-01-01", help="first train date for the probes")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default=str(ROOT / "results" / "probe" / "reversal.json"))
    args = ap.parse_args()
    ROOT = Path(args.root)
    dataset.TOKEN_DIR = ROOT / "data" / "tokens"

    df = build_frame(args.tokens)
    dates = df["date"].to_numpy()
    lags = lag_matrix(df)
    # a "target row" for run_model is the day being predicted, so shift masks by one
    val_rows = (df["split"] == "val").to_numpy() & df["y1"].notna().to_numpy()
    tr_rows = ((df["split"] == "train") & (df["date"] >= pd.Timestamp(args.probe_since))).to_numpy() \
        & df["y1"].notna().to_numpy()
    shift_mask = lambda r: np.r_[False, r[:-1]]  # noqa: E731

    out = {"tokens": args.tokens, "probe_since": args.probe_since, "val_rows": int(val_rows.sum()),
           "train_probe_rows": int(tr_rows.sum()), "signals": {}, "arms": {}}

    v = np.flatnonzero(val_rows)
    for name, sig in [("-z (1 day)", -df["z"].to_numpy()), ("-z (5 days)", -df["z5"].to_numpy())]:
        out["signals"][name] = {
            "y1": summarise(daily_ic(dates[v], sig[v], df["y1"].to_numpy()[v])),
            "y5": summarise(daily_ic(dates[v], sig[v], df["y5"].to_numpy()[v]), step=5)}
    tr = np.flatnonzero(tr_rows & ~np.isnan(lags).any(1))
    vv = v[~np.isnan(lags[v]).any(1)]
    for name, x, target in [("probe on 21 lags (levels)", lags, "y1x"),
                            ("probe on 21 lags (ranks)", lag_matrix(df, ranked=True), "y1r")]:
        probe = ridge(x[tr], df[target].to_numpy()[tr])
        out["signals"][name] = {
            "y1": summarise(daily_ic(dates[vv], probe(x[vv]), df["y1"].to_numpy()[vv]))}
    del lags
    print(json.dumps(out["signals"], indent=1), flush=True)

    for label, prefix in ARMS.items():
        per_seed = []
        for seed in SEEDS:
            path = ROOT / "out" / f"{prefix}_s{seed}"
            model, ckpt = load_model(path, args.device)
            feats = model_features(df, ckpt)
            r_v, mean_v, h_v = run_model(model, df, feats, shift_mask(val_rows), args.device)
            r_t, _, h_t = run_model(model, df, feats, shift_mask(tr_rows), args.device)
            assert np.array_equal(r_v, v) and np.array_equal(r_t, np.flatnonzero(tr_rows))
            probe = ridge(h_t, df["y1r"].to_numpy()[r_t])
            probe_lvl = ridge(h_t, df["y1x"].to_numpy()[r_t])
            y1, y5 = df["y1"].to_numpy()[v], df["y5"].to_numpy()[v]
            res = {
                "seed": seed,
                "mean_y1": summarise(daily_ic(dates[v], mean_v, y1)),
                "mean_y5": summarise(daily_ic(dates[v], mean_v, y5), step=5),
                "probe_y1": summarise(daily_ic(dates[v], probe(h_v), y1)),
                "probe_y1_levels": summarise(daily_ic(dates[v], probe_lvl(h_v), y1)),
                "corr_mean_vs_-z1": round(float(daily_ic(dates[v], mean_v, -df["z"].to_numpy()[v]).mean()), 3),
                "corr_mean_vs_-z5": round(float(daily_ic(dates[v], mean_v, -df["z5"].to_numpy()[v]).mean()), 3),
                "probe_r2_z5": None,
            }
            # how well the hidden state encodes the past 5-day return (decodability check)
            z5 = df["z5"].to_numpy()
            ok_t, ok_v = ~np.isnan(z5[r_t]), ~np.isnan(z5[v])
            dec = ridge(h_t[ok_t], z5[r_t][ok_t])
            pred = dec(h_v[ok_v])
            res["probe_r2_z5"] = round(float(1 - np.mean((z5[v][ok_v] - pred) ** 2) / np.var(z5[v][ok_v])), 3)
            per_seed.append(res)
            print(label, json.dumps(res), flush=True)
            del h_t, h_v
        out["arms"][label] = per_seed

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()

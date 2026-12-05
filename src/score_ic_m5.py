"""Re-score the M5 inputs and checkpoints for direction, with a ranking measure.

M5 scored every input in bits per token, which cannot see a direction effect
of the size the literature reports. This script scores the same things by IC:
the rank correlation across stocks on each date between a forecast and the
outcome, averaged over dates.

  A. each raw input column against tomorrow's z and against the one-month
     market-relative return (target m21x), on train from 2005 and on validation;
  B. the predicted mean of every M5 GPT checkpoint against its own target
     (next day for stage 1; m21 or m21x for stage 2), with paired differences
     between arms on the same dates.

Validation and train only; the test split is never scored. One-month targets
overlap, so their t values use Newey-West with 25 lags.

    uv run python src/score_ic_m5.py [--root /path/to/checkout]
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataset  # noqa: E402
import probe_reversal as P  # noqa: E402

SEEDS = (1, 2, 1337)
STAGE1 = {"returns only": "m5_none", "+ market": "m5_mkt", "+ market, IV": "m5_mkt_iv",
          "+ market, earnings": "m5_mkt_earn", "+ market, IV, earnings": "m5_mkt_iv_earn",
          "same, shuffled": "m5_mkt_iv_earn_fshuf", "oracle earnings dates": "m5_oracle"}
STAGE2 = {"returns only": "m5s2_none", "stage 1 set": "m5s2_s1",
          "stage 1 + revisions, surprise, short": "m5s2_s1_all", "same, shuffled": "m5s2_s1_all_fshuf"}
STAGE2X = {"stage 1 set": "m5s2x_s1", "stage 1 + short interest": "m5s2x_s1_short"}
FLAG = {"iv_rv": "has_iv", "iv_term": "has_iv", "iv_chg": "has_iv", "earn_since": "has_earn",
        "earn_due": "has_earn", "rev21": "has_est", "rev63": "has_est", "n_est": "has_est",
        "surp_pct": "has_surp", "surp_px": "has_surp", "short_pct": "has_short",
        "short_chg": "has_short", "dtc": "has_short", "sales_g": "has_fund", "roa": "has_fund"}


def nw(x: np.ndarray, lags: int) -> dict:
    """Mean with a Newey-West t value."""
    x = x[~np.isnan(x)]
    e = x - x.mean()
    s = (e * e).mean()
    for k in range(1, min(lags, len(x) - 1) + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] * e[:-k]).mean()
    return {"ic": round(float(x.mean()), 4), "t": round(float(x.mean() / np.sqrt(s / len(x))), 2),
            "dates": int(len(x))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(P.ROOT))
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default=str(P.ROOT / "results" / "probe" / "m5_ic.json"))
    args = ap.parse_args()
    root = Path(args.root)
    P.ROOT = root
    dataset.TOKEN_DIR = root / "data" / "tokens"

    df = P.build_frame("sp500_v256")
    dates = df["date"].to_numpy()
    d2 = root / "data" / "sp500_v256_m5s2"
    with open(d2 / "meta.pkl", "rb") as f:
        cols = pickle.load(f)["aux_features"]
    aux = np.load(d2 / "all_aux.npy")
    y21 = np.load(d2 / "all_y_m21.npy").astype(np.float64)
    y21x = np.load(d2 / "all_y_m21x.npy").astype(np.float64)
    y21[y21 < 0] = np.nan
    y21x[y21x < 0] = np.nan
    y1 = df["y1"].to_numpy()
    is_val = (df["split"] == "val").to_numpy()
    is_tr = ((df["split"] == "train") & (df["date"] >= "2005-01-01")).to_numpy()
    out = {"inputs": {}, "stage1_next_day": {}, "stage2_m21": {}, "stage2_m21x": {}}

    # A. raw inputs
    for name, flag in FLAG.items():
        x = aux[:, cols.index(name)].astype(np.float64)
        f = aux[:, cols.index(flag)]
        has = f == f.max()
        row = {}
        for split, m in [("train", is_tr), ("val", is_val)]:
            r = np.flatnonzero(m & has)
            row[split] = {"next_day": nw(P.daily_ic(dates[r], x[r], y1[r]).to_numpy(), 10),
                          "m21x": nw(P.daily_ic(dates[r], x[r], y21x[r]).to_numpy(), 25)}
        out["inputs"][name] = row
        print(name, json.dumps(row), flush=True)

    # B. checkpoints
    def score(arms, target, key, lags):
        rows = is_val & ~np.isnan(target)
        if target is y1:
            rows = is_val & df["y1"].notna().to_numpy()
        # run_model reads the output at row r, which needs row r+1 to exist in the series
        nxt = df.groupby(P.SERIES_KEYS, sort=False)["z"].shift(-1).notna().to_numpy()
        rows &= nxt
        v = np.flatnonzero(rows)
        series = {}
        for label, prefix in arms.items():
            ics = []
            for seed in SEEDS:
                model, ckpt = P.load_model(root / "out" / f"{prefix}_s{seed}", args.device)
                assert (ckpt.get("target") or "") == {"stage1_next_day": "", "stage2_m21": "m21",
                                                      "stage2_m21x": "m21x"}[key]
                feats = P.model_features(df, ckpt)
                r, mean, _ = P.run_model(model, df, feats, np.r_[False, rows[:-1]], args.device)
                assert np.array_equal(r, v)
                ics.append(P.daily_ic(dates[v], mean, target[v]))
            s = pd.concat(ics, axis=1)
            series[label] = s.mean(axis=1)
            out[key][label] = {**nw(series[label].to_numpy(), lags),
                               "seed_ics": [round(float(c), 4) for c in s.mean()]}
            print(key, label, json.dumps(out[key][label]), flush=True)
        ref = next(iter(arms))
        for label in list(arms)[1:]:
            diff = (series[label] - series[ref]).to_numpy()
            out[key][label]["vs_" + ref] = nw(diff, lags)
        return series

    score(STAGE1, y1, "stage1_next_day", 10)
    s2 = score(STAGE2, y21, "stage2_m21", 25)
    out["stage2_m21"]["stage 1 + revisions, surprise, short"]["vs_stage 1 set"] = nw(
        (s2["stage 1 + revisions, surprise, short"] - s2["stage 1 set"]).to_numpy(), 25)
    score(STAGE2X, y21x, "stage2_m21x", 25)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()

"""Usage: uv run python src/per_year.py [checkout holding data/ and out/]

Per-year breakdown of validation (2019 / 2020 / 2021): Δ vs histograms, time
gain (real − shuffled, paired by seed), market-input gain, sign accuracy, and
reversal IC (predicted mean and minus yesterday's z). Validation only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataset  # noqa: E402
import probe_reversal as P  # noqa: E402
from evaluate import plan_windows  # noqa: E402

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
P.ROOT = ROOT
dataset.TOKEN_DIR = ROOT / "data" / "tokens"
dev = "mps"

df = P.build_frame("sp500_v256")
tok = df["token"].to_numpy(np.int64)
split, date = df["split"].to_numpy(), df["date"].to_numpy()
year = pd.DatetimeIndex(date).year.to_numpy()
is_val = split == "val"
V = 256
centres = torch.tensor(-4 + (np.arange(V) + 0.5) * 8 / V, dtype=torch.float32, device=dev)


def hist_logp(mask):
    h = np.bincount(tok[mask], minlength=V) + 0.5
    return np.log2(h / h.sum())


lp_all = hist_logp(split == "train")
lp_rec = hist_logp((split == "train") & (date >= np.datetime64("2005-01-01")))


@torch.no_grad()
def score(run):
    """logp of every val token (row r) and predicted mean made at r-1."""
    m, ck = P.load_model(ROOT / "out" / run, dev)
    feats = P.model_features(df, ck)
    jobs = []
    for idx in df.groupby(P.SERIES_KEYS, sort=False).indices.values():
        o, n = int(idx[0]), len(idx)
        t = is_val[o:o + n]
        for a, hi, lo in plan_windows(t, 256, 32):
            jobs.append((o, a, hi, lo, t))
    jobs.sort(key=lambda j: j[2] - j[1])
    rows, lps, mus, pup = [], [], [], []
    i = 0
    while i < len(jobs):
        L = jobs[i][2] - jobs[i][1]
        b = []
        while i < len(jobs) and len(b) < 256 and jobs[i][2] - jobs[i][1] == L:
            b.append(jobs[i]); i += 1
        x = torch.from_numpy(np.stack([tok[o + a:o + hi] for o, a, hi, *_ in b])).to(dev)
        f = None if feats is None else torch.from_numpy(
            np.stack([feats[o + a:o + hi] for o, a, hi, *_ in b])).to(dev)
        lsm = torch.log_softmax(m(x, f)[0].float(), -1)
        mu = (lsm.exp() @ centres).cpu().numpy()
        up = lsm[..., V // 2:].exp().sum(-1).cpu().numpy()
        lsm = lsm.cpu().numpy()
        for k, (o, a, hi, lo, t) in enumerate(b):
            pos = np.arange(lo, hi + 1); pos = pos[t[pos]]
            j = pos - a - 1
            rows.append(o + pos); lps.append(lsm[k, j, tok[o + pos]] / np.log(2))
            mus.append(mu[k, j]); pup.append(up[k, j])
    r = np.concatenate(rows); order = np.argsort(r)
    return (r[order], np.concatenate(lps)[order], np.concatenate(mus)[order],
            np.concatenate(pup)[order])


def boot_ci(g, d, n=1000):
    s = pd.Series(g).groupby(d).agg(["sum", "count"])
    rng = np.random.default_rng(0)
    k = rng.integers(0, len(s), (n, len(s)))
    v = s["sum"].to_numpy()[k].sum(1) / s["count"].to_numpy()[k].sum(1)
    return np.percentile(v, [2.5, 97.5])


res = {}
rows = None
for arm, pre in [("real", "sp500_v256"), ("shuf", "sp500_v256_shuf0"), ("mkt", "m4b_mkt")]:
    for s in (1, 2, 1337):
        r, lp, mu, up = score(f"{pre}_s{s}")
        if rows is None:
            rows = r
        assert np.array_equal(rows, r)
        res[(arm, s)] = (lp, mu, up)
        print("scored", arm, s, flush=True)

yr, dt, t = year[rows], date[rows], tok[rows]
z, y_next = df["z"].to_numpy()[rows], t >= V // 2
la, lr = lp_all[t], lp_rec[t]
# reversal IC: forecast made at r-1 for token r, plain signal = -z at r-1
zprev = df.groupby(P.SERIES_KEYS, sort=False)["z"].shift(1).to_numpy()[rows]

out = []
for Y in [2019, 2020, 2021, "all"]:
    sel = np.ones(len(rows), bool) if Y == "all" else yr == Y
    row = {"year": Y, "tokens": int(sel.sum()),
           "H0_all": -la[sel].mean(), "H0_2005": -lr[sel].mean(),
           "vol_scale_sd_z": z[sel].std()}
    for arm in ["real", "shuf", "mkt"]:
        H = np.mean([-res[(arm, s)][0][sel].mean() for s in (1, 2, 1337)])
        row[f"d_{arm}"] = row["H0_all"] - H
        row[f"d2005_{arm}"] = row["H0_2005"] - H
    tg = np.mean([res[("real", s)][0] - res[("shuf", s)][0] for s in (1, 2, 1337)], axis=0)
    mg = np.mean([res[("mkt", s)][0] - res[("real", s)][0] for s in (1, 2, 1337)], axis=0)
    row["time_gain"] = tg[sel].mean(); row["time_ci"] = boot_ci(tg[sel], dt[sel])
    row["mkt_gain"] = mg[sel].mean(); row["mkt_ci"] = boot_ci(mg[sel], dt[sel])
    row["time_gain_seeds"] = [float((res[("real", s)][0] - res[("shuf", s)][0])[sel].mean()) for s in (1, 2, 1337)]
    row["sign_acc_real"] = np.mean([((res[("real", s)][2] >= .5) == y_next)[sel].mean() for s in (1, 2, 1337)])
    row["always_up"] = y_next[sel].mean()
    for name, sig in [("ic_mean_real", np.mean([res[("real", s)][1] for s in (1, 2, 1337)], 0)),
                      ("ic_mean_mkt", np.mean([res[("mkt", s)][1] for s in (1, 2, 1337)], 0)),
                      ("ic_minus_z", -zprev)]:
        ic = P.daily_ic(dt[sel], sig[sel], z[sel])
        row[name] = P.summarise(ic)
    out.append(row)

pd.set_option("display.width", 250)
for row in out:
    print({k: (np.round(v, 4) if isinstance(v, (float, np.floating, np.ndarray)) else v) for k, v in row.items()})

"""M7b: does the predicted spread follow the market regime?

For each trained model, score validation and compare predicted with realised
variance of z, by fifth of past market turbulence: the cross-sectional mean z^2
over all stocks in the 21 trading days before the forecast date (known at the
forecast close). A model that reads the regime has realised / predicted near 1
in every fifth; the M4 model goes from 0.81 (calm) to 1.41 (turbulent).

    uv run python src/m7b_regime.py                       # all MODELS
    uv run python src/m7b_regime.py --runs m5_mkt_iv_s1337

Also reports: the slope of realised z^2 on predicted variance (1 = reacts the
right amount), Feb-May 2020 alone, delta overall and in the most turbulent
fifth, tail reliability in the top decile of predicted risk, and the leverage
check (predicted spread after a -2 sigma day vs after a +2 sigma day).
Per-row scores: out/<run>/m7b_scores.npz. Summary: results/m7b/regime.json, regime.md.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from dataset import SERIES_KEYS, load_tokens  # noqa: E402
from evaluate import cluster_bootstrap_ci, histogram_logp, plan_windows  # noqa: E402
from tokenise import bin_centres  # noqa: E402

RES = ROOT / "results" / "m7b"
TOKENS = "sp500_v256"
LN2 = float(np.log(2.0))
CENTRES = bin_centres(256, 4.0)
MODELS = ["sp500_v256_s1337", "m4b_none_s1337", "m4b_mkt_s1337", "m5_none_s1337", "m5_mkt_s1337",
          "m5_mkt_iv_s1337", "m5_mkt_earn_s1337", "m5_mkt_iv_earn_s1337", "m5_mkt_iv_earn_fshuf_s1337"]


def load_any(run, device, df):
    """(model, feats or None, kind). Plain GPT for M4 runs, GPTAux otherwise."""
    ckpt = torch.load(ROOT / "out" / run / "ckpt.pt", map_location="cpu", weights_only=False)
    if "aux_cols" not in ckpt:
        from evaluate import load_model
        return load_model(ROOT / "out" / run, device)[0], None, "gpt"
    from evaluate_aux import load_model
    model, ckpt = load_model(ROOT / "out" / run, device)
    feats = None
    if ckpt["aux_cols"]:
        data_dir = ROOT / "data" / ckpt["dataset"]
        if (data_dir / "all_aux.npy").exists():
            feats = np.load(data_dir / "all_aux.npy")[:, ckpt["aux_cols"]]
        else:  # M4b datasets built before all_aux.npy existed
            from aux_features import compute_features, shuffle_features, standardise
            f = standardise(compute_features(df), (df["split"] == "train").to_numpy())
            if "_fshuf" in ckpt["dataset"]:
                f = shuffle_features(df, f, int(ckpt["dataset"].rsplit("_fshuf", 1)[1]))
            feats = f[ckpt["aux_features"]].to_numpy(np.float32)
        assert len(feats) == len(df)
    return model, feats, "aux"


@torch.no_grad()
def score(model, feats, kind, df, device, block=256, stride=32, batch_size=256):
    """Per val row: log2 p(true), predicted E[z^2], P(z<-2), P(|z|>3). Sorted by row."""
    toks = df["token"].to_numpy(np.int64)
    jobs, offset = [], 0
    for _, g in df.groupby(SERIES_KEYS, sort=False):
        is_t = (g["split"] == "val").to_numpy()
        for a, hi, lo in plan_windows(is_t, block, stride):
            jobs.append((offset, a, hi, lo, is_t))
        offset += len(g)
    jobs.sort(key=lambda j: j[2] - j[1])
    c = torch.tensor(CENTRES, dtype=torch.float32, device=device)
    down = torch.zeros(256, device=device)
    down[:64] = 1
    tail3 = torch.zeros(256, device=device)
    tail3[:32] = 1
    tail3[224:] = 1
    out = {k: [] for k in ["row", "lp", "pv", "p_dn2", "p_abs3"]}
    i = 0
    while i < len(jobs):
        L = jobs[i][2] - jobs[i][1]
        batch = []
        while i < len(jobs) and len(batch) < batch_size and jobs[i][2] - jobs[i][1] == L:
            batch.append(jobs[i])
            i += 1
        x = torch.from_numpy(np.stack([toks[o + a:o + hi] for o, a, hi, *_ in batch])).to(device)
        if kind == "gpt":
            y = torch.from_numpy(np.stack([toks[o + a + 1:o + hi + 1] for o, a, hi, *_ in batch])).to(device)
            logits = model(x, y)[0]
        else:
            f = None if feats is None else torch.from_numpy(
                np.stack([feats[o + a:o + hi] for o, a, hi, *_ in batch])).to(device)
            logits = model(x, f)[0]
        lsm = torch.log_softmax(logits.float(), -1)
        P = lsm.exp()
        pv, pd2, pa3 = (P * c ** 2).sum(-1).cpu().numpy(), (P @ down).cpu().numpy(), (P @ tail3).cpu().numpy()
        lsm = lsm.cpu().numpy()
        for k, (o, a, hi, lo, is_t) in enumerate(batch):
            pos = np.arange(lo, hi + 1)
            pos = pos[is_t[pos]]
            j = pos - a - 1
            out["row"].append(o + pos)
            out["lp"].append(lsm[k, j, toks[o + pos]] / LN2)
            out["pv"].append(pv[k, j])
            out["p_dn2"].append(pd2[k, j])
            out["p_abs3"].append(pa3[k, j])
    out = {k: np.concatenate(v) for k, v in out.items()}
    o = np.argsort(out["row"])
    return {k: v[o] for k, v in out.items()}


def market_turbulence(df, window=21):
    """Per date: mean over the previous `window` dates of the cross-sectional mean z^2 (bin centres)."""
    z2 = pd.Series(CENTRES[df["token"].to_numpy()] ** 2, index=df["date"])
    daily = z2.groupby(level=0).mean().sort_index()
    return daily.rolling(window).mean().shift(1)


def context(df, rows):
    """Things every model is judged on, computed once."""
    ev = df.iloc[rows]
    tok = ev["token"].to_numpy()
    turb = ev["date"].map(market_turbulence(df)).to_numpy()
    keys = df[SERIES_KEYS].to_numpy()
    same = (keys[rows - 1] == keys[rows]).all(1)
    zprev = CENTRES[df["token"].to_numpy()[rows - 1]]
    return {
        "tok": tok, "z2": CENTRES[tok] ** 2, "dates": ev["date"].to_numpy(),
        "quint": pd.qcut(turb, 5, labels=False),
        "covid": ((ev["date"] >= "2020-02-20") & (ev["date"] <= "2020-05-31")).to_numpy(),
        "hist": histogram_logp(df.loc[df["split"] == "train", "token"].to_numpy(), 256)[tok],
        "after_dn": same & (zprev < -2), "after_up": same & (zprev > 2), "after_calm": same & (np.abs(zprev) < 1),
    }


def summarise(s, cx):
    z2, pv, q = cx["z2"], s["pv"], cx["quint"]
    gain = s["lp"] - cx["hist"]
    r = {"delta": round(float(gain.mean()), 4)}
    r["ratio_by_fifth"] = [round(float(z2[q == k].mean() / pv[q == k].mean()), 3) for k in range(5)]
    r["pred_by_fifth"] = [round(float(pv[q == k].mean()), 3) for k in range(5)]
    r["real_by_fifth"] = [round(float(z2[q == k].mean()), 3) for k in range(5)]
    r["slope"] = round(float(np.polyfit(pv, z2, 1)[0]), 3)
    r["ratio_covid"] = round(float(z2[cx["covid"]].mean() / pv[cx["covid"]].mean()), 3)
    r["slope_ex_covid"] = round(float(np.polyfit(pv[~cx["covid"]], z2[~cx["covid"]], 1)[0]), 3)
    top = q == 4
    lo, hi = cluster_bootstrap_ci(gain[top], cx["dates"][top])
    r["delta_top_fifth"] = [round(float(gain[top].mean()), 4), round(lo, 4), round(hi, 4)]
    for ev, hit in [("p_dn2", cx["tok"] < 64), ("p_abs3", (cx["tok"] < 32) | (cx["tok"] >= 224))]:
        d = s[ev] >= np.quantile(s[ev], 0.9)
        r[f"top_decile_{ev}"] = [round(float(s[ev][d].mean()), 4), round(float(hit[d].mean()), 4)]
    r["spread_after_dn_vs_up"] = [round(float(pv[cx["after_dn"]].mean() / pv[cx["after_calm"]].mean()), 3),
                                  round(float(pv[cx["after_up"]].mean() / pv[cx["after_calm"]].mean()), 3)]
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", default=",".join(MODELS))
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    df = load_tokens(TOKENS)
    RES.mkdir(parents=True, exist_ok=True)
    path = RES / "regime.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    cx = None
    for run in a.runs.split(","):
        f = ROOT / "out" / run / "m7b_scores.npz"
        if f.exists():
            s = dict(np.load(f))
        else:
            model, feats, kind = load_any(run, a.device, df)
            s = score(model, feats, kind, df, a.device)
            np.savez_compressed(f, **s)
        if cx is None:
            cx = context(df, s["row"])
            z2, dn, up, calm = cx["z2"], cx["after_dn"], cx["after_up"], cx["after_calm"]
            res["realised"] = {"real_by_fifth": [round(float(z2[cx["quint"] == k].mean()), 3) for k in range(5)],
                               "spread_after_dn_vs_up": [round(float(z2[dn].mean() / z2[calm].mean()), 3),
                                                         round(float(z2[up].mean() / z2[calm].mean()), 3)]}
        assert np.array_equal(s["row"], np.load(ROOT / "out" / a.runs.split(",")[0] / "m7b_scores.npz")["row"])
        res[run] = summarise(s, cx)
        print(run, json.dumps(res[run]), flush=True)
    path.write_text(json.dumps(res, indent=1))
    lines = ["| model | Δ | realised ÷ predicted variance, calm → turbulent fifth | slope | Feb–May 2020 ratio | Δ, most turbulent fifth | top-decile P(z<−2): predicted / realised | spread after −2σ / +2σ day |",
             "|---|---|---|---|---|---|---|---|"]
    for run, r in res.items():
        if run == "realised":
            continue
        lines.append(f"| {run} | {r['delta']:.4f} | {' / '.join(f'{x:.2f}' for x in r['ratio_by_fifth'])} | {r['slope']:.2f} | "
                     f"{r['ratio_covid']:.2f} | {r['delta_top_fifth'][0]:.4f} [{r['delta_top_fifth'][1]:.4f}, {r['delta_top_fifth'][2]:.4f}] | "
                     f"{r['top_decile_p_dn2'][0]:.3f} / {r['top_decile_p_dn2'][1]:.3f} | "
                     f"{r['spread_after_dn_vs_up'][0]:.2f} / {r['spread_after_dn_vs_up'][1]:.2f} |")
    rr = res["realised"]
    lines.append(f"\nRealised variance by fifth: {rr['real_by_fifth']}. Realised spread after a −2σ / +2σ day "
                 f"(relative to after a |z|<1 day): {rr['spread_after_dn_vs_up']}.")
    (RES / "regime.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

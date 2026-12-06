"""M7b: the step 3 regime temperature applied on top of other models.

For each run, the validation logits are collected once (any model kind, via
m7b_regime.load_any), then log T = a + b*log(turbulence / median) is fitted
leaving one validation year out, exactly as in m7b_posthoc.py, so every row is
scored out of sample. The question: does the post-hoc fix still help a model
that already sees market turbulence (or is bigger)?

    uv run python src/m7b_combined.py --runs m7b_s1_turb_s1337,m5_mkt_iv_earn_s1337,m7_p27

Results: results/m7b/combined.json and combined.md; per-row scores of each
regime-T model in out/<run>/m7b_combined_scores.npz.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from dataset import SERIES_KEYS, load_tokens  # noqa: E402
from evaluate import cluster_bootstrap_ci, plan_windows  # noqa: E402
from m7b_posthoc import LN2, apply, fit  # noqa: E402
from m7b_regime import TOKENS, context, load_any, market_turbulence, summarise  # noqa: E402

RES = ROOT / "results" / "m7b"


@torch.no_grad()
def collect_logits(run, df, device, split="val", stride=32, batch_size=256):
    """(rows sorted, float16 logits (n, 256)) for every `split` row, scored once."""
    model, feats, kind = load_any(run, device, df)
    block = model.config.block_size
    toks = df["token"].to_numpy(np.int64)
    jobs, offset = [], 0
    for _, g in df.groupby(SERIES_KEYS, sort=False):
        is_t = (g["split"] == split).to_numpy()
        for a, hi, lo in plan_windows(is_t, block, stride):
            jobs.append((offset, a, hi, lo, is_t))
        offset += len(g)
    jobs.sort(key=lambda j: j[2] - j[1])
    rows, lgs = [], []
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
        logits = logits.float().cpu().numpy()
        for k, (o, a, hi, lo, is_t) in enumerate(batch):
            pos = np.arange(lo, hi + 1)
            pos = pos[is_t[pos]]
            rows.append(o + pos)
            lgs.append(logits[k, pos - a - 1].astype(np.float16))
    rows, lgs = np.concatenate(rows), np.concatenate(lgs)
    o = np.argsort(rows)
    del model
    if device == "mps":
        torch.mps.empty_cache()
    return rows[o], lgs[o]


def regime_t(lg, tok, x, years):
    """Leave-one-year-out regime T. Returns T=1 scores, LOYO scores, folds, full-validation fit."""
    base = apply(lg, x, np.zeros(2))
    base = {"lp": base["lsm"][np.arange(len(tok)), tok] / LN2, **{f: base[f] for f in ["pv", "p_dn2", "p_abs3"]}}
    sc = {f: np.empty(len(tok)) for f in ["lp", "pv", "p_dn2", "p_abs3"]}
    folds = {}
    for y in (2019, 2020, 2021):
        tr, te = years != y, years == y
        th = fit(lg[tr], tok[tr], x[tr], True)
        folds[f"held out {y}"] = [round(float(th[0]), 4), round(float(th[1]), 4)]
        o = apply(lg[te], x[te], th)
        sc["lp"][te] = o["lsm"][np.arange(te.sum()), tok[te]] / LN2
        for f in ["pv", "p_dn2", "p_abs3"]:
            sc[f][te] = o[f]
        print("  fold", y, th.round(4), flush=True)
    th = fit(lg, tok, x, True)
    return base, sc, folds, [round(float(th[0]), 4), round(float(th[1]), 4)]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--runs", default="m7b_s1_turb_s1337,m5_mkt_iv_earn_s1337,m7_p27")
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    df = load_tokens(TOKENS)
    turb_by_date = market_turbulence(df)
    ref = np.load(ROOT / "out" / "sp500_v256_s1337" / "m7b_posthoc_scores.npz")   # M4 + regime T (step 3)
    rows0 = ref["row"]
    cx = context(df, rows0)
    tok = cx["tok"]
    turb = df.iloc[rows0]["date"].map(turb_by_date).to_numpy()
    x = np.log(turb / np.median(turb))
    years = df.iloc[rows0]["date"].dt.year.to_numpy()
    out = RES / "combined.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    res["median_turbulence_val"] = float(np.median(turb))
    m4T = ref["lp"]
    for run in a.runs.split(","):
        print(run, flush=True)
        rows, lg = collect_logits(run, df, a.device)
        assert np.array_equal(rows, rows0)
        lg = lg.astype(np.float32)
        base, sc, folds, full = regime_t(lg, tok, x, years)
        del lg
        np.savez_compressed(ROOT / "out" / run / "m7b_combined_scores.npz", row=rows0, **sc)
        r = {"T=1": summarise(base, cx), "regime T": summarise(sc, cx), "folds": folds, "fit_all_val": full}
        for key, d in [("regime_T_vs_T1", sc["lp"] - base["lp"]), ("regime_T_vs_M4_regime_T", sc["lp"] - m4T)]:
            lo, hi = cluster_bootstrap_ci(d, cx["dates"])
            r[key] = [round(float(d.mean()), 4), round(lo, 4), round(hi, 4)]
        res[run] = r
        out.write_text(json.dumps(res, indent=1))
        print(json.dumps({k: v for k, v in r.items()}, indent=None)[:1500], flush=True)
    lines = ["Validation 2019–21. Regime T fitted leaving one year out (every row out of sample); intervals resample dates.\n",
             "| model | Δ | realised ÷ predicted variance, calm → turbulent fifth | Feb–May 2020 | Δ, top fifth | "
             "top-decile P(z<−2) pred / real | top-decile P(|z|>3) pred / real | regime T vs T=1 [95%] | vs M4 + regime T [95%] | b (LOYO folds) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for run, r in res.items():
        if not isinstance(r, dict):
            continue
        for v in ["T=1", "regime T"]:
            s = r[v]
            extra = (f"{r['regime_T_vs_T1'][0]:+.4f} [{r['regime_T_vs_T1'][1]:+.4f}, {r['regime_T_vs_T1'][2]:+.4f}] | "
                     f"{r['regime_T_vs_M4_regime_T'][0]:+.4f} [{r['regime_T_vs_M4_regime_T'][1]:+.4f}, {r['regime_T_vs_M4_regime_T'][2]:+.4f}] | "
                     f"{' / '.join(str(f[1]) for f in r['folds'].values())}") if v == "regime T" else " | | "
            lines.append(f"| {run}, {v} | {s['delta']:.4f} | {' / '.join(f'{q:.2f}' for q in s['ratio_by_fifth'])} | "
                         f"{s['ratio_covid']:.2f} | {s['delta_top_fifth'][0]:.4f} | "
                         f"{s['top_decile_p_dn2'][0]:.3f} / {s['top_decile_p_dn2'][1]:.3f} | "
                         f"{s['top_decile_p_abs3'][0]:.3f} / {s['top_decile_p_abs3'][1]:.3f} | {extra} |")
    (RES / "combined.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

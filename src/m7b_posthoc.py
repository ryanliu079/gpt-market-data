"""M7b step 3: a post-hoc fix. Temperature that depends on past market turbulence.

    log T = a + b * log(turbulence / median),  logits -> logits / T

turbulence is the cross-sectional mean z^2 over the 21 dates before the forecast
date (m7b_regime.market_turbulence), known at the forecast close. a and b are
fitted by maximum likelihood, leaving one validation year out: fit on two years,
apply to the third, so every row is scored out of sample. A single constant
temperature (b = 0) is fitted the same way for comparison.

Needs the M4 logits from `m7_analysis.py logits`.

    uv run python src/m7b_posthoc.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from dataset import load_tokens  # noqa: E402
from m7_analysis import load_logits  # noqa: E402
from m7b_regime import CENTRES, TOKENS, context, market_turbulence, summarise  # noqa: E402

RUN = "sp500_v256_s1337"
RES = ROOT / "results" / "m7b"
LN2 = float(np.log(2.0))


def nll_and_grad(lg, tok, x, a, b, chunk=65536):
    """Mean NLL (nats) of logits / exp(a + b x), with gradients for a, b."""
    a = torch.tensor(a, dtype=torch.float64, requires_grad=True)
    b = torch.tensor(b, dtype=torch.float64, requires_grad=True)
    total = 0.0
    for s in range(0, len(tok), chunk):
        T = torch.exp(a + b * torch.from_numpy(x[s:s + chunk]))
        lp = torch.log_softmax(torch.from_numpy(lg[s:s + chunk]).double() / T[:, None], -1)
        loss = -lp[torch.arange(len(T)), torch.from_numpy(tok[s:s + chunk])].sum() / len(tok)
        loss.backward()
        total += loss.item()
    return total, np.array([a.grad.item(), b.grad.item()])


def fit(lg, tok, x, with_b=True, iters=60):
    """Newton-free: Adam on (a, b); the problem is smooth and two-dimensional."""
    th = np.zeros(2)
    m, v = np.zeros(2), np.zeros(2)
    lr = 0.02
    for t in range(1, iters + 1):
        _, g = nll_and_grad(lg, tok, x, th[0], th[1] if with_b else 0.0)
        if not with_b:
            g[1] = 0.0
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
        th -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-12)
    return th


def apply(lg, x, th, chunk=65536):
    """Per row: log2 p(true) needs tok, so return the tempered softmax pieces we need."""
    out = {"pv": [], "p_dn2": [], "p_abs3": [], "lsm": []}
    c2 = torch.tensor(CENTRES ** 2)
    for s in range(0, len(x), chunk):
        T = torch.exp(th[0] + th[1] * torch.from_numpy(x[s:s + chunk]))
        lsm = torch.log_softmax(torch.from_numpy(lg[s:s + chunk]).double() / T[:, None], -1)
        P = lsm.exp()
        out["pv"].append((P * c2).sum(-1).numpy())
        out["p_dn2"].append(P[:, :64].sum(-1).numpy())
        out["p_abs3"].append((P[:, :32].sum(-1) + P[:, 224:].sum(-1)).numpy())
        out["lsm"].append(lsm.float().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def main():
    rows, logits, order = load_logits(RUN)
    lg = np.asarray(logits[order], dtype=np.float32)
    df = load_tokens(TOKENS)
    cx = context(df, rows)
    tok = cx["tok"]
    turb = df.iloc[rows]["date"].map(market_turbulence(df)).to_numpy()
    x = np.log(turb / np.median(turb))
    years = df.iloc[rows]["date"].dt.year.to_numpy()

    res = {"run": RUN, "folds": {}}
    variants = {"constant T": False, "regime T": True}
    scores = {k: {f: np.empty(len(tok)) for f in ["lp", "pv", "p_dn2", "p_abs3"]} for k in variants}
    for y in (2019, 2020, 2021):
        tr, te = years != y, years == y
        for name, with_b in variants.items():
            th = fit(lg[tr], tok[tr], x[tr], with_b)
            res["folds"][f"{name}, held out {y}"] = [round(float(th[0]), 4), round(float(th[1]), 4)]
            o = apply(lg[te], x[te], th)
            scores[name]["lp"][te] = o["lsm"][np.arange(te.sum()), tok[te]] / LN2
            for f in ["pv", "p_dn2", "p_abs3"]:
                scores[name][f][te] = o[f]
            print(name, y, th.round(4), flush=True)
    np.savez_compressed(ROOT / "out" / RUN / "m7b_posthoc_scores.npz", row=rows, **scores["regime T"])
    base = apply(lg, x, np.zeros(2))
    base = {"lp": base["lsm"][np.arange(len(tok)), tok] / LN2, **{f: base[f] for f in ["pv", "p_dn2", "p_abs3"]}}
    res["M4, T = 1"] = summarise(base, cx)
    for name in variants:
        res[name] = summarise(scores[name], cx)
        res[name]["change_vs_T1_bits"] = round(float((scores[name]["lp"] - base["lp"]).mean()), 5)
    # the full-validation fit, for the record (what M8 would freeze)
    th = fit(lg, tok, x, True)
    res["regime T fitted on all validation"] = [round(float(th[0]), 4), round(float(th[1]), 4)]
    res["median_turbulence_val"] = float(np.median(turb))
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "posthoc.json").write_text(json.dumps(res, indent=1))
    for k in ["M4, T = 1", "constant T", "regime T"]:
        r = res[k]
        print(f"{k:12s} Δ {r['delta']:.4f}  ratio {r['ratio_by_fifth']}  slope {r['slope']}  covid {r['ratio_covid']}  "
              f"top5th Δ {r['delta_top_fifth']}  topdec P(z<-2) {r['top_decile_p_dn2']}  P(|z|>3) {r['top_decile_p_abs3']}  "
              f"{'' if k.startswith('M4') else 'change ' + str(r['change_vs_T1_bits'])}")


if __name__ == "__main__":
    main()

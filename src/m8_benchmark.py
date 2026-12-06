"""M8 volatility-model benchmark: is the GPT a better risk model than GARCH?

Baselines, each turned into probabilities over the same 256 z bins and scored on
the same validation rows as the GPT:

    histogram    train token histogram (H0 of every Δ)
    EWMA-normal  z ~ N(0, 1): the tokeniser's own EWMA sigma as the forecast
    EWMA-t       z ~ standardised Student-t, one nu fitted on train z (pooled)
    GARCH-t      GARCH(1,1), constant mean, standardised-t errors, per stock
    GJR-GARCH-t  as GARCH-t plus the leverage term (falls raise vol more)

GARCH parameters are fitted per stock series on train returns from June 2001
(decimal prices) to 2018; series with fewer than 750 such returns get the
median parameters of the fitted ones. The fitted model is then run forward
with fixed parameters up to 2021-12-31, giving a forecast for each day from
data up to the day before. Nothing after 2021 is read.

Bin probabilities: the forecast density of r_{t+1} is mu + s * eps; the bins
are edges in z = r / sigma_EWMA, so P(bin k) = F((e_{k+1} sigma - mu) / s) -
F((e_k sigma - mu) / s), with the end bins open (clip mass included).

    uv run python src/m8_benchmark.py fit       # returns, sigma, fits -> out/m8/
    uv run python src/m8_benchmark.py score     # table -> results/m8/benchmark.{json,md}, then plots
    uv run python src/m8_benchmark.py plots     # redraw results/m8/benchmark_*.png
"""

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from dataset import SERIES_KEYS, load_tokens  # noqa: E402
from tokenise import TokeniserConfig, ewma_sigma  # noqa: E402

TOKENS = "sp500_v256"
RAW = ROOT / "data" / "raw_sp500"
OUT = ROOT / "out" / "m8"
RES = ROOT / "results" / "m8"
CFG = TokeniserConfig()
FIT_FROM = "2001-06-01"
LAST_DATE = pd.Timestamp(CFG.val_end)      # nothing after validation is read
MIN_FIT = 750
EDGES = np.linspace(-CFG.clip, CFG.clip, CFG.vocab_size + 1)
LN2 = float(np.log(2.0))


# ------------------------------------------------------- returns and sigma

def series_returns(ric: str, last_date=LAST_DATE) -> pd.DataFrame:
    """r and the tokeniser's sigma per token row of one ticker, up to last_date (default 2021-12-31).

    Mirrors tokenise.tokenise_series (same segments, burn-in and keep rule).
    """
    raw = pd.read_parquet(RAW / f"{ric}.parquet")
    raw = raw[raw["date"] <= last_date]
    dates = pd.DatetimeIndex(raw["date"])
    closes = raw["close"].to_numpy(np.float64)
    gap = np.diff(dates.values).astype("timedelta64[D]").astype(np.int64)
    starts = np.concatenate([[0], np.where(gap > CFG.max_gap_days)[0] + 1, [len(dates)]])
    parts = []
    for seg, (a, b) in enumerate(zip(starts[:-1], starts[1:])):
        p = closes[a:b]
        if len(p) < CFG.burn_in + 2:
            continue
        r = np.diff(np.log(p))
        sigma = ewma_sigma(r, CFG.ewma_lambda, CFG.burn_in)
        keep = np.isfinite(sigma) & (sigma > 0)
        parts.append(pd.DataFrame({"ric": ric, "segment": seg, "date": dates[a + 1:b][keep],
                                   "r": r[keep], "sigma": sigma[keep]}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def fit_one(args):
    """Fit GARCH-t and GJR-GARCH-t on one series' train returns. Returns params or None."""
    key, r_train = args
    from arch import arch_model
    out = {"key": key, "n": len(r_train)}
    if len(r_train) < MIN_FIT:
        return out
    for name, o in [("garch", 0), ("gjr", 1)]:
        try:
            res = arch_model(100 * r_train, mean="Constant", vol="GARCH", p=1, o=o, q=1, dist="t").fit(
                disp="off", show_warning=False)
            if res.convergence_flag == 0:
                out[name] = res.params.to_dict()
        except Exception as e:  # noqa: BLE001  (record and fall back to the pooled params)
            out[f"{name}_error"] = str(e)[:100]
    return out


def filter_series(r, params, o):
    """One-step-ahead (mu, sd) for every return of a series, with fixed params (r in units, not %)."""
    from arch import arch_model
    am = arch_model(100 * r, mean="Constant", vol="GARCH", p=1, o=o, q=1, dist="t")
    names = ["mu", "omega", "alpha[1]"] + (["gamma[1]"] if o else []) + ["beta[1]", "nu"]
    res = am.fix([params[k] for k in names])
    return params["mu"] / 100, res.conditional_volatility / 100, params["nu"]


def fit(workers=6):
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_tokens(TOKENS)
    df = df[df["split"] != "test"]
    val_rics = df.loc[df["split"] == "val", "ric"].unique()
    rs = pd.concat([series_returns(r) for r in val_rics], ignore_index=True)
    m = df[df["ric"].isin(val_rics)].merge(rs, on=["ric", "segment", "date"], how="left", validate="1:1")
    assert m["r"].notna().all(), "token rows without a recomputed return"
    zerr = np.abs(m["r"] / m["sigma"] - m["z"]).max()
    assert zerr < 1e-9, f"recomputed z differs from the token table by {zerr}"
    print(f"{len(val_rics)} tickers with validation rows; z reproduced to {zerr:.1e}", flush=True)

    jobs = []
    for key, g in m.groupby(SERIES_KEYS, sort=False):
        if (g["split"] == "val").any():
            tr = g[(g["split"] == "train") & (g["date"] >= FIT_FROM)]["r"].to_numpy()
            jobs.append((key, tr))
    with Pool(workers) as pool:
        fits = pool.map(fit_one, jobs, chunksize=4)
    params = {"garch": [f["garch"] for f in fits if "garch" in f], "gjr": [f["gjr"] for f in fits if "gjr" in f]}
    pooled = {k: pd.DataFrame(v).median().to_dict() for k, v in params.items()}
    print({k: len(v) for k, v in params.items()}, "series fitted of", len(fits), flush=True)
    print("median params:", json.dumps({k: {p: round(x, 4) for p, x in v.items()} for k, v in pooled.items()}))

    # pooled nu for EWMA-t: fit a standardised t to train z (2001-18) by maximum likelihood
    from scipy import optimize, stats
    ztr = df.loc[(df["split"] == "train") & (df["date"] >= FIT_FROM), "z"].to_numpy()
    ztr = ztr[np.abs(ztr) < 50]

    def nll(nu):
        s = np.sqrt(nu / (nu - 2))
        return -(stats.t.logpdf(ztr * s, nu) + np.log(s)).mean()
    nu_ewma = optimize.minimize_scalar(nll, bounds=(2.05, 60), method="bounded").x
    print("EWMA-t nu:", round(nu_ewma, 3), flush=True)

    # forward filter every series that has validation rows, with fixed params
    fmap = {f["key"]: f for f in fits}
    cols = {k: np.full(len(m), np.nan) for k in ["garch_mu", "garch_sd", "garch_nu", "gjr_mu", "gjr_sd", "gjr_nu"]}
    used_pooled = {"garch": 0, "gjr": 0}
    for key, idx in m.groupby(SERIES_KEYS, sort=False).indices.items():
        if key not in fmap:
            continue
        r = m["r"].to_numpy()[idx]
        for name, o in [("garch", 0), ("gjr", 1)]:
            prm = fmap[key].get(name)
            if prm is None:
                prm, used_pooled[name] = pooled[name], used_pooled[name] + 1
            mu, sd, nu = filter_series(r, prm, o)
            cols[f"{name}_mu"][idx], cols[f"{name}_sd"][idx], cols[f"{name}_nu"][idx] = mu, sd, nu
    for k, v in cols.items():
        m[k] = v
    keep = m[m["split"] == "val"][["ric", "segment", "date", "z", "token", "r", "sigma", *cols]]
    keep.to_parquet(OUT / "val_forecasts.parquet", index=False)
    meta = {"tickers": int(len(val_rics)), "series": len(fits), "fitted": {k: len(v) for k, v in params.items()},
            "used_pooled": used_pooled, "pooled_params": pooled, "ewma_t_nu": float(nu_ewma),
            "fit_from": FIT_FROM, "min_fit": MIN_FIT}
    (OUT / "fit_meta.json").write_text(json.dumps(meta, indent=1))
    # the fitted parameters themselves, frozen for the final test run (src/final_test.py)
    per = {f"{f['key'][0]}|{f['key'][1]}": {k: f[k] for k in ("garch", "gjr") if k in f} for f in fits}
    (OUT / "garch_params.json").write_text(json.dumps(
        {"per_series": per, "pooled": pooled, "ewma_t_nu": float(nu_ewma), "fit_from": FIT_FROM,
         "min_fit": MIN_FIT, "units": "percent returns (arch convention)"}, indent=0))
    print(json.dumps({k: v for k, v in meta.items() if k != "pooled_params"}), flush=True)


# ------------------------------------------------------------------ scoring

def bin_probs(loc, scale, nu, sigma):
    """P over the 256 z bins for z = r/sigma with r = loc + scale * eps, eps standardised t(nu)."""
    from scipy import stats
    u = (EDGES[None, 1:-1] * sigma[:, None] - loc[:, None]) / scale[:, None]
    if np.isinf(nu).all():
        F = stats.norm.cdf(u)
    else:
        F = stats.t.cdf(u * np.sqrt(nu / (nu - 2))[:, None], nu[:, None])
    F = np.concatenate([np.zeros((len(F), 1)), F, np.ones((len(F), 1))], axis=1)
    P = np.maximum(np.diff(F, axis=1), 1e-12)
    return P / P.sum(1, keepdims=True)


def model_summaries(loc, scale, nu, sigma, tok, chunk=40_000):
    """Per row: log2 p(true bin), E[z^2], P(z<-2), P(|z|>3), computed chunk by chunk."""
    from m7b_regime import CENTRES
    out = {k: np.empty(len(tok)) for k in ["lp", "pv", "p_dn2", "p_abs3"]}
    for s in range(0, len(tok), chunk):
        sl = slice(s, s + chunk)
        P = bin_probs(loc[sl], scale[sl], nu[sl], sigma[sl])
        out["lp"][sl] = np.log2(P[np.arange(len(P)), tok[sl]])
        out["pv"][sl] = P @ CENTRES ** 2
        out["p_dn2"][sl] = P[:, :64].sum(1)
        out["p_abs3"][sl] = P[:, :32].sum(1) + P[:, 224:].sum(1)
    return out


def score():
    from evaluate import cluster_bootstrap_ci, histogram_logp
    from m7b_regime import CENTRES, context, summarise
    df = load_tokens(TOKENS)
    fc = pd.read_parquet(OUT / "val_forecasts.parquet")
    meta = json.loads((OUT / "fit_meta.json").read_text())
    # the GPT's rows (every val token scored once) define the row set
    gpt = dict(np.load(ROOT / "out" / "sp500_v256_s1337" / "m7b_scores.npz"))
    rows = gpt["row"]
    key = df.iloc[rows][["ric", "segment", "date"]].reset_index(drop=True)
    fc = key.merge(fc, on=["ric", "segment", "date"], how="left", validate="1:1")
    assert fc["r"].notna().all() and np.array_equal(fc["token"].to_numpy(), df["token"].to_numpy()[rows])
    tok = fc["token"].to_numpy()
    cx = context(df, rows)
    n = len(tok)
    sig = fc["sigma"].to_numpy()

    models = {}
    hist = 2.0 ** histogram_logp(df.loc[df["split"] == "train", "token"].to_numpy(), 256)
    models["histogram"] = {"lp": np.log2(hist[tok]), "pv": np.full(n, hist @ CENTRES ** 2),
                           "p_dn2": np.full(n, hist[:64].sum()),
                           "p_abs3": np.full(n, hist[:32].sum() + hist[224:].sum())}
    zeros = np.zeros(n)
    models["EWMA-normal"] = model_summaries(zeros, sig, np.full(n, np.inf), sig, tok)
    models["EWMA-t"] = model_summaries(zeros, sig, np.full(n, meta["ewma_t_nu"]), sig, tok)
    for name, pre in [("GARCH-t", "garch"), ("GJR-GARCH-t", "gjr")]:
        models[name] = model_summaries(fc[f"{pre}_mu"].to_numpy(), fc[f"{pre}_sd"].to_numpy(),
                                       fc[f"{pre}_nu"].to_numpy(), sig, tok)
        print(name, "done", flush=True)
    for label, run in [("GPT, returns only (M4)", "sp500_v256_s1337"),
                       ("GPT + market, implied vol, earnings (M5)", "m5_mkt_iv_earn_s1337")]:
        s = dict(np.load(ROOT / "out" / run / "m7b_scores.npz"))
        assert np.array_equal(s["row"], rows)
        models[label] = {k: s[k] for k in ["lp", "pv", "p_dn2", "p_abs3"]}
    post = ROOT / "out" / "sp500_v256_s1337" / "m7b_posthoc_scores.npz"
    if post.exists():
        s = dict(np.load(post))
        models["GPT M4 + regime temperature (M7b, out of sample)"] = {k: s[k] for k in ["lp", "pv", "p_dn2", "p_abs3"]}

    zz = fc["z"].to_numpy()
    sub = (zz != 0) & (np.abs(zz) < 2.9765625)
    lw = np.log2(EDGES[1] - EDGES[0])
    base = models["histogram"]["lp"]
    garch = models["GARCH-t"]["lp"]
    res = {"rows": int(n), "nll_z_rows": int(sub.sum()), "fit": {k: v for k, v in meta.items() if k != "pooled_params"}}
    for name, s in models.items():
        g = s["lp"] - base
        lo, hi = cluster_bootstrap_ci(g, cx["dates"])
        dg = s["lp"] - garch
        lo2, hi2 = cluster_bootstrap_ci(dg, cx["dates"])
        r = summarise(s, cx)
        r.update({"delta_ci95": [round(lo, 4), round(hi, 4)],
                  "vs_garch_t": [round(float(dg.mean()), 4), round(lo2, 4), round(hi2, 4)],
                  "nll_z": round(float((-s["lp"] + lw)[sub].mean()), 4),
                  "loss_bits": round(float(-s["lp"].mean()), 4)})
        res[name] = r
        print(name, r["delta"], r["vs_garch_t"], r["nll_z"], flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "benchmark.json").write_text(json.dumps(res, indent=1))
    lines = ["| model | Δ vs histogram [95%] | vs GARCH-t [95%] | bits/return | realised ÷ predicted variance by turbulence fifth | top-decile P(z<−2) pred / real | top-decile P(abs z>3) pred / real | spread after −2σ / +2σ |",
             "|---|---|---|---|---|---|---|---|"]
    for name in models:
        r = res[name]
        lines.append(f"| {name} | {r['delta']:.4f} {r['delta_ci95']} | {r['vs_garch_t'][0]:+.4f} [{r['vs_garch_t'][1]:+.4f}, {r['vs_garch_t'][2]:+.4f}] | "
                     f"{r['nll_z']:.4f} | {' / '.join(f'{x:.2f}' for x in r['ratio_by_fifth'])} | "
                     f"{r['top_decile_p_dn2'][0]:.3f} / {r['top_decile_p_dn2'][1]:.3f} | "
                     f"{r['top_decile_p_abs3'][0]:.3f} / {r['top_decile_p_abs3'][1]:.3f} | "
                     f"{r['spread_after_dn_vs_up'][0]:.2f} / {r['spread_after_dn_vs_up'][1]:.2f} |")
    (RES / "benchmark.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    np.savez_compressed(OUT / "model_scores.npz", names=np.array(list(models)),
                        **{f"{i}|{k}": v for i, s in enumerate(models.values()) for k, v in s.items()})
    plots()


# ------------------------------------------------------------------- plots

STYLE = {  # fixed colour per entity (validated categorical order), marker as second encoding
    "GPT, returns only (M4)": ("#257de0", "o", "GPT M4"),
    "GPT + market, implied vol, earnings (M5)": ("#f47230", "s", "GPT M5 inputs"),
    "GPT M4 + regime temperature (M7b, out of sample)": ("#00b894", "D", "GPT M4 + regime T"),
    "GARCH-t": ("#6a4ce2", "^", "GARCH-t"),
    "GJR-GARCH-t": ("#ee7fac", "v", "GJR-GARCH-t"),
    "EWMA-t": ("#f2a600", "P", "EWMA-t"),
    "EWMA-normal": ("#008a17", "X", "EWMA-normal"),
    "histogram": ("#8c8c8c", "*", "histogram"),
}


def _axes_style(ax):
    ax.grid(alpha=0.25, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from m7_analysis import reliability
    from m7b_regime import CENTRES, context
    res = json.loads((RES / "benchmark.json").read_text())
    d = np.load(OUT / "model_scores.npz")
    names = list(d["names"])
    models = {n: {k.split("|")[1]: d[k] for k in d.files if k.startswith(f"{i}|")} for i, n in enumerate(names)}
    df = load_tokens(TOKENS)
    rows = np.load(ROOT / "out" / "sp500_v256_s1337" / "m7b_scores.npz")["row"]
    cx = context(df, rows)
    tok, z2, dates = cx["tok"], cx["z2"], cx["dates"]
    lab = lambda n: STYLE[n][2]  # noqa: E731

    # 1. ranking: delta vs histogram (higher is better) and bits per return (lower is better)
    order = sorted(names, key=lambda n: res[n]["delta"])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    y = np.arange(len(order))
    for i, n in enumerate(order):
        c = STYLE[n][0]
        dlt, (lo, hi) = res[n]["delta"], res[n]["delta_ci95"]
        ax[0].barh(i, dlt, color=c, height=0.6)
        ax[0].errorbar(dlt, i, xerr=[[dlt - lo], [hi - dlt]], color="#191919", lw=1, capsize=3)
        ax[0].text(max(hi, 0) + 0.003, i, f"{dlt:.3f}", va="center", fontsize=8, color="#191919")
        ax[1].barh(i, res[n]["nll_z"], color=c, height=0.6)
        ax[1].text(res[n]["nll_z"] + 0.002, i, f"{res[n]['nll_z']:.3f}", va="center", fontsize=8, color="#191919")
    for a in ax:
        a.set_yticks(y, [lab(n) for n in order])
        _axes_style(a)
    ax[0].axvline(0, color="#666666", lw=0.8)
    ax[0].set(title="Gain over the train histogram (bits/token, higher is better)", xlabel="Δ, 95% interval over dates")
    lo_n = min(res[n]["nll_z"] for n in names)
    hi_n = max(res[n]["nll_z"] for n in names)
    ax[1].set_xlim(lo_n - 0.02, hi_n + 0.03)
    ax[1].set(title="Bits per return as a z density (lower is better)", xlabel="same 528k validation rows for every model")
    fig.suptitle("Risk-model benchmark on validation 2019–21: next-day distribution of vol-scaled returns")
    fig.tight_layout()
    fig.savefig(RES / "benchmark_ranking.png", dpi=140)
    plt.close(fig)

    # 2. calibration: tail reliability and spread deciles
    show = [n for n in STYLE if n in models and n not in ("histogram", "EWMA-normal")]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    events = [("p_dn2", tok < 64, "P(z < −2)"), ("p_abs3", (tok < 32) | (tok >= 224), "P(|z| > 3)")]
    for a, (key, hit, title) in zip(ax[:2], events):
        top = 0
        for n in show:
            pp = models[n][key]
            if np.ptp(pp) < 1e-9:  # the same forecast every day: one point
                xs, ys = [float(pp.mean())], [float(hit.mean())]
                a.plot(xs, ys, marker=STYLE[n][1], color=STYLE[n][0], ms=9, ls="none", label=lab(n))
            else:
                rel = reliability(pp, hit.astype(float))
                xs, ys = [r[0] for r in rel], [r[1] for r in rel]
                a.plot(xs, ys, marker=STYLE[n][1], color=STYLE[n][0], lw=2, ms=6, label=lab(n))
            top = max(top, max(xs), max(ys))
        a.plot([0, top], [0, top], ":", color="#666666", lw=1)
        a.set(title=f"Reliability of {title}", xlabel="predicted (deciles of each model's forecast)", ylabel="observed")
        _axes_style(a)
    lim = [1e9, 0]
    for n in show:
        pv = models[n]["pv"]
        if np.ptp(pv) < 1e-9:  # a fixed spread every day (EWMA-t): one point
            px, py = [float(np.sqrt(pv.mean()))], [float(np.sqrt(z2.mean()))]
            ax[2].plot(px, py, marker=STYLE[n][1], color=STYLE[n][0], ms=9, ls="none", label=lab(n))
            lim = [min(lim[0], *px, *py), max(lim[1], *px, *py)]
            continue
        q = np.quantile(pv, np.linspace(0, 1, 11))
        k = np.clip(np.searchsorted(q, pv, side="right") - 1, 0, 9)
        px = [float(np.sqrt(pv[k == j].mean())) for j in range(10)]
        py = [float(np.sqrt(z2[k == j].mean())) for j in range(10)]
        ax[2].plot(px, py, marker=STYLE[n][1], color=STYLE[n][0], lw=2, ms=6, label=lab(n))
        lim = [min(lim[0], *px, *py), max(lim[1], *px, *py)]
    ax[2].plot(lim, lim, ":", color="#666666", lw=1)
    ax[2].set(title="Predicted vs realised spread (deciles)", xlabel="predicted rms z", ylabel="realised rms z")
    _axes_style(ax[2])
    ax[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Calibration: on the dotted line, forecasts match what happened")
    fig.tight_layout()
    fig.savefig(RES / "benchmark_calibration.png", dpi=140)
    plt.close(fig)

    # 3. regime: ratio by fifth of past market turbulence, and the 2019-21 time series
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1, 1.7]})
    ax[0].axhspan(0.9, 1.1, color="#00b894", alpha=0.08, lw=0)
    ax[0].axhline(1, color="#666666", lw=0.8, ls=":")
    for n in show:
        ax[0].plot(range(1, 6), res[n]["ratio_by_fifth"], marker=STYLE[n][1], color=STYLE[n][0], lw=2, ms=6, label=lab(n))
    ax[0].set(xticks=range(1, 6), xticklabels=["calmest", "2", "3", "4", "most\nturbulent"],
              title="Realised ÷ predicted variance by past market turbulence", ylabel="ratio (1 = right; band 0.9–1.1)",
              xlabel="fifth of the past 21 days' market-wide mean z²")
    _axes_style(ax[0])
    ax[0].legend(fontsize=8, frameon=False)
    day = pd.DataFrame({"date": dates, "real": z2})
    for n in show:
        day[n] = models[n]["pv"]
    daily = day.groupby("date").mean().rolling(5, min_periods=1).mean()
    ax[1].plot(daily.index, daily["real"], color="#191919", lw=1.2, label="realised (cross-sectional mean z²)")
    for n in ["GARCH-t", "GPT, returns only (M4)", "GPT + market, implied vol, earnings (M5)",
              "GPT M4 + regime temperature (M7b, out of sample)"]:
        if n in daily:
            ax[1].plot(daily.index, daily[n], color=STYLE[n][0], lw=2, label=f"predicted, {lab(n)}")
    ax[1].set_yscale("log")
    ax[1].set(title="Market-wide predicted vs realised variance of z, 5-day average", ylabel="mean z² (log scale)")
    _axes_style(ax[1])
    ax[1].legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(RES / "benchmark_regime.png", dpi=140)
    plt.close(fig)

    # 4. leverage: predicted spread after a -2 sigma and a +2 sigma day, relative to after a calm day
    bars = ["realised"] + show
    vals = [res[n]["spread_after_dn_vs_up"] if n != "realised" else None for n in bars]
    dn_r = float(z2[cx["after_dn"]].mean() / z2[cx["after_calm"]].mean())
    up_r = float(z2[cx["after_up"]].mean() / z2[cx["after_calm"]].mean())
    vals[0] = [dn_r, up_r]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(bars))
    for i, (n, (dn, up)) in enumerate(zip(bars, vals)):
        c = "#191919" if n == "realised" else STYLE[n][0]
        ax.bar(i - 0.2, dn, width=0.38, color=c)
        ax.bar(i + 0.2, up, width=0.38, color=c, alpha=0.45, hatch="//", edgecolor="white")
        ax.text(i - 0.2, dn + 0.02, f"{dn:.2f}", ha="center", fontsize=8)
        ax.text(i + 0.2, up + 0.02, f"{up:.2f}", ha="center", fontsize=8)
    ax.axhline(1, color="#666666", lw=0.8, ls=":")
    ax.set_xticks(x, ["realised"] + [lab(n) for n in show], fontsize=9)
    ax.set(ylabel="spread vs after a calm day", title="Leverage: spread the day after a −2σ day (solid) and a +2σ day (hatched)")
    _axes_style(ax)
    fig.tight_layout()
    fig.savefig(RES / "benchmark_leverage.png", dpi=140)
    plt.close(fig)
    print("plots in", RES)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("what", choices=["fit", "score", "plots"])
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    {"fit": lambda: fit(a.workers), "score": score, "plots": plots}[a.what]()


if __name__ == "__main__":
    main()

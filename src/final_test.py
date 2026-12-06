"""M8 final evaluation: every frozen model scored in one pass on one split.

    uv run python src/final_test.py --manifest config/freeze_proposal.json   # dry run on validation
    uv run python src/final_test.py --split test --unlock-test               # the one test run

The manifest (config/freeze.json for the test run) lists every model and
parameter file with its sha256; a mismatch stops the run before anything is
scored. The test run also requires that the manifest and this script are
committed and unchanged, and that results/final_test/ does not exist yet (a
repeat after a bug fix needs --rerun-reason, which is logged; the first run's
numbers stay in results/final_test_run1/).

Outputs in results/final_<split>/ (written before any of them is read):
  ranking.md / ranking.json  Δ vs the train histogram, vs GARCH-t and vs the M4
                             GPT (date-cluster 95% intervals), bits per return,
                             sign accuracy vs always guessing up
  time_gain.json             Δ(M4) − Δ(shuffled-in-time control), paired by row
  regime.md                  realised ÷ predicted variance by fifth of past market
                             turbulence, top-decile tail reliability, leverage
  chronos.md                 the frozen Chronos size on a fixed 50,000-row sample,
                             with GARCH-t and the GPTs on the same rows
  ranking.png, reliability.png (P(z<−2), P(z>2), P(|z|>3)), regime.png
  run.json                   commit, manifest hash, file hashes, timings
"""

import argparse
import datetime as dt
import hashlib
import json
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from dataset import SERIES_KEYS, load_tokens  # noqa: E402
from evaluate import cluster_bootstrap_ci, histogram_logp, plan_windows  # noqa: E402
from tokenise import bin_centres  # noqa: E402

LN2 = float(np.log(2.0))
CENTRES = bin_centres(256, 4.0)
EDGES = np.linspace(-4.0, 4.0, 257)
EVENTS = {"P(z<−2)": lambda t: t < 64, "P(z>2)": lambda t: t >= 192, "P(|z|>3)": lambda t: (t < 32) | (t >= 224)}
EV_KEY = {"P(z<−2)": "p_dn2", "P(z>2)": "p_up2", "P(|z|>3)": "p_abs3"}
COLOURS = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ee7fac", "#f2a600", "#008a17"]
GREY = "#8c8c8c"


# ------------------------------------------------------------------ freeze checks

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def manifest_files(man):
    """(label, path) of every file the manifest pins."""
    out = []
    for g in man["gpt"]:
        out.append((g["label"], ROOT / "out" / g["run"] / "ckpt.pt"))
    out.append(("shuffled control", ROOT / "out" / man["shuffled_control"]["run"] / "ckpt.pt"))
    out.append(("baseline parameters", ROOT / man["baselines"]["params"]))
    return out


def check_manifest(man, strict):
    hashes = {}
    for label, path in manifest_files(man):
        h = sha256(path)
        want = man.get("sha256", {}).get(str(path.relative_to(ROOT)))
        if want is None and strict:
            raise SystemExit(f"{label}: no hash in the manifest for {path}")
        if want is not None and want != h:
            raise SystemExit(f"{label}: {path} has changed since the freeze ({h[:12]} != {want[:12]})")
        hashes[str(path.relative_to(ROOT))] = h
    return hashes


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def check_committed(paths):
    for p in paths:
        rel = str(Path(p).resolve().relative_to(ROOT))
        if git("ls-files", "--error-unmatch", rel).returncode != 0:
            raise SystemExit(f"{rel} is not committed; commit the freeze first")
        if git("diff", "--quiet", "HEAD", "--", rel).returncode != 0:
            raise SystemExit(f"{rel} differs from the committed version")


# ------------------------------------------------------------------ scoring

@torch.no_grad()
def score_gpt(run, df, split, device, T_row=None, stride=32, batch_size=256):
    """Per row of `split` (sorted): lp (log2 p true), pv (E z^2), p_dn2, p_up2, p_abs3, p_up."""
    from m7b_regime import load_any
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
    c2 = torch.tensor(CENTRES ** 2, dtype=torch.float32, device=device)
    masks = {k: torch.zeros(256, device=device) for k in ["p_dn2", "p_up2", "p_abs3", "p_up"]}
    masks["p_dn2"][:64] = 1
    masks["p_up2"][192:] = 1
    masks["p_abs3"][:32] = 1
    masks["p_abs3"][224:] = 1
    masks["p_up"][128:] = 1
    out = {k: [] for k in ["row", "lp", "pv", *masks]}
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
            logits = model(x, y)[0].float()
        else:
            f = None if feats is None else torch.from_numpy(
                np.stack([feats[o + a:o + hi] for o, a, hi, *_ in batch])).to(device)
            logits = model(x, f)[0].float()
        if T_row is not None:   # logits[:, j] predict row o + a + j + 1
            T = np.stack([T_row[o + a + 1:o + hi + 1] for o, a, hi, *_ in batch]).astype(np.float32)
            logits = logits / torch.from_numpy(T).to(device)[..., None]
        lsm = torch.log_softmax(logits, -1)
        P = lsm.exp()
        summ = {"pv": (P * c2).sum(-1).cpu().numpy(), **{k: (P @ m).cpu().numpy() for k, m in masks.items()}}
        lsm = lsm.cpu().numpy()
        for k, (o, a, hi, lo, is_t) in enumerate(batch):
            pos = np.arange(lo, hi + 1)
            pos = pos[is_t[pos]]
            j = pos - a - 1
            out["row"].append(o + pos)
            out["lp"].append(lsm[k, j, toks[o + pos]] / LN2)
            for key, v in summ.items():
                out[key].append(v[k, j])
    out = {k: np.concatenate(v) for k, v in out.items()}
    o = np.argsort(out["row"])
    del model
    if device == "mps":
        torch.mps.empty_cache()
    return {k: v[o] for k, v in out.items()}


def from_bins(P, tok):
    """Summaries from an (n, 256) probability matrix."""
    return {"lp": np.log2(P[np.arange(len(tok)), tok]), "pv": P @ CENTRES ** 2, "p_dn2": P[:, :64].sum(1),
            "p_up2": P[:, 192:].sum(1), "p_abs3": P[:, :32].sum(1) + P[:, 224:].sum(1), "p_up": P[:, 128:].sum(1)}


def parametric(loc, scale, nu, sigma, tok, chunk=40_000):
    from m8_benchmark import bin_probs
    parts = [from_bins(bin_probs(loc[s:s + chunk], scale[s:s + chunk], nu[s:s + chunk], sigma[s:s + chunk]),
                       tok[s:s + chunk]) for s in range(0, len(tok), chunk)]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def baseline_inputs(df, split, params_path):
    """Per df row of the split's tickers: r, sigma, and GARCH-t / GJR-t one-step forecasts (fixed params)."""
    import m8_benchmark as B
    prm = json.loads((ROOT / params_path).read_text())
    last = df["date"].max() if split == "test" else B.LAST_DATE
    rics = df.loc[df["split"] == split, "ric"].unique()
    rs = pd.concat([B.series_returns(r, last) for r in rics], ignore_index=True)
    m = (df[df["ric"].isin(rics) & (df["date"] <= last)].reset_index().rename(columns={"index": "row"})
         .merge(rs, on=["ric", "segment", "date"], how="left", validate="1:1"))
    assert m["r"].notna().all(), "token rows without a recomputed return"
    assert np.abs(m["r"] / m["sigma"] - m["z"]).max() < 1e-9
    n_pooled = 0
    cols = {f"{nm}_{k}": np.full(len(m), np.nan) for nm in ("garch", "gjr") for k in ("mu", "sd", "nu")}
    r_all = m["r"].to_numpy()
    for key, idx in m.groupby(SERIES_KEYS, sort=False).indices.items():
        own = prm["per_series"].get(f"{key[0]}|{key[1]}", {})
        for name, o in [("garch", 0), ("gjr", 1)]:
            p = own.get(name)
            if p is None:
                p, n_pooled = prm["pooled"][name], n_pooled + 1
            mu, sd, nu = B.filter_series(r_all[idx], p, o)
            cols[f"{name}_mu"][idx], cols[f"{name}_sd"][idx], cols[f"{name}_nu"][idx] = mu, np.asarray(sd), nu
    for k, v in cols.items():
        m[k] = v
    return m.set_index("row"), prm["ewma_t_nu"], n_pooled


# ------------------------------------------------------------------ summaries

def regime_context(df, rows):
    from m7b_regime import context
    cx = context(df, rows)
    return cx


def summarise_all(models, cx, tok, zz, ref_names):
    from m7b_regime import summarise
    sub = (zz != 0) & (np.abs(zz) < 2.9765625)
    lw = np.log2(EDGES[1] - EDGES[0])
    up = tok >= 128
    res = {}
    for name, s in models.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = summarise(s, cx)
        for key, ref in ref_names.items():
            d = s["lp"] - models[ref]["lp"]
            lo, hi = cluster_bootstrap_ci(d, cx["dates"])
            r[key] = [round(float(d.mean()), 4), round(lo, 4), round(hi, 4)]
        r["nll_z"] = round(float((-s["lp"] + lw)[sub].mean()), 4)
        r["loss_bits"] = round(float(-s["lp"].mean()), 4)
        if "p_up" in s:
            r["sign_acc"] = round(float(((s["p_up"] > 0.5) == up).mean()), 4)
        for ev, hit in EVENTS.items():
            p = s[EV_KEY[ev]]
            r[f"mean_{EV_KEY[ev]}"] = [round(float(p.mean()), 4), round(float(hit(tok).mean()), 4)]
        res[name] = r
    res["_always_up_sign_acc"] = round(float(up.mean()), 4)
    res["_rows"] = int(len(tok))
    res["_nll_z_rows"] = int(sub.sum())
    return res


def table(res, refs):
    f = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    head = "| model | Δ vs histogram [95%] | " + " | ".join(f"vs {r} [95%]" for r in refs) + \
           " | bits/return | sign acc | realised ÷ predicted variance by turbulence fifth |"
    lines = [head, "|" + "---|" * (5 + len(refs))]
    for name, r in res.items():
        if name.startswith("_"):
            continue
        lines.append(f"| {name} | {f(r['vs_hist'])} | " + " | ".join(f(r[f'vs_{i}']) for i in range(len(refs))) +
                     f" | {r['nll_z']:.4f} | {r.get('sign_acc', float('nan')):.4f} | "
                     f"{' / '.join(f'{x:.2f}' for x in r['ratio_by_fifth'])} |")
    lines.append(f"\nRows {res['_rows']:,}; bits per return on {res['_nll_z_rows']:,} rows (0 < |z| < 2.98); "
                 f"always guessing up: sign accuracy {res['_always_up_sign_acc']:.4f}.")
    return "\n".join(lines)


# ------------------------------------------------------------------ plots

def plots(models, res, cx, tok, out_dir, highlight):
    import matplotlib.pyplot as plt
    # fixed colour per entity, never cycled: baselines keep the M8 benchmark's colours (EWMA in greys),
    # GPT variants take the remaining palette slots in manifest order
    col = {"histogram": GREY, "EWMA-normal": "#b5b5b5", "EWMA-t": "#5e5e5e",
           "GARCH-t": COLOURS[2], "GJR-GARCH-t": COLOURS[3]}
    free = [COLOURS[i] for i in (0, 1, 4, 5, 6)]
    gpts = [n for n in models if n not in col]
    assert len(gpts) <= len(free), "more GPT variants than palette slots: fold some into a separate figure"
    col.update(zip(gpts, free))

    def style(a):
        a.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)

    # ranking
    order = sorted(models, key=lambda n: res[n]["vs_hist"][0])
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(order) + 1.2))
    for y, n in enumerate(order):
        d, lo, hi = res[n]["vs_hist"]
        ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="o", color=col[n], ms=7, capsize=3, lw=1.6)
        ax.annotate(f"{d:.3f}", (hi, y), textcoords="offset points", xytext=(6, -3), fontsize=8)
    ax.set_yticks(range(len(order)), order, fontsize=9)
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set(xlabel="Δ vs train histogram (bits/token), 95% date-cluster interval", title=f"Ranking, {out_dir.name}")
    style(ax)
    fig.tight_layout()
    fig.savefig(out_dir / "ranking.png", dpi=130)
    plt.close(fig)

    # reliability
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for a, (ev, hit) in zip(ax, EVENTS.items()):
        h = hit(tok)
        top = 0.0
        for n in highlight:
            p = models[n][EV_KEY[ev]]
            if np.ptp(p) < 1e-9:
                px, py = [p.mean()], [h.mean()]
            else:
                q = pd.qcut(p, 10, labels=False, duplicates="drop")
                px = [p[q == k].mean() for k in np.unique(q)]
                py = [h[q == k].mean() for k in np.unique(q)]
            a.plot(px, py, "o-", color=col[n], lw=2, ms=5, label=n)
            top = max(top, max(px), max(py))
        a.plot([0, top], [0, top], color=GREY, lw=0.8, ls="--")
        a.set(xlabel=f"predicted {ev} (decile mean)", ylabel="realised frequency", title=ev)
        style(a)
    ax[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "reliability.png", dpi=130)
    plt.close(fig)

    # regime
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for n in highlight:
        ax.plot(range(1, 6), res[n]["ratio_by_fifth"], "o-", color=col[n], lw=2, ms=6, label=n)
    ax.axhline(1, color=GREY, lw=0.8, ls="--")
    ax.axhspan(0.9, 1.1, color=GREY, alpha=0.12, lw=0)
    ax.set_xticks(range(1, 6), ["calm", "2", "3", "4", "turbulent"])
    ax.set(xlabel="fifth of past market turbulence", ylabel="realised ÷ predicted variance of z",
           title="Does the predicted spread follow the market regime?")
    ax.legend(fontsize=8, frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(out_dir / "regime.png", dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ main

def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--manifest", default="config/freeze.json")
    p.add_argument("--unlock-test", action="store_true")
    p.add_argument("--rerun-reason", default=None)
    p.add_argument("--device", default="mps")
    p.add_argument("--skip-chronos", action="store_true")
    a = p.parse_args()
    t_start = time.time()
    man = json.loads((ROOT / a.manifest).read_text())
    out_dir = ROOT / "results" / f"final_{a.split}"
    strict = a.split == "test"
    if strict:
        if not a.unlock_test:
            raise SystemExit("The test split is locked. Pass --unlock-test for the one final run.")
        check_committed([ROOT / a.manifest, Path(__file__)])
        if out_dir.exists():
            if not a.rerun_reason:
                raise SystemExit(f"{out_dir} exists: the test run has been done. A repeat needs --rerun-reason.")
            k = 1
            while (out_dir.parent / f"final_test_run{k}").exists():
                k += 1
            shutil.move(out_dir, out_dir.parent / f"final_test_run{k}")
    hashes = check_manifest(man, strict)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = {"split": a.split, "started": dt.datetime.now().isoformat(timespec="seconds"),
           "commit": git("rev-parse", "HEAD").stdout.strip(), "manifest": a.manifest,
           "manifest_sha256": sha256(ROOT / a.manifest), "files": hashes, "rerun_reason": a.rerun_reason}
    (out_dir / "run.json").write_text(json.dumps(log, indent=1))
    print(f"scoring {a.split}; files verified", flush=True)

    df = load_tokens(man["tokens"])
    models, timings = {}, {}

    # GPTs
    from m7b_regime import market_turbulence
    for g in man["gpt"]:
        t0 = time.time()
        T_row = None
        if "regime_T" in g:
            rt = g["regime_T"]
            turb = df["date"].map(market_turbulence(df)).to_numpy()
            T_row = np.exp(rt["a"] + rt["b"] * np.log(turb / rt["median_turbulence"]))
            T_row = np.where(np.isfinite(T_row), T_row, 1.0)
        models[g["label"]] = score_gpt(g["run"], df, a.split, a.device, T_row)
        timings[g["label"]] = round(time.time() - t0)
        print(g["label"], "done", timings[g["label"]], "s", flush=True)
    rows = models[man["gpt"][0]["label"]]["row"]
    for n, s in models.items():
        assert np.array_equal(s["row"], rows), n
    tok = df["token"].to_numpy()[rows]
    zz = df["z"].to_numpy()[rows]

    # baselines
    t0 = time.time()
    hist = 2.0 ** histogram_logp(df.loc[df["split"] == "train", "token"].to_numpy(), 256)
    h1 = from_bins(hist[None, :], np.zeros(1, int))
    base = {"histogram": {k: (np.log2(hist[tok]) if k == "lp" else np.full(len(rows), v[0])) for k, v in h1.items()}}
    fc, nu_ewma, n_pooled = baseline_inputs(df, a.split, man["baselines"]["params"])
    fc = fc.loc[rows]
    assert np.array_equal(fc["token"].to_numpy(), tok)
    sig, zeros, n = fc["sigma"].to_numpy(), np.zeros(len(rows)), len(rows)
    base["EWMA-normal"] = parametric(zeros, sig, np.full(n, np.inf), sig, tok)
    base["EWMA-t"] = parametric(zeros, sig, np.full(n, nu_ewma), sig, tok)
    for name, pre in [("GARCH-t", "garch"), ("GJR-GARCH-t", "gjr")]:
        base[name] = parametric(fc[f"{pre}_mu"].to_numpy(), fc[f"{pre}_sd"].to_numpy(), fc[f"{pre}_nu"].to_numpy(), sig, tok)
    timings["baselines"] = round(time.time() - t0)
    models = {**base, **models}
    print("baselines done; series on pooled parameters:", n_pooled, flush=True)

    # time gain: M4 against its shuffled-in-time control
    sc = man["shuffled_control"]
    dfs = load_tokens(sc["tokens"])
    s_sh = score_gpt(sc["run"], dfs, a.split, a.device)
    assert np.array_equal(s_sh["row"], rows)
    tok_sh = dfs["token"].to_numpy()[rows]
    hist_sh = histogram_logp(dfs.loc[dfs["split"] == "train", "token"].to_numpy(), 256)
    m4 = man["time_gain_model"]
    g_real = models[m4]["lp"] - np.log2(hist[tok])
    g_sh = s_sh["lp"] - hist_sh[tok_sh]
    cx = regime_context(df, rows)
    lo, hi = cluster_bootstrap_ci(g_real - g_sh, cx["dates"])
    tg = {"model": m4, "delta_real": round(float(g_real.mean()), 4), "delta_shuffled": round(float(g_sh.mean()), 4),
          "time_gain": round(float((g_real - g_sh).mean()), 4), "ci95": [round(lo, 4), round(hi, 4)]}
    (out_dir / "time_gain.json").write_text(json.dumps(tg, indent=1))
    print("time gain", tg, flush=True)

    # ranking
    refs = ["GARCH-t", m4]
    ref_names = {"vs_hist": "histogram", **{f"vs_{i}": r for i, r in enumerate(refs)}}
    res = summarise_all(models, cx, tok, zz, ref_names)
    (out_dir / "ranking.json").write_text(json.dumps(res, indent=1))
    (out_dir / "ranking.md").write_text(f"Split {a.split}. Columns vs: {', '.join(refs)}.\n\n" + table(res, refs) + "\n")
    hl = ["GARCH-t", "GJR-GARCH-t", *[g["label"] for g in man["gpt"]]]
    lines = ["| model | realised ÷ predicted, calm → turbulent | slope | Δ, most turbulent fifth [95%] | "
             "top-decile P(z<−2) pred / real | top-decile P(|z|>3) pred / real | spread after −2σ / +2σ |",
             "|---|---|---|---|---|---|---|"]
    for nme in hl:
        r = res[nme]
        lines.append(f"| {nme} | {' / '.join(f'{x:.2f}' for x in r['ratio_by_fifth'])} | {r['slope']:.2f} | "
                     f"{r['delta_top_fifth'][0]:.4f} [{r['delta_top_fifth'][1]:.4f}, {r['delta_top_fifth'][2]:.4f}] | "
                     f"{r['top_decile_p_dn2'][0]:.3f} / {r['top_decile_p_dn2'][1]:.3f} | "
                     f"{r['top_decile_p_abs3'][0]:.3f} / {r['top_decile_p_abs3'][1]:.3f} | "
                     f"{r['spread_after_dn_vs_up'][0]:.2f} / {r['spread_after_dn_vs_up'][1]:.2f} |")
    z2, dn, upd, calm = cx["z2"], cx["after_dn"], cx["after_up"], cx["after_calm"]
    lines.append(f"\nRealised variance by fifth: {[round(float(z2[cx['quint'] == k].mean()), 3) for k in range(5)]}; "
                 f"realised spread after −2σ / +2σ: {z2[dn].mean() / z2[calm].mean():.2f} / {z2[upd].mean() / z2[calm].mean():.2f}.")
    (out_dir / "regime.md").write_text("\n".join(lines) + "\n")
    plots(models, res, cx, tok, out_dir, hl)

    # Chronos on a fixed sample
    if not a.skip_chronos and man.get("chronos"):
        t0 = time.time()
        ch = man["chronos"]
        from m8_chronos import CTX, ChronosBins, contexts
        rng = np.random.default_rng(ch["seed"])
        pick = np.sort(rng.choice(len(rows), size=min(ch["rows"], len(rows)), replace=False))
        srows = rows[pick]
        if ch["input"] == "z":
            values, sigma = df["z"].to_numpy(), None
        else:
            full = baseline_inputs(df, a.split, man["baselines"]["params"])[0]
            values = np.full(len(df), np.nan)
            values[full.index.to_numpy()] = full["r"].to_numpy()
            sigma = full.loc[srows, "sigma"].to_numpy()
        assert CTX == 256
        cb = ChronosBins(ch["size"], a.device)
        Q = cb.probs(contexts(values, df, srows), sigma)
        sub_models = {k: {f: v[pick] for f, v in s.items() if f != "row"} for k, s in models.items()}
        sub_models[f"Chronos-{ch['size']}, input {ch['input']}"] = from_bins(Q, tok[pick])
        cxs = regime_context(df, srows)
        rs = summarise_all(sub_models, cxs, tok[pick], zz[pick], ref_names)
        (out_dir / "chronos.json").write_text(json.dumps(rs, indent=1))
        (out_dir / "chronos.md").write_text(f"Split {a.split}, {len(srows):,} sampled rows (seed {ch['seed']}).\n\n"
                                            + table(rs, refs) + "\n")
        timings["chronos"] = round(time.time() - t0)

    log.update(finished=dt.datetime.now().isoformat(timespec="seconds"), seconds=round(time.time() - t_start),
               timings=timings, baseline_series_on_pooled=n_pooled)
    (out_dir / "run.json").write_text(json.dumps(log, indent=1))
    print((out_dir / "ranking.md").read_text())
    print(tg)


if __name__ == "__main__":
    main()

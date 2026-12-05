"""M7 analysis of one trained model: calibration, temperature, generation, attention.

    uv run python src/m7_analysis.py logits      # dump val logits (out/<run>/val_logits.npy)
    uv run python src/m7_analysis.py calib       # temperature fit + reliability and spread plots
    uv run python src/m7_analysis.py generate    # sampled paths vs real: stylised-facts panel
    uv run python src/m7_analysis.py attention   # attention by lag, and towards large moves

Default model: the M4 run out/sp500_v256_s1337 (V=256, clip 4, 0.82M parameters).
Figures and numbers go to results/m7/. Validation only; the test split is not read.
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
from evaluate import histogram_logp, load_model, plan_windows  # noqa: E402
from tokenise import bin_centres  # noqa: E402

RES = ROOT / "results" / "m7"
TOKENS = "sp500_v256"
LN2 = float(np.log(2.0))
CLIP, LAM = 4.0, 0.94
# events in token space for V=256, clip 4 (bin width 1/32 of a sigma)
EVENTS = {"z < -2": lambda t: t < 64, "z > 2": lambda t: t >= 192, "|z| > 3": lambda t: (t < 32) | (t >= 224)}


# ------------------------------------------------------------------ logits

@torch.no_grad()
def dump_logits(run, device, stride=32, batch_size=256):
    model, _ = load_model(ROOT / "out" / run, device)
    df = load_tokens(TOKENS)
    jobs, offset = [], 0
    for _, g in df.groupby(SERIES_KEYS, sort=False):
        toks = g["token"].to_numpy(dtype=np.int64)
        is_t = (g["split"] == "val").to_numpy()
        for a, hi, lo in plan_windows(is_t, model.config.block_size, stride):
            jobs.append((toks, a, hi, lo, offset, is_t))
        offset += len(g)
    jobs.sort(key=lambda j: j[2] - j[1])
    n = sum(int(j[5][j[3]:j[2] + 1].sum()) for j in jobs)
    V = model.config.vocab_size
    out = np.lib.format.open_memmap(ROOT / "out" / run / "val_logits.npy", mode="w+", dtype=np.float32, shape=(n, V))
    rows, k0, i = np.empty(n, dtype=np.int64), 0, 0
    while i < len(jobs):
        L = jobs[i][2] - jobs[i][1]
        batch = []
        while i < len(jobs) and len(batch) < batch_size and jobs[i][2] - jobs[i][1] == L:
            batch.append(jobs[i])
            i += 1
        x = torch.from_numpy(np.stack([t[a:hi] for t, a, hi, *_ in batch])).to(device)
        y = torch.from_numpy(np.stack([t[a + 1:hi + 1] for t, a, hi, *_ in batch])).to(device)
        logits = model(x, y)[0].float().cpu().numpy()
        for b, (t, a, hi, lo, off, is_t) in enumerate(batch):
            pos = np.arange(lo, hi + 1)
            pos = pos[is_t[pos]]
            out[k0:k0 + len(pos)] = logits[b, pos - a - 1]
            rows[k0:k0 + len(pos)] = off + pos
            k0 += len(pos)
    order = np.argsort(rows)
    np.save(ROOT / "out" / run / "val_rows.npy", rows[order])
    np.save(ROOT / "out" / run / "val_order.npy", order)
    out.flush()
    print(f"saved {n:,} x {V} logits for {run}")


def load_logits(run):
    d = ROOT / "out" / run
    order = np.load(d / "val_order.npy")
    return np.load(d / "val_rows.npy"), np.load(d / "val_logits.npy", mmap_mode="r"), order


# ------------------------------------------------------------ calibration

def nll_at_T(logits, tok, T, chunk=65536):
    """Mean NLL in bits of the true token with logits divided by T."""
    total = 0.0
    for s in range(0, len(tok), chunk):
        lg = torch.from_numpy(np.asarray(logits[s:s + chunk])) / T
        lp = torch.log_softmax(lg, dim=-1)
        total += -lp[torch.arange(len(lg)), torch.from_numpy(tok[s:s + chunk])].sum().item()
    return total / len(tok) / LN2


def fit_T(logits, tok, lo=0.7, hi=1.5, iters=30):
    """Golden-section search for the NLL-minimising temperature."""
    g = (np.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = nll_at_T(logits, tok, c), nll_at_T(logits, tok, d)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = nll_at_T(logits, tok, c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = nll_at_T(logits, tok, d)
    return (a + b) / 2


def probs_at_T(logits, T, chunk=65536):
    out = np.empty(logits.shape, dtype=np.float32)
    for s in range(0, len(out), chunk):
        out[s:s + chunk] = torch.softmax(torch.from_numpy(np.asarray(logits[s:s + chunk])) / T, -1).numpy()
    return out


def reliability(p_pred, hit, nbins=10):
    """Equal-count bins of predicted probability: (mean predicted, observed, n)."""
    q = np.quantile(p_pred, np.linspace(0, 1, nbins + 1))
    idx = np.clip(np.searchsorted(q, p_pred, side="right") - 1, 0, nbins - 1)
    return [(float(p_pred[idx == k].mean()), float(hit[idx == k].mean()), int((idx == k).sum())) for k in range(nbins)]


def calib(run):
    import matplotlib.pyplot as plt
    rows, logits, order = load_logits(run)
    df = load_tokens(TOKENS)
    ev = df.iloc[rows]
    tok = ev["token"].to_numpy()
    lg = logits[order] if not np.all(order == np.arange(len(order))) else logits
    lg = np.asarray(lg)
    years = ev["date"].dt.year.to_numpy()
    fit_rows = years <= 2020
    T_all = fit_T(lg, tok)
    T_1920 = fit_T(lg[fit_rows], tok[fit_rows])
    res = {"run": run, "T_fit_all_val": round(T_all, 3), "T_fit_2019_20": round(T_1920, 3)}
    for name, m in [("all", slice(None)), ("2021", ~fit_rows)]:
        res[f"nll_T1_{name}"] = round(nll_at_T(lg[m], tok[m], 1.0), 4)
        res[f"nll_Tall_{name}"] = round(nll_at_T(lg[m], tok[m], T_all), 4)
        res[f"nll_T1920_{name}"] = round(nll_at_T(lg[m], tok[m], T_1920), 4)

    centres = bin_centres(256, CLIP)
    hist_p = 2.0 ** histogram_logp(df.loc[df["split"] == "train", "token"].to_numpy(), 256)
    zc = centres[tok]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    for T, style in [(1.0, "o-"), (T_all, "s--")]:
        P = probs_at_T(lg, T)
        for ax, (name, f) in zip(axes[:3], EVENTS.items()):
            mask = f(np.arange(256))
            pp = P[:, mask].sum(1)
            hit = f(tok).astype(float)
            rel = reliability(pp, hit)
            ax.plot([r[0] for r in rel], [r[1] for r in rel], style, label=f"model, T={T:.2f}")
            res[f"reliability_{name}_T{T:.2f}"] = [[round(a, 5), round(b, 5), n] for a, b, n in rel]
            if T == 1.0:
                ax.plot([hist_p[mask].sum()], [hit.mean()], "k*", ms=12, label="train histogram")
                res[f"observed_{name}"] = round(float(hit.mean()), 5)
                res[f"histogram_{name}"] = round(float(hist_p[mask].sum()), 5)
        if T == 1.0:
            mu = P @ centres
            sd = np.sqrt(np.maximum(P @ centres ** 2 - mu ** 2, 0))
            q = np.quantile(sd, np.linspace(0, 1, 11))
            k = np.clip(np.searchsorted(q, sd, side="right") - 1, 0, 9)
            pred = [float(np.sqrt(np.mean(sd[k == j] ** 2 + mu[k == j] ** 2))) for j in range(10)]
            obs = [float(np.sqrt(np.mean(zc[k == j] ** 2))) for j in range(10)]
            axes[3].plot(pred, obs, "o-", label="model deciles")
            lim = [min(pred + obs) * 0.95, max(pred + obs) * 1.05]
            axes[3].plot(lim, lim, "k:", lw=1)
            res["spread_deciles_pred_rms"] = [round(v, 4) for v in pred]
            res["spread_deciles_obs_rms"] = [round(v, 4) for v in obs]
            res["corr_pred_sd_abs_z"] = round(float(np.corrcoef(sd, np.abs(zc))[0, 1]), 4)
        del P
    for ax, name in zip(axes[:3], EVENTS):
        lim = ax.get_xlim()[1]
        ax.plot([0, lim], [0, lim], "k:", lw=1)
        ax.set(title=f"P({name})", xlabel="predicted", ylabel="observed")
        ax.legend(fontsize=7)
    axes[3].set(title="Predicted vs realised spread", xlabel="predicted rms z", ylabel="realised rms z")
    fig.suptitle(f"Calibration on validation 2019–21 ({run})")
    fig.tight_layout()
    RES.mkdir(parents=True, exist_ok=True)
    fig.savefig(RES / "calibration.png", dpi=130)
    (RES / "calibration.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("reliability")}, indent=1))


# ------------------------------------------------------------- generation

def acf(x, lags):
    x = x - x.mean()
    v = (x * x).mean()
    return np.array([(x[:-k] * x[k:]).mean() / v for k in lags])


def path_stats(z, lags_r=range(1, 11), lags_a=range(1, 51)):
    """z: (paths, steps) of bin-centre z. Stylised facts averaged over paths."""
    r = np.empty_like(z)
    for p in range(len(z)):                      # undo the vol scaling with the tokeniser's own recursion
        s2 = 1.0
        for t in range(z.shape[1]):
            r[p, t] = z[p, t] * np.sqrt(s2)
            s2 = LAM * s2 + (1 - LAM) * r[p, t] ** 2
    zz = z.ravel()
    return {
        "std_z": float(zz.std()), "kurt_z": float(((zz - zz.mean()) ** 4).mean() / zz.var() ** 2 - 3),
        "p_abs_z_gt2": float((np.abs(zz) > 2).mean()), "p_abs_z_gt3": float((np.abs(zz) > 3).mean()),
        "kurt_r": float(np.mean([((x - x.mean()) ** 4).mean() / x.var() ** 2 - 3 for x in r])),
        "acf_z": np.mean([acf(x, lags_r) for x in z], 0), "acf_abs_z": np.mean([acf(np.abs(x), lags_a) for x in z], 0),
        "acf_abs_r": np.mean([acf(np.abs(x), lags_a) for x in r], 0), "z": zz,
    }


@torch.no_grad()
def generate(run, device, n_paths=256, steps=750, T=None, seed=0):
    import matplotlib.pyplot as plt
    model, _ = load_model(ROOT / "out" / run, device)
    block = model.config.block_size
    df = load_tokens(TOKENS)
    rng = np.random.default_rng(seed)
    ctx, real, past = [], [], []
    for _, g in df.groupby(SERIES_KEYS, sort=False):   # series with a full context before 2019 and a full val year run
        tr, va = g[g["split"] == "train"], g[g["split"] == "val"]
        if len(tr) >= block + steps and len(va) >= steps and tr["date"].iloc[-1] >= np.datetime64("2018-12-20"):
            ctx.append(tr["token"].to_numpy()[-block:])
            real.append(va["token"].to_numpy()[:steps])
            post = tr[tr["date"] >= np.datetime64("2001-06-01")]["token"].to_numpy()[:-block]  # decimal prices only
            past.append(post)
    pick = rng.choice(len(ctx), size=min(n_paths, len(ctx)), replace=False)
    ctx, real = np.stack([ctx[i] for i in pick]), np.stack([real[i] for i in pick])
    # real paths at many different dates: one random stretch per stock, 2001-18 (shared dates average out)
    past = np.stack([(lambda t: t[(o := rng.integers(0, len(t) - steps)):o + steps])(past[i])
                     for i in pick if len(past[i]) > steps])
    temps = {"T=1": 1.0}
    cal = RES / "calibration.json"
    if T is None and cal.exists():
        T = json.loads(cal.read_text())["T_fit_all_val"]
    if T is not None and abs(T - 1) > 1e-3:
        temps[f"T={T:.2f}"] = T
    centres = bin_centres(256, CLIP)
    hist_p = 2.0 ** histogram_logp(df.loc[df["split"] == "train", "token"].to_numpy(), 256)
    sets = {"real (val 2019–21)": centres[real],
            "real (random stretches 2001–18)": centres[past],
            "iid from train histogram": centres[rng.choice(256, size=real.shape, p=hist_p / hist_p.sum())]}
    torch.manual_seed(seed)
    for label, t in temps.items():
        out = model.generate(torch.from_numpy(ctx).to(device), steps, temperature=t)
        sets[f"model {label}"] = centres[out[:, block:].cpu().numpy()]
    stats = {k: path_stats(v) for k, v in sets.items()}

    fig, ax = plt.subplots(1, 4, figsize=(18, 4.2))
    edges = np.linspace(-4, 4, 65)
    for k, s in stats.items():
        h, _ = np.histogram(s["z"], edges, density=True)
        ax[0].semilogy((edges[1:] + edges[:-1]) / 2, h, label=k)
        ax[1].plot(range(1, 11), s["acf_z"], "o-", ms=3, label=k)
        ax[2].plot(range(1, 51), s["acf_abs_z"], label=k)
        ax[3].plot(range(1, 51), s["acf_abs_r"], label=k)
    ax[0].set(title="Distribution of z (log scale)", xlabel="z")
    ax[1].set(title="ACF of z (returns)", xlabel="lag (days)")
    ax[2].set(title="ACF of |z| (vol-scaled)", xlabel="lag (days)")
    ax[3].set(title="ACF of |r| (vol scaling undone)", xlabel="lag (days)")
    for a in ax[1:]:
        a.axhline(0, color="k", lw=0.5)
    ax[0].legend(fontsize=7)
    fig.suptitle(f"{len(pick)} paths of {steps} days, each started from the same stock's last 256 days of 2018 ({run})")
    fig.tight_layout()
    fig.savefig(RES / "stylised_facts.png", dpi=130)
    summ = {k: {m: (round(float(v), 4) if np.isscalar(v) else [round(float(x), 4) for x in v[:5]])
                for m, v in s.items() if m != "z"} for k, s in stats.items()}
    summ["note"] = "acf lists show lags 1-5; acf_abs_* mean of lags 1-50 below"
    for k, s in stats.items():
        summ[k]["acf_abs_z_mean_1_50"] = round(float(s["acf_abs_z"].mean()), 4)
        summ[k]["acf_abs_r_mean_1_50"] = round(float(s["acf_abs_r"].mean()), 4)
    (RES / "stylised_facts.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


# -------------------------------------------------------------- attention

@torch.no_grad()
def attention(run, device, n_windows=128, seed=0):
    import matplotlib.pyplot as plt
    model, _ = load_model(ROOT / "out" / run, device)
    cfg = model.config
    data = np.memmap(ROOT / "data" / TOKENS / "val.bin", dtype=np.uint16, mode="r")
    starts = np.load(ROOT / "data" / TOKENS / f"val_starts_b{cfg.block_size}.npy")
    rng = np.random.default_rng(seed)
    ix = rng.choice(starts, size=n_windows, replace=False)
    x = torch.from_numpy(np.stack([data[i:i + cfg.block_size].astype(np.int64) for i in ix])).to(device)

    captured = {}

    def hook(layer):
        def f(mod, inp):
            h = inp[0]
            B, T, C = h.shape
            q, k, _ = mod.c_attn(h).split(C, dim=2)
            q = q.view(B, T, mod.n_head, -1).transpose(1, 2)
            k = k.view(B, T, mod.n_head, -1).transpose(1, 2)
            att = (q @ k.transpose(-2, -1)) / np.sqrt(k.size(-1))
            att = att.masked_fill(torch.ones(T, T, device=h.device).tril() == 0, float("-inf"))
            captured[layer] = torch.softmax(att, -1).cpu().numpy()
        return f

    hs = [blk.attn.register_forward_pre_hook(hook(l)) for l, blk in enumerate(model.transformer.h)]
    parts = {l: [] for l in range(cfg.n_layer)}
    for chunk in torch.split(x, 64):
        model(chunk, chunk)
        for l in range(cfg.n_layer):
            parts[l].append(captured.pop(l))
    for h in hs:
        h.remove()
    A = {l: np.concatenate(parts[l]) for l in range(cfg.n_layer)}  # (N, H, T, T)

    centres = bin_centres(256, CLIP)
    z = centres[x.cpu().numpy()]                          # (N, T)
    big = np.abs(z) > 2
    T = cfg.block_size
    qs = np.arange(64, T)                                 # queries with at least 64 days of context
    lags = np.arange(0, 64)
    res = {"run": run, "windows": n_windows, "heads": {}}
    fig, axes = plt.subplots(cfg.n_layer, cfg.n_head, figsize=(3.2 * cfg.n_head, 2.4 * cfg.n_layer), sharex=True)
    for l in range(cfg.n_layer):
        for h in range(cfg.n_head):
            a = A[l][:, h]                                    # (N, T, T)
            by_lag = np.array([a[:, qs, qs - g].mean() for g in lags])
            # big-move lift: attention on big-move keys / attention expected from lag alone, over lags 1..63
            num, den = 0.0, 0.0
            for g in range(1, 64):
                w = a[:, qs, qs - g]
                bm = big[:, qs - g]
                num += w[bm].sum()
                den += by_lag[g] * bm.sum()
            # zero-move lift (unchanged closes, token 128) the same way
            zero = x.cpu().numpy() == 128
            numz, denz = 0.0, 0.0
            for g in range(1, 64):
                w = a[:, qs, qs - g]
                zm = zero[:, qs - g]
                numz += w[zm].sum()
                denz += by_lag[g] * zm.sum()
            far = float(1.0 - by_lag[:21].sum())
            ent = float(-(a[:, qs] * np.log(a[:, qs] + 1e-12)).sum(-1).mean())
            res["heads"][f"L{l}H{h}"] = {"attn_self": round(float(by_lag[0]), 4),
                                        "attn_lags_1_5": round(float(by_lag[1:6].sum()), 4),
                                        "attn_beyond_20": round(far, 4), "entropy_nats": round(ent, 3),
                                        "attn_first_token": round(float(a[:, qs, 0].mean()), 4),
                                        "big_move_lift": round(float(num / den), 3),
                                        "zero_move_lift": round(float(numz / max(denz, 1e-12)), 3)}
            ax = axes[l, h]
            ax.semilogy(lags, by_lag)
            ax.set_title(f"L{l}H{h}  big-move lift {num / den:.2f}", fontsize=8)
            if l == cfg.n_layer - 1:
                ax.set_xlabel("lag (days)")
    fig.suptitle(f"Mean attention by lag, per head (queries at positions 64–255, {n_windows} val windows)")
    fig.tight_layout()
    fig.savefig(RES / "attention_by_lag.png", dpi=120)

    # one example: the head with the largest big-move lift, on the window with the most big moves
    best = max(res["heads"], key=lambda k: res["heads"][k]["big_move_lift"])
    l, h = int(best[1]), int(best[3])
    w = int(np.argmax(big.sum(1)))
    fig, ax = plt.subplots(2, 1, figsize=(9, 9), gridspec_kw={"height_ratios": [1, 4]}, sharex=True)
    ax[0].bar(range(T), z[w], width=1, color=np.where(big[w], "C3", "C0"))
    ax[0].set(ylabel="z", title=f"Window with most |z| > 2 moves; head {best}")
    ax[1].imshow(np.log10(A[l][w, h] + 1e-4), aspect="auto", cmap="magma", vmin=-3, vmax=0)
    ax[1].set(xlabel="key position (day)", ylabel="query position (day)")
    fig.tight_layout()
    fig.savefig(RES / "attention_example.png", dpi=120)
    res["example_head"] = best
    (RES / "attention.json").write_text(json.dumps(res, indent=1))
    for k, v in res["heads"].items():
        print(k, v)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("what", choices=["logits", "calib", "generate", "attention"])
    p.add_argument("--run", default="sp500_v256_s1337")
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    if a.what == "logits":
        dump_logits(a.run, a.device)
    elif a.what == "calib":
        calib(a.run)
    elif a.what == "generate":
        generate(a.run, a.device)
    else:
        attention(a.run, a.device)


if __name__ == "__main__":
    main()

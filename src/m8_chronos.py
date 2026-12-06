"""M8: Chronos (zero-shot time-series foundation model) against our GPT, on validation.

Chronos-T5 (Ansari et al. 2024) scales a series by its mean absolute value,
bins it into 4,096 tokens and predicts the next token with a T5. Its
pretraining data has no stock prices; the only finance-tagged series it
trained on are in M4 (which ends before 2019), so 2019-21 is out of sample.

For each sampled validation row, the stock's previous (up to) 256 values are
given as context, once as z (the tokeniser's vol-scaled return, unclipped)
and once as raw log returns. The first decoder step's softmax over Chronos's
tokens is read off directly (no sampling); each Chronos token is a point at
its bin centre times the scale, which is converted to z (divided by the
tokeniser's sigma for raw returns) and put in our 256 bins with the
tokeniser's own rule (values beyond +-4 go to the end bins). A floor of 1e-9
per bin, then renormalised, keeps empty bins finite.

Rows: a fixed random sample of the GPT's validation rows (seed 0), saved to
out/m8/chronos_rows.npy. The histogram, GARCH-t, GJR-GARCH-t and the M4 GPT
are read from out/m8/model_scores.npz on the same rows.

    uv run python src/m8_chronos.py --time              # 1,000 rows per model, timing
    uv run python src/m8_chronos.py                     # tiny, mini, small x {z, r}
    uv run python src/m8_chronos.py --summary
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from dataset import SERIES_KEYS, load_tokens  # noqa: E402
from tokenise import bin_z  # noqa: E402

OUT = ROOT / "out" / "m8"
RES = ROOT / "results" / "m8"
TOKENS = "sp500_v256"
CTX = 256
SIZES = ["tiny", "mini", "small"]
INPUTS = ["z", "r"]
LN2 = float(np.log(2.0))


def sample_rows(n, seed=0):
    f = OUT / f"chronos_rows_{n}.npy"
    if f.exists():
        return np.load(f)
    gpt = np.load(ROOT / "out" / "sp500_v256_s1337" / "m7b_scores.npz")["row"]
    rows = np.sort(np.random.default_rng(seed).choice(gpt, size=n, replace=False))
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(f, rows)
    return rows


def all_returns(df):
    """Log return r and tokeniser sigma for every token row (train and val), aligned with df."""
    from m8_benchmark import series_returns
    parts = [series_returns(ric) for ric in df["ric"].unique()]
    rr = pd.concat(parts, ignore_index=True)
    key = df[["ric", "segment", "date"]]
    m = key.merge(rr, on=["ric", "segment", "date"], how="left", validate="1:1")
    ok = m["r"].notna().to_numpy()
    zchk = (m["r"] / m["sigma"]).to_numpy()
    assert np.allclose(zchk[ok], df["z"].to_numpy()[ok], atol=1e-6)
    return m["r"].to_numpy(), m["sigma"].to_numpy()


def contexts(values, df, rows):
    """(n, CTX) left-padded with NaN: the previous CTX values of the same series."""
    sid = df.groupby(SERIES_KEYS, sort=False).ngroup().to_numpy()
    first = pd.Series(np.arange(len(df))).groupby(sid).transform("min").to_numpy()
    out = np.full((len(rows), CTX), np.nan, dtype=np.float32)
    for i, r in enumerate(rows):
        a = max(first[r], r - CTX)
        out[i, CTX - (r - a):] = values[a:r]
    return out


class ChronosBins:
    def __init__(self, size, device):
        from chronos import BaseChronosPipeline
        self.p = BaseChronosPipeline.from_pretrained(f"amazon/chronos-t5-{size}", device_map=device,
                                                     torch_dtype=torch.float32)
        self.device = device
        tk = self.p.tokenizer
        self.nspec = tk.config.n_special_tokens
        ntok = tk.config.n_tokens
        # token t -> centre index t - nspec - 1 (as in output_transform), clamped
        idx = torch.clamp(torch.arange(ntok) - self.nspec - 1, 0, len(tk.centers) - 1)
        self.val = tk.centers.float().cpu()[idx].to(device)
        self.special = torch.arange(ntok, device=device) < self.nspec
        self.t5 = self.p.model.model
        self.start = self.t5.config.decoder_start_token_id

    @torch.no_grad()
    def probs(self, ctx, sigma=None, batch=256):
        """P over our 256 z bins for each context row. sigma: divide values by it (raw-return input)."""
        out = np.empty((len(ctx), 256))
        for s in range(0, len(ctx), batch):
            c = torch.from_numpy(ctx[s:s + batch])
            ids, mask, scale = self.p.tokenizer.context_input_transform(c)
            dec = torch.full((len(c), 1), self.start, device=self.device)
            lg = self.t5(input_ids=ids.to(self.device), attention_mask=mask.to(self.device),
                         decoder_input_ids=dec).logits[:, 0, :].float()
            lg[:, self.special] = -torch.inf
            P = torch.softmax(lg, -1)
            v = self.val[None, :] * scale.float().to(self.device)[:, None]
            if sigma is not None:
                v = v / torch.from_numpy(sigma[s:s + batch].astype(np.float32)).to(self.device)[:, None]
            # tokeniser rule: floor((clip(z) + 4) / 8 * 256), clipped into 0..255
            b = torch.clamp(torch.floor((torch.clamp(v, -4.0, 4.0) + 4.0) / 8.0 * 256), 0, 255).long()
            Q = torch.zeros(len(c), 256, dtype=torch.float32, device=self.device).scatter_add_(1, b, P)
            Q = Q.cpu().double() + 1e-9
            out[s:s + batch] = (Q / Q.sum(1, keepdim=True)).numpy()
        return out


def summaries(Q, tok, centres):
    return {"lp": np.log2(Q[np.arange(len(tok)), tok]), "pv": Q @ centres ** 2,
            "p_dn2": Q[:, :64].sum(1), "p_abs3": Q[:, :32].sum(1) + Q[:, 224:].sum(1)}


def run(a):
    from m7b_regime import CENTRES
    assert np.array_equal(bin_z(np.array([-5.0, 0.0, 3.99]), 256, 4.0), [0, 128, 255])
    df = load_tokens(TOKENS)
    n = 1000 if a.time else a.rows
    rows = sample_rows(a.rows)[:n] if not a.time else sample_rows(a.rows)[:1000]
    tok = df["token"].to_numpy()[rows]
    z = df["z"].to_numpy()
    r, sigma = all_returns(df)
    ctx = {"z": contexts(z, df, rows), "r": contexts(r, df, rows)}
    assert np.isfinite(ctx["r"][:, -1]).all() and np.isfinite(sigma[rows]).all()
    timing = {}
    for size in a.sizes.split(","):
        cb = ChronosBins(size, a.device)
        for inp in INPUTS:
            f = OUT / f"chronos_{size}_{inp}_{n}.npz"
            if f.exists() and not a.time:
                continue
            t0 = time.time()
            Q = cb.probs(ctx[inp], sigma[rows] if inp == "r" else None, batch=a.batch)
            dt = time.time() - t0
            timing[f"{size}_{inp}"] = round(dt / n * 1000, 2)
            s = summaries(Q, tok, CENTRES)
            print(f"{size:5s} {inp}: {dt:.0f}s ({dt / n * 1000:.1f} ms/row), loss {-s['lp'].mean():.4f} bits", flush=True)
            if not a.time:
                np.savez_compressed(f, row=rows, **s)
        del cb
        if a.device == "mps":
            torch.mps.empty_cache()
    if a.time:
        print(json.dumps(timing))


def summary(n):
    from evaluate import cluster_bootstrap_ci
    from m7b_regime import context, summarise
    df = load_tokens(TOKENS)
    rows = sample_rows(n)
    ms = np.load(OUT / "model_scores.npz")
    names = list(ms["names"])
    allrows = np.load(ROOT / "out" / "sp500_v256_s1337" / "m7b_scores.npz")["row"]
    pos = np.searchsorted(allrows, rows)
    assert np.array_equal(allrows[pos], rows)
    models = {}
    for nm in ["histogram", "GARCH-t", "GJR-GARCH-t", "GPT, returns only (M4)"]:
        i = names.index(nm)
        models[nm] = {k: ms[f"{i}|{k}"][pos] for k in ["lp", "pv", "p_dn2", "p_abs3"]}
    for size in SIZES:
        for inp in INPUTS:
            f = OUT / f"chronos_{size}_{inp}_{n}.npz"
            if f.exists():
                s = dict(np.load(f))
                assert np.array_equal(s["row"], rows)
                models[f"Chronos-{size}, input {'z' if inp == 'z' else 'raw returns'}"] = s
    cx = context(df, rows)
    zz = df["z"].to_numpy()[rows]
    sub = (zz != 0) & (np.abs(zz) < 2.9765625)
    lw = np.log2(8 / 256)
    base, garch, gpt = (models[k]["lp"] for k in ["histogram", "GARCH-t", "GPT, returns only (M4)"])
    res = {"rows": int(n), "nll_z_rows": int(sub.sum())}
    for name, s in models.items():
        r = summarise(s, cx)
        for key, ref in [("delta_ci95", base), ("vs_garch_t", garch), ("vs_gpt_m4", gpt)]:
            d = s["lp"] - ref
            lo, hi = cluster_bootstrap_ci(d, cx["dates"])
            r[key] = [round(float(d.mean()), 4), round(lo, 4), round(hi, 4)]
        r["nll_z"] = round(float((-s["lp"] + lw)[sub].mean()), 4)
        res[name] = r
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "chronos.json").write_text(json.dumps(res, indent=1))
    lines = [f"Validation 2019–21, {n:,} sampled rows (seed 0); intervals resample dates.\n",
             "| model | Δ vs histogram [95%] | vs GARCH-t [95%] | vs GPT M4 [95%] | bits/return | realised ÷ predicted variance by turbulence fifth | top-decile P(z<−2) pred / real |",
             "|---|---|---|---|---|---|---|"]
    for name, r in res.items():
        if not isinstance(r, dict):
            continue
        f = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
        lines.append(f"| {name} | {f(r['delta_ci95'])} | {f(r['vs_garch_t'])} | {f(r['vs_gpt_m4'])} | {r['nll_z']:.4f} | "
                     f"{' / '.join(f'{x:.2f}' for x in r['ratio_by_fifth'])} | "
                     f"{r['top_decile_p_dn2'][0]:.3f} / {r['top_decile_p_dn2'][1]:.3f} |")
    txt = "\n".join(lines)
    (RES / "chronos.md").write_text(txt + "\n")
    print(txt)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--time", action="store_true")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--rows", type=int, default=50_000)
    p.add_argument("--sizes", default=",".join(SIZES))
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    if a.summary:
        summary(a.rows)
    else:
        run(a)


if __name__ == "__main__":
    main()

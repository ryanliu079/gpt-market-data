"""M7 head ablation: does the model use the large-move heads, or do they only look the part?

Switch heads off in the trained M4 model (no retraining) and rescore validation.
A forward pre-hook on each layer's attention output projection (c_proj) replaces
one head's slice of the concatenated head outputs: with its mean over many
validation contexts at the same position (mean ablation) or with zero.
model.py is not edited.

    uv run python src/m7_ablation.py                 # every ablation in ABLATIONS
    uv run python src/m7_ablation.py --only L3H3     # one

Per ablation, against the full model on the same rows:
  delta change and the share of the 0.036-bit time gain it removes (paired by row,
  date-cluster interval); loss on days just after a large move vs calm days;
  the spread response: predicted E[z^2] the day after a |z| > 2 move divided by
  predicted E[z^2] after a calm day (realised ratio for reference); and the
  correlation of predicted spread with |z|.
Results: results/m7/ablation.json and ablation.md.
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
from evaluate import cluster_bootstrap_ci, histogram_logp, load_model, plan_windows  # noqa: E402
from tokenise import bin_centres  # noqa: E402

RES = ROOT / "results" / "m7"
TOKENS = "sp500_v256"
RUN = "sp500_v256_s1337"
LN2 = float(np.log(2.0))
TIME_GAIN = 0.0368          # M4 seed 1337: delta(real) - delta(shuffled)

BIG = ["L3H3", "L1H3", "L2H1", "L0H1"]   # largest big-move lift in M7
ABLATIONS = {
    "none": [],
    "L3H3": ["L3H3"],
    "L3H3 zero": ["L3H3"],
    "L3H2 (low lift, layer 3)": ["L3H2"],
    "L3H0 (layer 3)": ["L3H0"],
    "L2H2 (low lift)": ["L2H2"],
    "L1H3": ["L1H3"],
    "L2H1": ["L2H1"],
    "L0H1": ["L0H1"],
    "other big-move heads": ["L1H3", "L2H1", "L0H1"],
    "all four big-move heads": BIG,
}


def parse(head):
    return int(head[1]), int(head[3])


class Ablator:
    """Pre-hooks on c_proj that overwrite chosen heads' channels."""

    def __init__(self, model, means):
        self.model, self.means, self.heads, self.zero = model, means, [], False
        cfg = model.config
        self.hs = cfg.n_embd // cfg.n_head
        self.hooks = [blk.attn.c_proj.register_forward_pre_hook(self._hook(l))
                      for l, blk in enumerate(model.transformer.h)]

    def _hook(self, layer):
        def f(mod, inp):
            heads = [h for l, h in map(parse, self.heads) if l == layer]
            if not heads:
                return None
            y = inp[0].clone()
            T = y.shape[1]
            for h in heads:
                sl = slice(h * self.hs, (h + 1) * self.hs)
                y[:, :, sl] = 0.0 if self.zero else self.means[layer][:T, sl]
            return (y,)
        return f


@torch.no_grad()
def head_means(model, device, n_windows=512, seed=0):
    """Mean c_proj input per layer and position over random val windows: (T, C)."""
    cfg = model.config
    data = np.memmap(ROOT / "data" / TOKENS / "val.bin", dtype=np.uint16, mode="r")
    starts = np.load(ROOT / "data" / TOKENS / f"val_starts_b{cfg.block_size}.npy")
    ix = np.random.default_rng(seed).choice(starts, size=n_windows, replace=False)
    sums = {l: torch.zeros(cfg.block_size, cfg.n_embd, device=device) for l in range(cfg.n_layer)}

    def grab(l):
        def f(mod, inp):
            sums[l] += inp[0].sum(0)
        return f
    hs = [blk.attn.c_proj.register_forward_pre_hook(grab(l)) for l, blk in enumerate(model.transformer.h)]
    for chunk in np.array_split(ix, max(1, n_windows // 64)):
        x = torch.from_numpy(np.stack([data[i:i + cfg.block_size].astype(np.int64) for i in chunk])).to(device)
        model(x, x)
    for h in hs:
        h.remove()
    return {l: s / n_windows for l, s in sums.items()}


@torch.no_grad()
def score(model, jobs, n, device, centres, batch_size=256):
    """Per scored row (sorted by row): log2 p(true token), predicted E[z^2]."""
    rows = np.empty(n, dtype=np.int64)
    lp, pv = np.empty(n), np.empty(n)
    c = torch.tensor(centres, dtype=torch.float32, device=device)
    k0, i = 0, 0
    while i < len(jobs):
        L = jobs[i][2] - jobs[i][1]
        batch = []
        while i < len(jobs) and len(batch) < batch_size and jobs[i][2] - jobs[i][1] == L:
            batch.append(jobs[i])
            i += 1
        x = torch.from_numpy(np.stack([t[a:hi] for t, a, hi, *_ in batch])).to(device)
        y = torch.from_numpy(np.stack([t[a + 1:hi + 1] for t, a, hi, *_ in batch])).to(device)
        logp = torch.log_softmax(model(x, y)[0].float(), -1)
        var = (logp.exp() * c ** 2).sum(-1).cpu().numpy()
        ytrue = torch.gather(logp, -1, y[..., None])[..., 0].cpu().numpy()
        for b, (t, a, hi, lo, off, is_t) in enumerate(batch):
            pos = np.arange(lo, hi + 1)
            pos = pos[is_t[pos]]
            j = pos - a - 1
            m = len(pos)
            rows[k0:k0 + m], lp[k0:k0 + m], pv[k0:k0 + m] = off + pos, ytrue[b, j] / LN2, var[b, j]
            k0 += m
    o = np.argsort(rows)
    return rows[o], lp[o], pv[o]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--only", default=None)
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    model, _ = load_model(ROOT / "out" / RUN, a.device)
    cfg = model.config
    df = load_tokens(TOKENS)
    jobs, offset = [], 0
    for _, g in df.groupby(SERIES_KEYS, sort=False):
        toks = g["token"].to_numpy(dtype=np.int64)
        is_t = (g["split"] == "val").to_numpy()
        for w in plan_windows(is_t, cfg.block_size, 32):
            jobs.append((toks, *w, offset, is_t))
        offset += len(g)
    jobs.sort(key=lambda j: j[2] - j[1])
    n = sum(int(j[5][j[3]:j[2] + 1].sum()) for j in jobs)
    centres = bin_centres(256, 4.0)

    ab = Ablator(model, head_means(model, a.device))
    todo = {k: v for k, v in ABLATIONS.items() if a.only in (None, k) or k == "none"}
    out = {}
    for name, heads in todo.items():
        ab.heads, ab.zero = heads, name.endswith("zero")
        rows, lp, pv = score(model, jobs, n, a.device, centres)
        out[name] = (lp, pv)
        print(name, "loss", round(-lp.mean(), 4), flush=True)

    ev = df.iloc[rows]
    tok, dates = ev["token"].to_numpy(), ev["date"].to_numpy()
    z2 = centres[tok] ** 2
    hist = histogram_logp(df.loc[df["split"] == "train", "token"].to_numpy(), 256)[tok]
    # previous token of the same series (rows are consecutive within a series)
    keys = df[SERIES_KEYS].to_numpy()
    prev = df["token"].to_numpy()[rows - 1]
    same = (keys[rows - 1] == keys[rows]).all(1)
    prev_big = same & (np.abs(centres[prev]) > 2)
    prev_calm = same & (np.abs(centres[prev]) < 1)
    # any |z| > 2 in the previous 5 days of the same series
    big_all = np.abs(centres[df["token"].to_numpy()]) > 2
    after5 = np.zeros(len(rows), bool)
    for k in range(1, 6):
        r = rows - k
        ok = (keys[r] == keys[rows]).all(1)
        after5 |= ok & big_all[r]

    base_lp, base_pv = out["none"]
    res = {"realised_spread_response": round(float(z2[prev_big].mean() / z2[prev_calm].mean()), 3)}
    for name, (lp, pv) in out.items():
        d = lp - base_lp
        lo, hi = cluster_bootstrap_ci(d, dates)
        res[name] = {
            "loss_bits": round(float(-lp.mean()), 4), "delta_bits": round(float((lp - hist).mean()), 4),
            "change_vs_full": round(float(d.mean()), 4), "change_ci95": [round(lo, 4), round(hi, 4)],
            "share_of_time_gain_lost": round(float(-d.mean() / TIME_GAIN), 3),
            "change_after_big_move_5d": round(float(d[after5].mean()), 4),
            "change_calm": round(float(d[~after5].mean()), 4),
            "spread_response": round(float(pv[prev_big].mean() / pv[prev_calm].mean()), 3),
            "corr_pred_sd_abs_z": round(float(np.corrcoef(np.sqrt(pv), np.sqrt(z2))[0, 1]), 4),
        }
    res["rows_after_big_move_5d"] = int(after5.sum())
    RES.mkdir(parents=True, exist_ok=True)
    tag = "" if a.only is None else "_" + a.only.replace(" ", "_")
    (RES / f"ablation{tag}.json").write_text(json.dumps(res, indent=1))
    lines = ["| ablated | loss (bits) | change vs full [95%] | share of time gain lost | change, 5 days after a big move | change, other days | spread response | corr(pred sd, abs z) |",
             "|---|---|---|---|---|---|---|---|"]
    for name in out:
        r = res[name]
        lines.append(f"| {name} | {r['loss_bits']:.4f} | {r['change_vs_full']:+.4f} {r['change_ci95']} | "
                     f"{r['share_of_time_gain_lost']:.0%} | {r['change_after_big_move_5d']:+.4f} | "
                     f"{r['change_calm']:+.4f} | {r['spread_response']:.3f} | {r['corr_pred_sd_abs_z']:.4f} |")
    lines.append(f"\nRealised spread response (E[z^2] after a |z|>2 day / after a |z|<1 day): "
                 f"{res['realised_spread_response']}. Rows within 5 days after a big move: {res['rows_after_big_move_5d']:,}.")
    txt = "\n".join(lines)
    (RES / f"ablation{tag}.md").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()

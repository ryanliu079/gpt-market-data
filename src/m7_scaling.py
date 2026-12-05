"""M7 scaling sweep: validation loss against model size and against training tokens.

Tokeniser: V=256, clip +-4 (kept in M6). Training recipe: the M4 one
(config/sp500_v256.py, 3,000 steps, best-validation checkpoint), seed 1337.

    model size  2L/64d 0.12M, 4L/128d 0.82M (the M4 run), 6L/192d 2.7M,
                8L/256d 6.4M, 8L/384d 14.3M; each with a shuffled-in-time control
    data size   the 0.82M model on 1/16, 1/8, 1/4, 1/2 of the training series
                (random tickers, all years kept); validation unchanged

    uv run python src/m7_scaling.py --build      # write the data subsets
    uv run python src/m7_scaling.py --dry-run
    uv run python src/m7_scaling.py              # run what is not finished
    uv run python src/m7_scaling.py --summary

Real runs go first, shuffled controls last, so they can be stopped early.
Per-run metrics land in results/m7/<name>.json (same fields as M6).
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from run_m6 import evaluate_m6, train_one  # noqa: E402

RES = ROOT / "results" / "m7"
TOKENS = "sp500_v256"
SEED = "1337"
SIZES = {  # name: (n_layer, n_head, n_embd)
    "p012": (2, 2, 64),
    "p082": (4, 4, 128),
    "p27": (6, 6, 192),
    "p64": (8, 8, 256),
    "p143": (8, 8, 384),
}
FRACS = {"d16": 1 / 16, "d8": 1 / 8, "d4": 1 / 4, "d2": 1 / 2}


def build_subsets(block_size=256):
    from dataset import load_tokens, split_arrays
    df = load_tokens(TOKENS)
    rics = np.array(sorted(df["ric"].unique()))
    order = np.random.default_rng(0).permutation(rics)      # nested subsets: d16 within d8 within ...
    val_tokens, val_starts = split_arrays(df, "val", block_size)
    for key, frac in FRACS.items():
        keep = set(order[: int(round(frac * len(rics)))])
        sub = df[df["ric"].isin(keep)]
        tr_tokens, tr_starts = split_arrays(sub, "train", block_size)
        out = ROOT / "data" / f"{TOKENS}_{key}"
        out.mkdir(parents=True, exist_ok=True)
        tr_tokens.tofile(out / "train.bin")
        np.save(out / f"train_starts_b{block_size}.npy", tr_starts)
        val_tokens.tofile(out / "val.bin")
        np.save(out / f"val_starts_b{block_size}.npy", val_starts)
        with open(out / "meta.pkl", "wb") as f:
            pickle.dump({"vocab_size": 256, "tokens": TOKENS, "train_fraction": frac,
                         "tickers": len(keep), "train_tokens": int(len(tr_tokens))}, f)
        print(f"{key}: {len(keep)} tickers, {len(tr_tokens):,} train tokens")


def jobs():
    """(name, dataset, eval tokens, train.py overrides, existing out dir or None)."""
    out = [(f"m7_{key}", f"{TOKENS}_{key}", TOKENS, [], None) for key in FRACS]
    for key, (L, H, d) in SIZES.items():
        ov = [f"--n_layer={L}", f"--n_head={H}", f"--n_embd={d}"]
        existing = f"{TOKENS}_s{SEED}" if key == "p082" else None
        out.append((f"m7_{key}", TOKENS, TOKENS, ov, existing))
    for key, (L, H, d) in SIZES.items():
        ov = [f"--n_layer={L}", f"--n_head={H}", f"--n_embd={d}"]
        existing = f"{TOKENS}_shuf0_s{SEED}" if key == "p082" else None
        out.append((f"m7_{key}_shuf", f"{TOKENS}_shuf0", f"{TOKENS}_shuf0", ov, existing))
    return out


def run(a):
    RES.mkdir(parents=True, exist_ok=True)
    for name, dataset, tokens, ov, existing in jobs():
        if (RES / f"{name}.json").exists():
            continue
        if a.dry_run:
            print(name, dataset, " ".join(ov), f"(rescore {existing})" if existing else "")
            continue
        t0 = time.time()
        out_name = existing or name
        if existing:
            record = {"name": name, "milestone": "M7", "note": f"rescored {existing}", "returncode": 0}
        else:
            record = train_one(name, dataset, SEED, "config/sp500_v256.py", a.device, ov)
            record["milestone"] = "M7"
        if record.get("returncode", 0) == 0:
            ev = evaluate_m6(ROOT / "out" / out_name, tokens, TOKENS, a.device)
            ev.update(run=out_name, dataset=dataset, parameters=record.get("parameters"),
                      best_step=record.get("best_step"))
            record["eval"], record["status"] = ev, "ok"
            (RES / f"{name}.json").write_text(json.dumps(ev, indent=1))
        record["seconds"] = round(time.time() - t0, 1)
        if not existing:
            with open(ROOT / "results" / "runs.jsonl", "a") as f:
                f.write(json.dumps(record) + "\n")
        print(json.dumps(record.get("eval", record)), flush=True)


def n_params(run):
    """Parameters as nanoGPT reports them (position embeddings excluded)."""
    import torch
    sd = torch.load(ROOT / "out" / run / "ckpt.pt", map_location="cpu")["model"]
    return sum(v.numel() for k, v in sd.items() if "wpe" not in k and "lm_head" not in k)


def summary():
    import matplotlib.pyplot as plt
    res = {}
    for name, dataset, *_ in jobs():
        p = RES / f"{name}.json"
        if p.exists():
            res[name] = json.loads(p.read_text())
    full_tokens = 6_834_523                      # train tokens of sp500_v256
    lines = ["| run | params | train tokens | val loss (bits) | delta [95%] | shuffled delta | time gain | bits/return | best step |",
             "|---|---|---|---|---|---|---|---|---|"]
    size_pts, data_pts = [], []
    for name, r in res.items():
        if name.endswith("_shuf"):
            continue
        key = name.removeprefix("m7_")
        npar = n_params(r["run"])
        if key in FRACS:
            with open(ROOT / "data" / f"{TOKENS}_{key}" / "meta.pkl", "rb") as f:
                ntok = pickle.load(f)["train_tokens"]
        else:
            ntok = full_tokens
        sh = res.get(f"{name}_shuf")
        tg = r["delta_bits"] - sh["delta_bits"] if sh else None
        lines.append(f"| {name} | {npar / 1e6:.2f}M | {ntok / 1e6:.2f}M | {r['H_model_bits']:.4f} | "
                     f"{r['delta_bits']:.4f} {r['delta_ci95']} | {sh['delta_bits'] if sh else ''} | "
                     f"{f'{tg:+.4f}' if tg is not None else ''} | {r['nll_z_model']:.4f} | {r.get('best_step', '')} |")
        if key in SIZES:
            size_pts.append((npar, r["H_model_bits"], sh["H_model_bits"] if sh else np.nan, tg))
        if key in FRACS or key == "p082":
            data_pts.append((ntok, r["H_model_bits"]))
    txt = "\n".join(lines)
    print(txt)
    (RES / "scaling.md").write_text(txt + "\n")
    if not size_pts:
        return
    size_pts.sort(), data_pts.sort()
    from matplotlib.ticker import FuncFormatter
    h0 = next(iter(res.values()))["H0_bits"]
    fmt = FuncFormatter(lambda v, _: f"{v / 1e6:g}M")
    blue, orange = "#257de0", "#f47230"
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    P = np.array(size_pts, dtype=float)
    ax[0].semilogx(P[:, 0], P[:, 1], "o-", color=blue, lw=2, ms=7, label="real order")
    if np.isfinite(P[:, 2]).any():
        ax[0].semilogx(P[:, 0], P[:, 2], "s--", color=orange, lw=2, ms=7, label="shuffled in time")
    for x, y in P[:, :2]:
        ax[0].annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax[0].set(xlabel="parameters", ylabel="validation loss (bits/token)", title="Loss vs model size")
    ax[0].legend(fontsize=8, frameon=False)
    ok = np.isfinite(P[:, 3].astype(float))
    if ok.any():
        ax[1].semilogx(P[ok, 0], P[ok, 3], "o-", color=blue, lw=2, ms=7)
        ax[1].set(ylabel="bits/token")
    else:
        ax[1].text(0.5, 0.5, "shuffled controls still running", ha="center", va="center",
                   transform=ax[1].transAxes, color="#666666")
        ax[1].set_xticks([])
        ax[1].set_yticks([])
    ax[1].set(xlabel="parameters", title="Time gain (real minus shuffled)")
    D = np.array(data_pts, dtype=float)
    ax[2].semilogx(D[:, 0], D[:, 1], "o-", color=blue, lw=2, ms=7)
    for x, y in D:
        ax[2].annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax[2].set(xlabel="training tokens (0.82M model)", ylabel="validation loss (bits/token)", title="Loss vs data")
    for a in ax:
        a.xaxis.set_major_formatter(fmt)
        a.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
        a.grid(alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    for a in (ax[0], ax[2]):
        lo, hi = a.get_ylim()
        a.set_ylim(lo, hi + 0.15 * (hi - lo))
    fig.suptitle(f"Scaling on S&P 500 daily tokens (V=256, clip 4; validation 2019–21; seed 1337; "
                 f"train histogram {h0:.3f} bits)")
    fig.tight_layout()
    fig.savefig(RES / "scaling.png", dpi=130)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--build", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    if a.build:
        build_subsets()
    elif a.summary:
        summary()
    else:
        run(a)


if __name__ == "__main__":
    main()

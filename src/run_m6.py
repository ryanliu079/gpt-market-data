"""M6 tokeniser sweep: train, score and compare the variants in m6_tokenisers.py.

    uv run python src/run_m6.py --dry-run        # print the plan
    uv run python src/run_m6.py                  # full grid (skips finished runs)
    uv run python src/run_m6.py --summary        # table from finished runs

Each variant gets real runs over seeds plus one shuffled-in-time control. The
M4 checkpoints (V=256, clip 4) are rescored, not retrained. Models and training
are the M4 ones (train.py, config/sp500_v256.py); only the tokens change.

Metrics, all on validation:
  delta      bits/token over the tokeniser's own train histogram (as in M4)
  time gain  delta(real) - delta(shuffled control), paired by row, dates resampled
  nll_z      bits per return as a density in z units: -log2 p(bin) + log2 width.
             Comparable across tokenisers, on a common subset of rows: z != 0
             (unchanged closes are a point mass) and |z| inside the interior bins
             of every variant (so no row sits in a clip bin of any tokeniser).
"""

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
from m6_tokenisers import BASE, VARIANTS, variant_edges  # noqa: E402

STEP = re.compile(r"^step (\d+): train loss ([\d.]+), val loss ([\d.]+)")
RES = ROOT / "results" / "m6"
SEEDS = ["1337", "1", "2"]
SHUF_SEED = "1337"


def short(variant):
    return variant.removeprefix("sp500_")


def run_name(variant, seed, shuf):
    if variant == BASE:  # the M4 runs
        return f"{BASE}_shuf0_s{seed}" if shuf else f"{BASE}_s{seed}"
    return f"m6_{short(variant)}{'_shuf' if shuf else ''}_s{seed}"


def common_bound() -> float:
    """Largest |z| that is inside an interior bin for every variant."""
    b = np.inf
    for name in VARIANTS:
        e = variant_edges(name)
        b = min(b, -e[1], e[-2])
    return float(b)


def git_commit() -> str:
    h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return h + ("+dirty" if dirty else "")


def evaluate_m6(out_dir: Path, tokens: str, variant: str, device="mps", stride=32) -> dict:
    """Score every val token once; save per-row scores; return summary metrics."""
    from dataset import load_tokens
    from evaluate import cluster_bootstrap_ci, histogram_logp, load_model, score_split
    model, ckpt = load_model(out_dir, device)
    vocab, block = model.config.vocab_size, model.config.block_size
    assert vocab == VARIANTS[variant]["vocab"], (vocab, variant)
    df = load_tokens(tokens)
    s = score_split(model, df, "val", block, stride, device)
    ev = df.iloc[s["row"]]
    tok, z, dates = ev["token"].to_numpy(), ev["z"].to_numpy(), ev["date"].to_numpy()
    lp_hist = histogram_logp(df.loc[df["split"] == "train", "token"].to_numpy(), vocab)[tok]
    gain = s["logp_model"] - lp_hist
    lo, hi = cluster_bootstrap_ci(gain, dates)

    lw = np.log2(np.diff(variant_edges(variant)))[tok]
    sub = (z != 0) & (np.abs(z) < common_bound())
    nll_model = -s["logp_model"] + lw
    nll_hist = -lp_hist + lw

    up = tok >= vocab // 2
    train_up = float((df.loc[df["split"] == "train", "token"] >= vocab // 2).mean())
    np.savez_compressed(Path(out_dir) / "val_scores.npz", row=s["row"], logp_model=s["logp_model"],
                        logp_hist=lp_hist, p_up=s["p_up"])
    return {
        "variant": variant, "tokens": tokens, "tokens_scored": int(len(tok)),
        "H0_bits": round(float(-lp_hist.mean()), 4),
        "H_model_bits": round(float(-s["logp_model"].mean()), 4),
        "delta_bits": round(float(gain.mean()), 4), "delta_ci95": [round(lo, 4), round(hi, 4)],
        "nll_z_model": round(float(nll_model[sub].mean()), 4),
        "nll_z_hist": round(float(nll_hist[sub].mean()), 4),
        "nll_z_rows": int(sub.sum()), "nll_z_bound": round(common_bound(), 4),
        "sign_acc_model": round(float(((s["p_up"] > 0.5) == up).mean()), 4),
        "sign_acc_majority": round(float((up == (train_up > 0.5)).mean()), 4),
        "ckpt_iter": int(ckpt["iter_num"]),
    }


def train_one(name, dataset, seed, config, device, overrides):
    run_dir = ROOT / "results" / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(SRC / "train.py"), config, f"--out_dir=out/{name}", f"--dataset={dataset}",
           f"--seed={seed}", f"--device={device}", *overrides]
    record = {"name": name, "milestone": "M6", "started": dt.datetime.now().isoformat(timespec="seconds"),
              "commit": git_commit(), "config": config, "tokens": dataset,
              "overrides": [f"--seed={seed}", *overrides], "status": "failed"}
    curve, tail = [], []
    with open(run_dir / "train.log", "w") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            log.write(line)
            tail = (tail + [line.rstrip()])[-15:]
            m = STEP.match(line)
            if m:
                curve.append((int(m[1]), float(m[2]), float(m[3])))
                print(f"[{name}] {line.rstrip()}", flush=True)
            elif "number of parameters" in line:
                record["parameters"] = line.strip().split(": ")[-1]
        record["returncode"] = proc.wait()
    if curve:
        (run_dir / "curve.csv").write_text(
            "step,train_loss,val_loss\n" + "\n".join(f"{s},{tr},{va}" for s, tr, va in curve) + "\n")
        best = min(curve, key=lambda c: c[2])
        record.update(best_step=best[0], best_val_loss=best[2],
                      final_train_loss=curve[-1][1], final_val_loss=curve[-1][2])
    if record["returncode"] != 0:
        record["error_tail"] = tail
    return record


def jobs(variants, seeds):
    """Seed-major order, so a first full pass over every variant finishes early."""
    out = []
    for seed in seeds:
        for v in variants:
            out.append((v, seed, False))
            if seed == SHUF_SEED:
                out.append((v, seed, True))
    return out


def run_grid(a):
    RES.mkdir(parents=True, exist_ok=True)
    for v, seed, shuf in jobs(a.variants.split(","), a.seeds.split(",")):
        name = run_name(v, seed, shuf)
        tokens = f"{v}_shuf0" if shuf else v
        if (RES / f"{name}.json").exists():
            continue
        if a.dry_run:
            print(name, tokens, "rescore" if v == BASE else "train")
            continue
        t0 = time.time()
        if v == BASE:
            record = {"name": name, "milestone": "M6", "note": "M4 checkpoint rescored", "status": "trained"}
        else:
            record = train_one(name, tokens, seed, a.config, a.device, a.overrides)
        if record.get("returncode", 0) == 0:
            record["eval"] = evaluate_m6(ROOT / "out" / name, tokens, v, a.device)
            record["status"] = "ok"
            (RES / f"{name}.json").write_text(json.dumps(record["eval"], indent=1))
        record["seconds"] = round(time.time() - t0, 1)
        if v != BASE:
            with open(ROOT / "results" / "runs.jsonl", "a") as f:
                f.write(json.dumps(record) + "\n")
        print(json.dumps(record.get("eval", record)), flush=True)


def paired_time_gain(v, seed):
    """delta(real) - delta(shuffled), per row, with a date-cluster interval."""
    from dataset import load_tokens
    from evaluate import cluster_bootstrap_ci
    r = np.load(ROOT / "out" / run_name(v, seed, False) / "val_scores.npz")
    s = np.load(ROOT / "out" / run_name(v, SHUF_SEED, True) / "val_scores.npz")
    assert np.array_equal(r["row"], s["row"])
    d = (r["logp_model"] - r["logp_hist"]) - (s["logp_model"] - s["logp_hist"])
    dates = load_tokens(v)["date"].to_numpy()[r["row"]]
    lo, hi = cluster_bootstrap_ci(d, dates)
    return float(d.mean()), lo, hi


def summary():
    rows = []
    for v, spec in VARIANTS.items():
        real = [json.loads(p.read_text()) for s in SEEDS if (p := RES / f"{run_name(v, s, False)}.json").exists()]
        shp = RES / f"{run_name(v, SHUF_SEED, True)}.json"
        if not real:
            continue
        sh = json.loads(shp.read_text()) if shp.exists() else None
        d = np.array([r["delta_bits"] for r in real])
        nz = np.array([r["nll_z_model"] for r in real])
        tg = paired_time_gain(v, SHUF_SEED) if sh and (RES / f"{run_name(v, SHUF_SEED, False)}.json").exists() \
            else None
        rows.append([short(v), spec["vocab"], spec["clip"], spec["kind"], len(real), real[0]["H0_bits"],
                     f"{d.mean():.4f} ({d.std(ddof=1) if len(d) > 1 else float('nan'):.4f})",
                     f"{sh['delta_bits']:.4f}" if sh else "",
                     f"{tg[0]:+.4f} [{tg[1]:+.4f}, {tg[2]:+.4f}]" if tg else "",
                     f"{nz.mean():.4f}", f"{real[0]['nll_z_hist']:.4f}",
                     f"{np.mean([r['sign_acc_model'] for r in real]):.4f}", f"{real[0]['sign_acc_majority']:.4f}"])
    head = ["variant", "V", "clip", "bins", "seeds", "H0", "delta (sd)", "delta shuf", "time gain s1337 [95%]",
            "nll_z model", "nll_z hist", "sign acc", "majority"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    txt = "\n".join(lines)
    if rows:
        txt += f"\n\nnll_z rows: {real[0]['nll_z_rows']:,}, 0 < |z| < {real[0]['nll_z_bound']} (same rows for every variant)"
    print(txt)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "summary.md").write_text(txt + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--variants", default=",".join(VARIANTS))
    p.add_argument("--seeds", default=",".join(SEEDS))
    p.add_argument("--config", default="config/sp500_v256.py")
    p.add_argument("--device", default="mps")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summary", action="store_true")
    p.add_argument("overrides", nargs="*", help="passed to train.py (put them after --)")
    a = p.parse_args()
    summary() if a.summary else run_grid(a)


if __name__ == "__main__":
    main()

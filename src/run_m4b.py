"""Run the M4b or M5 grid: returns only vs added market inputs, over seeds, plus the
shuffled-feature control. Each run is trained, evaluated and logged like
run_experiment.py (results/runs/<name>/, one line in results/runs.jsonl).

    uv run python src/run_m4b.py                         # full grid
    uv run python src/run_m4b.py --arms mkt --seeds 1    # one run
    uv run python src/run_m4b.py --dry-run               # print the plan

Arms (aux features fed to the model, dataset):
    none       returns only, through the same code path as the others
    mkt        + market return
    mom        + 12-1 momentum
    mkt_mom    + both
    mkt_mom_fshuf  both, with features shuffled across dates (control: must lose the gain)

Runs one at a time; skip a finished run with --skip-done.
"""

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
STEP = re.compile(r"^step (\d+): train loss ([\d.]+), val loss ([\d.]+)")

ARMS = {
    "none": ("", "aux"),
    "mkt": ("mkt", "aux"),
    "mom": ("mom", "aux"),
    "mkt_mom": ("mkt,mom", "aux"),
    "mkt_mom_fshuf": ("mkt,mom", "aux_fshuf0"),
}

# M5 stage 1 (--set m5): build both datasets first with
#   aux_features.py --groups mkt iv earn oracle --name m5 [--shuffle-seed 0]
IV = "iv_rv,iv_term,iv_chg,has_iv"
EARN = "earn_since,earn_due,has_earn"
M5_ARMS = {
    "none": ("", "m5"),
    "mkt": ("mkt", "m5"),
    "mkt_iv": (f"mkt,{IV}", "m5"),
    "mkt_earn": (f"mkt,{EARN}", "m5"),
    "mkt_iv_earn": (f"mkt,{IV},{EARN}", "m5"),
    "mkt_iv_earn_fshuf": (f"mkt,{IV},{EARN}", "m5_fshuf0"),
    "oracle": (f"mkt,{IV},{EARN},earn_next", "m5"),  # ceiling only: uses actual report dates
}
# M5 stage 2 (--set m5s2): one-month target. Build both datasets first with
#   aux_features.py --groups mkt iv earn rev surp short fund --name m5s2 --target m21 [--shuffle-seed 0]
S1 = f"mkt,{IV},{EARN}"
REV, SURP, SHORT, FUND = "rev21,rev63,n_est,has_est", "surp_pct,surp_px,has_surp", \
    "short_pct,short_chg,dtc,has_short", "sales_g,roa,has_fund"
S2_ARMS = {
    "none": ("", "m5s2"),
    "s1": (S1, "m5s2"),
    "s1_rev": (f"{S1},{REV}", "m5s2"),
    "s1_surp": (f"{S1},{SURP}", "m5s2"),
    "s1_short": (f"{S1},{SHORT}", "m5s2"),
    "s1_all": (f"{S1},{REV},{SURP},{SHORT}", "m5s2"),
    "s1_all_fshuf": (f"{S1},{REV},{SURP},{SHORT}", "m5s2_fshuf0"),
    "s1_all_fund": (f"{S1},{REV},{SURP},{SHORT},{FUND}", "m5s2"),
}
# --set m5s2x: the same arms on the market-relative one-month target. Add it to
# both datasets with: python src/m5_stage2.py --target m21x sp500_v256_m5s2 sp500_v256_m5s2_fshuf0
# M7b (--set m7b): market turbulence. Build both datasets first with
#   aux_features.py --tokens sp500_v256 --groups mkt iv earn turb --name m7b [--shuffle-seed 0]
# Baselines are the M5 runs m5_none_* and m5_mkt_iv_earn_* (identical shared columns and seeds).
TURB = "turb5,turb21"
M7B_ARMS = {
    "turb": (TURB, "m7b"),
    "mkt_turb": (f"mkt,{TURB}", "m7b"),
    "s1_turb": (f"{S1},{TURB}", "m7b"),
    "s1_turb_fshuf": (f"{S1},{TURB}", "m7b_fshuf0"),
}
SETS = {"m4b": ARMS, "m5": M5_ARMS, "m5s2": S2_ARMS, "m5s2x": S2_ARMS, "m7b": M7B_ARMS}
SET_OVERRIDES = {"m5s2": ["--target=m21"], "m5s2x": ["--target=m21x"]}


def git_commit() -> str:
    h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return h + ("+dirty" if dirty else "")


def run_one(name, tokens, feats, suffix, config, overrides, device):
    from evaluate_aux import evaluate
    dataset = f"{tokens}_{suffix}"
    run_dir = ROOT / "results" / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    out_dir = f"out/{name}"
    cmd = [sys.executable, str(SRC / "train_aux.py"), config, f"--out_dir={out_dir}",
           f"--dataset={dataset}", f"--aux_features={feats}", f"--device={device}", *overrides]
    record = {"name": name, "milestone": name.split("_")[0].upper().replace("M5S2X", "M5").replace("M5S2", "M5"), "started": dt.datetime.now().isoformat(timespec="seconds"),
              "commit": git_commit(), "config": config, "tokens": dataset, "aux_features": feats,
              "overrides": overrides, "status": "failed"}
    curve, tail, t0 = [], [], time.time()
    try:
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
        else:
            record["eval"] = evaluate(ROOT / out_dir, tokens, device=device)
            record["status"] = "ok"
    except BaseException as e:
        record["error"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        record["seconds"] = round(time.time() - t0, 1)
        with open(ROOT / "results" / "runs.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record.get("eval", record), indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tokens", default="sp500_v256")
    p.add_argument("--config", default="config/sp500_v256.py")
    p.add_argument("--set", choices=list(SETS), default="m4b")
    p.add_argument("--arms", default=None, help="default: every arm of the set")
    p.add_argument("--seeds", default="1,2,1337")
    p.add_argument("--device", default="mps")
    p.add_argument("--prefix", default=None, help="default: the set name")
    p.add_argument("--skip-done", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("overrides", nargs="*", help="passed to train_aux.py (put them after --)")
    a = p.parse_args()
    arms = SETS[a.set]
    a.arms = a.arms or ",".join(arms)
    a.prefix = a.prefix or a.set

    for suffix in sorted({arms[arm][1] for arm in a.arms.split(",")}):
        if not (ROOT / "data" / f"{a.tokens}_{suffix}" / "meta.pkl").exists():
            sys.exit(f"Missing data/{a.tokens}_{suffix}: run src/aux_features.py first.")
    for seed in a.seeds.split(","):
        for arm in a.arms.split(","):
            feats, suffix = arms[arm]
            name = f"{a.prefix}_{arm}_s{seed}"
            if a.skip_done and (ROOT / "out" / name / "ckpt.pt").exists():
                continue
            if a.dry_run:
                print(name, feats or "(none)", f"{a.tokens}_{suffix}")
                continue
            run_one(name, a.tokens, feats, suffix, a.config,
                    [f"--seed={seed}", *SET_OVERRIDES.get(a.set, []), *a.overrides], a.device)


if __name__ == "__main__":
    main()

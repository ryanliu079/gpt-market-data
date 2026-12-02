"""Train, evaluate and log one run. Every run is recorded, including failures.

Usage (from the repo root):
    uv run python src/run_experiment.py --name etf_v256 --config config/etf_v256.py --tokens etf_v256
    uv run python src/run_experiment.py --name etf_shuf0 --config config/etf_v256.py --tokens etf_v256_shuf0

Extra arguments after `--` go straight to train.py, e.g. `-- --n_layer=2`.

Writes:
    results/runs/<name>/train.log   full training output
    results/runs/<name>/curve.csv   step, train loss, val loss (nats)
    results/runs.jsonl              one summary line per run, appended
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
STEP = re.compile(r"^step (\d+): train loss ([\d.]+), val loss ([\d.]+)")


def git_commit() -> str:
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return h + ("+dirty" if dirty else "")
    except OSError:
        return "unknown"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--name", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--tokens", required=True, help="token table / dataset name under data/")
    p.add_argument("--no-eval", action="store_true")
    p.add_argument("overrides", nargs="*", help="passed to train.py (put them after --)")
    a = p.parse_args()

    run_dir = ROOT / "results" / "runs" / a.name
    run_dir.mkdir(parents=True, exist_ok=True)
    out_dir = f"out/{a.name}"
    cmd = [sys.executable, str(SRC / "train.py"), a.config,
           f"--out_dir={out_dir}", f"--dataset={a.tokens}", *a.overrides]

    record = {
        "name": a.name, "started": dt.datetime.now().isoformat(timespec="seconds"),
        "commit": git_commit(), "config": a.config, "tokens": a.tokens,
        "overrides": a.overrides, "status": "failed",
    }
    curve, tail, t0 = [], [], time.time()
    try:
        with open(run_dir / "train.log", "w", buffering=1) as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                log.write(line)
                tail = (tail + [line.rstrip()])[-15:]
                m = STEP.match(line)
                if m:
                    curve.append((int(m[1]), float(m[2]), float(m[3])))
                    print(line.rstrip(), flush=True)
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
            record["status"] = "trained"
            if not a.no_eval:
                from evaluate import evaluate
                record["eval"] = evaluate(ROOT / out_dir, a.tokens, split="val")
                record["status"] = "ok"
    except BaseException as e:  # log the failure, then re-raise
        record["error"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        record["seconds"] = round(time.time() - t0, 1)
        with open(ROOT / "results" / "runs.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()

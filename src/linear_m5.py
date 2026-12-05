"""M5: the linear way of weighting inputs, scored with the same Δ as the GPT.

A plain regression of the next return cannot be scored in bits, and cannot
use inputs that predict the size rather than the sign of a move. So the linear
model here outputs a full distribution: a softmax over the V token bins whose
logits are a linear function of the inputs (multinomial logistic regression).

Inputs on day t, all known at the close of day t:
    returns summary (always): z_t, |z_t|, mean |z| over the last 5, 21 and 63
        days of the series, mean z over the last 5 days, and over the last 63
        days the share of unchanged closes and the mean z^2. Standardised on train.
    the same extra columns the GPT gets (from data/<dataset>/all_aux.npy).
Target: the token of day t+1 in the same series, or with --target m21 the
one-month target of day t (M5 stage 2, from data/<dataset>/all_y_m21.npy;
intervals then resample whole months, since neighbouring targets overlap).

Fitted on train with Adam (CPU by default, so it can run beside GPU training);
scored on every validation token that has a predecessor in its series. Each
run appends one line to results/runs.jsonl.

    uv run python src/linear_m5.py --arm mkt_iv_earn
    uv run python src/linear_m5.py --all
"""

import argparse
import datetime as dt
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import SERIES_KEYS, load_tokens
from evaluate import cluster_bootstrap_ci, histogram_logp
from run_m4b import M5_ARMS, S2_ARMS, git_commit

ROOT = Path(__file__).resolve().parent.parent
LN2 = float(np.log(2.0))


def returns_summary(df: pd.DataFrame) -> np.ndarray:
    g = df.groupby(SERIES_KEYS, sort=False)["z"]
    az = df["z"].abs().groupby([df[k] for k in SERIES_KEYS], sort=False)
    cols = [df["z"], df["z"].abs()]
    for w in (5, 21, 63):
        cols.append(az.transform(lambda s, w=w: s.rolling(w, min_periods=1).mean()))
    cols.append(g.transform(lambda s: s.rolling(5, min_periods=1).mean()))
    # the stock's character, which the GPT reads off its context: share of
    # unchanged closes (tick size) and the typical squared move
    cols.append(g.transform(lambda s: (s == 0).astype(float).rolling(63, min_periods=1).mean()))
    cols.append(g.transform(lambda s: (s ** 2).rolling(63, min_periods=1).mean()))
    return np.column_stack([c.to_numpy(np.float64) for c in cols])


def fit(X, y, vocab, epochs, batch, lr, seed, device):
    torch.manual_seed(seed)
    model = torch.nn.Linear(X.shape[1], vocab).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    n = len(y)
    for ep in range(epochs):
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            loss = torch.nn.functional.cross_entropy(model(Xt[idx].to(device)), yt[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        print(f"  epoch {ep + 1}: train loss {total / n:.4f} nats", flush=True)
    return model


def run(arm: str, tokens: str, epochs: int, batch: int, lr: float, seed: int, device: str,
        prefix: str = "m5lin", recent_since: str = "2005-01-01", target: str = "") -> dict:
    feats, suffix = (S2_ARMS if target else M5_ARMS)[arm]
    dataset = f"{tokens}_{suffix}"
    t0 = time.time()
    df = load_tokens(tokens)
    data_dir = ROOT / "data" / dataset
    with open(data_dir / "meta.pkl", "rb") as f:
        meta = pickle.load(f)
    names = [c for c in feats.split(",") if c]
    vocab = meta["vocab_size"]

    R = returns_summary(df)
    is_train = (df["split"] == "train").to_numpy()
    R = (R - R[is_train].mean(0)) / R[is_train].std(0)
    X = R
    if names:
        all_aux = np.load(data_dir / "all_aux.npy")
        X = np.column_stack([R, all_aux[:, [meta["aux_features"].index(c) for c in names]]])
    X = X.astype(np.float32)

    if target:
        # row i predicts its own one-month target; -1 = none (window leaves the series or split)
        y_next = np.load(data_dir / f"all_y_{target}.npy").astype(np.int64)
        split = df["split"].to_numpy()
        tr, va = (y_next >= 0) & (split == "train"), (y_next >= 0) & (split == "val")
        shift = 0
    else:
        # row i predicts the token of row i+1 when both are in the same series
        same = (df[SERIES_KEYS].shift(-1) == df[SERIES_KEYS]).all(axis=1).to_numpy()
        nxt_split = df["split"].shift(-1).to_numpy()
        tok = df["token"].to_numpy(np.int64)
        y_next = np.r_[tok[1:], 0]
        tr = same & (nxt_split == "train")
        va = same & (nxt_split == "val")
        shift = 1

    print(f"[{prefix}_{arm}] inputs: returns summary + {names or 'nothing'}; "
          f"{tr.sum():,} train rows, {va.sum():,} val rows", flush=True)
    model = fit(X[tr], y_next[tr], vocab, epochs, batch, lr, seed, device)
    with torch.no_grad():
        lsm = torch.log_softmax(model(torch.from_numpy(X[va]).to(device)), -1).cpu().numpy()
    ytrue = y_next[va]
    logp = lsm[np.arange(len(ytrue)), ytrue] / LN2
    rows = np.flatnonzero(va) + shift          # the row whose token is the target (daily) or the row itself
    dates = df["date"].to_numpy()[rows]
    if target:
        dates = dates.astype("datetime64[M]")
        train = df[tr].assign(token=y_next[tr])
    else:
        train = df[is_train]
    out = {"split": "val", "target": target or "next", "tokens_scored": int(va.sum()), "aux_features": names,
           "model": "linear softmax"}
    for tag, base in [("", train["token"].to_numpy()),
                      ("_recent", train.loc[train["date"] >= pd.Timestamp(recent_since), "token"].to_numpy())]:
        gain = logp - histogram_logp(base, vocab)[ytrue]
        lo, hi = cluster_bootstrap_ci(gain, dates)
        out[f"delta{tag}_bits"] = round(float(gain.mean()), 4)
        out[f"delta{tag}_ci95"] = [round(lo, 4), round(hi, 4)]
    base_dir = ROOT / "data" / meta.get("base", dataset)
    with open(base_dir / "meta.pkl", "rb") as f:
        base_cols = pickle.load(f)["aux_features"]
    base_all = np.load(base_dir / "all_aux.npy", mmap_mode="r")
    gain = logp - histogram_logp(train["token"].to_numpy(), vocab)[ytrue]
    for flag in [c for c in ("has_iv", "has_earn", "has_est", "has_short", "has_fund") if c in base_cols]:
        m = np.asarray(base_all[rows, base_cols.index(flag)]) > 0.5
        lo, hi = cluster_bootstrap_ci(gain[m], dates[m])
        out[f"delta_{flag}_bits"] = round(float(gain[m].mean()), 4)
        out[f"delta_{flag}_ci95"] = [round(lo, 4), round(hi, 4)]
    up = ytrue >= vocab // 2
    out["sign_acc_model"] = round(float(((np.exp(lsm[:, vocab // 2:]).sum(1) > 0.5) == up).mean()), 4)

    name = f"{prefix}_{arm}"
    record = {"name": name, "milestone": "M5", "target": target or "next", "started": dt.datetime.now().isoformat(timespec="seconds"),
              "commit": git_commit(), "model": "linear", "tokens": dataset, "aux_features": feats,
              "epochs": epochs, "lr": lr, "batch": batch, "seed": seed, "status": "ok", "eval": out,
              "seconds": round(time.time() - t0, 1)}
    run_dir = ROOT / "results" / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    score_dir = ROOT / "out" / name                   # per-row scores, for paired comparisons (gitignored)
    score_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(score_dir / "val_scores.npz", row=rows, logp=logp.astype(np.float32))
    (run_dir / "eval.json").write_text(json.dumps(record, indent=2))
    with open(ROOT / "results" / "runs.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")
    print(json.dumps(out, indent=2), flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--arm", help="an arm of M5_ARMS, or of S2_ARMS with --target m21")
    p.add_argument("--all", action="store_true", help="every arm of the set")
    p.add_argument("--target", default="", choices=["", "m21", "m21x"])
    p.add_argument("--tokens", default="sp500_v256")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=8192)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--prefix", default="m5lin")
    a = p.parse_args()
    arm_set = S2_ARMS if a.target else M5_ARMS
    arms = list(arm_set) if a.all else [a.arm]
    if arms == [None] or any(x not in arm_set for x in arms):
        p.error(f"give --all or --arm from {list(arm_set)}")
    for arm in arms:
        run(arm, a.tokens, a.epochs, a.batch, a.lr, a.seed, a.device, a.prefix, target=a.target)


if __name__ == "__main__":
    main()

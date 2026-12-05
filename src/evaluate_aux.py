"""Score a GPTAux checkpoint on validation, same measurement as evaluate.py (M4b).

Every validation token is scored exactly once with up to block_size tokens of
same-ticker context (plan_windows from evaluate.py); the features of each
context day are fed alongside its token. Reports Δ against the all-train
histogram and against the recent-train histogram (2005 on), each with a
95% interval from resampling whole dates.

    uv run python src/evaluate_aux.py --out_dir out/m4b_mkt_mom_s1 --tokens sp500_v256

A checkpoint trained on the one-month target (M5 stage 2, target 'm21') is
scored on every validation row that has such a target, from the model output
at that row itself (its input includes day t). Neighbouring one-month targets
overlap, so its intervals resample whole calendar months instead of dates.
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aux_features import compute_features, shuffle_features, standardise
from dataset import SERIES_KEYS, load_tokens
from evaluate import LN2, cluster_bootstrap_ci, histogram_logp, plan_windows
from model_aux import GPTAux, GPTAuxConfig

ROOT = Path(__file__).resolve().parent.parent


def load_model(out_dir, device):
    ckpt = torch.load(Path(out_dir) / "ckpt.pt", map_location=device, weights_only=False)
    model = GPTAux(GPTAuxConfig(**ckpt["model_args"]))
    model.load_state_dict(ckpt["model"])
    return model.eval().to(device), ckpt


@torch.no_grad()
def score_split(model, toks_all, feats_all, df, split, block_size, stride, device, batch_size=256,
                y_all=None):
    """Score each target once. Returns (rows, log2 p of the target, P(up)).

    Daily (y_all None): row p is predicted from the output at p-1.
    One-month (y_all given, -1 = none): row p's target y_all[p] is predicted
    from the output at p. Both use the same windows: a scored position q reads
    the output at q-1, and for the one-month target q stands for row q-1.
    """
    jobs, offset = [], 0
    targets_all = toks_all if y_all is None else y_all
    shift = 0 if y_all is None else 1
    for _, g in df.groupby(SERIES_KEYS, sort=False):
        n = len(g)
        is_target = (g["split"] == split).to_numpy()
        if y_all is not None:
            has = is_target & (y_all[offset:offset + n] >= 0)
            is_target = np.concatenate([[False], has[:-1]])  # position q scores row q-1
        for a, hi, lo in plan_windows(is_target, block_size, stride):
            jobs.append((offset, a, hi, lo, is_target))
        offset += n
    jobs.sort(key=lambda j: j[2] - j[1])

    rows, logp, p_up = [], [], []
    half = model.config.vocab_size // 2
    i = 0
    while i < len(jobs):
        length = jobs[i][2] - jobs[i][1]
        batch = []
        while i < len(jobs) and len(batch) < batch_size and jobs[i][2] - jobs[i][1] == length:
            batch.append(jobs[i])
            i += 1
        x = torch.from_numpy(np.stack([toks_all[o + a:o + hi] for o, a, hi, *_ in batch])).to(device)
        f = None
        if feats_all is not None:
            f = torch.from_numpy(np.stack([feats_all[o + a:o + hi] for o, a, hi, *_ in batch])).to(device)
        lsm = torch.log_softmax(model(x, f)[0].float(), dim=-1).cpu().numpy()
        for k, (o, a, hi, lo, is_target) in enumerate(batch):
            pos = np.arange(lo, hi + 1)
            pos = pos[is_target[pos]]
            j = pos - a - 1
            rows.append(o + pos - shift)
            logp.append(lsm[k, j, targets_all[o + pos - shift]] / LN2)
            p_up.append(np.exp(lsm[k, j, half:]).sum(axis=-1))
    rows = np.concatenate(rows)
    order = np.argsort(rows)
    return rows[order], np.concatenate(logp)[order], np.concatenate(p_up)[order]


def evaluate(out_dir, tokens: str, split: str = "val", stride: int = 32, device: str = "mps",
             recent_since: str = "2005-01-01") -> dict:
    if split != "val":
        raise SystemExit("M4b evaluates on validation only; the test split stays locked.")
    model, ckpt = load_model(out_dir, device)
    df = load_tokens(tokens)
    toks = df["token"].to_numpy(np.int64)
    data_dir = ROOT / "data" / ckpt["dataset"]
    target = ckpt.get("target", "")
    y_all = np.load(data_dir / f"all_y_{target}.npy").astype(np.int64) if target else None
    feats = None
    if ckpt["aux_cols"]:
        if (data_dir / "all_aux.npy").exists():
            feats = np.load(data_dir / "all_aux.npy")[:, ckpt["aux_cols"]]
        else:  # M4b datasets built before all_aux.npy existed
            f = standardise(compute_features(df), (df["split"] == "train").to_numpy())
            if "_fshuf" in ckpt["dataset"]:
                f = shuffle_features(df, f, int(ckpt["dataset"].rsplit("_fshuf", 1)[1]))
            feats = f[ckpt["aux_features"]].to_numpy(np.float32)
        assert len(feats) == len(df)

    rows, logp_model, p_up = score_split(model, toks, feats, df, split, ckpt["model_args"]["block_size"],
                                         stride, device, y_all=y_all)
    vocab = ckpt["model_args"]["vocab_size"]
    dates = df["date"].to_numpy()[rows]
    if y_all is None:
        tok, base_tok = toks[rows], df["token"].to_numpy()
    else:
        tok, base_tok = y_all[rows], y_all
        dates = dates.astype("datetime64[M]")  # overlapping targets: resample whole months
    is_tr = (df["split"] == "train").to_numpy() & (base_tok >= 0)
    train = df[is_tr].assign(token=base_tok[is_tr])
    out = {"split": split, "target": target or "next", "tokens_scored": int(len(rows)),
           "tokens_in_split": int((df["split"] == split).sum()), "dates": int(len(np.unique(dates))),
           "aux_features": ckpt["aux_features"], "ckpt_iter": int(ckpt["iter_num"])}
    for tag, base in [("", train["token"].to_numpy()),
                      ("_recent", train.loc[train["date"] >= pd.Timestamp(recent_since), "token"].to_numpy())]:
        logp_hist = histogram_logp(base, vocab)[tok]
        gain = logp_model - logp_hist
        lo, hi = cluster_bootstrap_ci(gain, dates)
        out[f"H0{tag}_bits"] = round(float(-logp_hist.mean()), 4)
        out[f"delta{tag}_bits"] = round(float(gain.mean()), 4)
        out[f"delta{tag}_ci95"] = [round(lo, 4), round(hi, 4)]
    # Δ on the rows where a stock has an input at all (from the unshuffled base set),
    # so inputs that cover only part of the universe are judged where they exist
    meta_path = data_dir / "meta.pkl"
    if meta_path.exists():
        with open(meta_path, "rb") as fh:
            meta = pickle.load(fh)
        base_dir = ROOT / "data" / meta.get("base", ckpt["dataset"])
        if (base_dir / "all_aux.npy").exists():
            with open(base_dir / "meta.pkl", "rb") as fh:
                base_cols = pickle.load(fh)["aux_features"]
            base_all = np.load(base_dir / "all_aux.npy", mmap_mode="r")
            logp_hist = histogram_logp(train["token"].to_numpy(), vocab)[tok]
            for flag in [c for c in ("has_iv", "has_earn", "has_est", "has_short") if c in base_cols]:
                m = np.asarray(base_all[rows, base_cols.index(flag)]) > 0.5
                gain = (logp_model - logp_hist)[m]
                lo, hi = cluster_bootstrap_ci(gain, dates[m])
                out[f"delta_{flag}_bits"] = round(float(gain.mean()), 4)
                out[f"delta_{flag}_ci95"] = [round(lo, 4), round(hi, 4)]
                out[f"tokens_{flag}"] = int(m.sum())
    np.savez_compressed(Path(out_dir) / f"{split}_scores.npz", row=rows, logp=logp_model.astype(np.float32))
    out["H_model_bits"] = round(float(-logp_model.mean()), 4)
    up = tok >= vocab // 2
    train_up = float((train["token"] >= vocab // 2).mean())
    out["sign_acc_model"] = round(float(((p_up > 0.5) == up).mean()), 4)
    out["sign_acc_majority"] = round(float((up == (train_up > 0.5)).mean()), 4)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out_dir", required=True)
    p.add_argument("--tokens", required=True)
    p.add_argument("--stride", type=int, default=32)
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    print(json.dumps(evaluate(a.out_dir, a.tokens, stride=a.stride, device=a.device), indent=2))


if __name__ == "__main__":
    main()

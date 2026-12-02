"""Does the model beat a memoryless baseline? (brief, research question 1)

    H0      cross-entropy of the TRAIN token histogram on the evaluation tokens
    H_theta model cross-entropy on the same tokens
    Delta   H0 - H_theta, in bits per token. Delta > 0 means the model learned
            something a histogram cannot.

Every evaluation token is scored exactly once. Its context is the previous
tokens of the same ticker, up to block_size of them, and may reach back into
an earlier split: the past is always fair game, only targets must be held out.

The confidence interval resamples whole dates, because tickers move together
on the same day and are far from independent.

Usage (from the repo root):
    uv run python src/evaluate.py --out_dir out/etf_v256 --tokens etf_v256

The test split is locked. It needs --unlock-test and is for the final run only.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import SERIES_KEYS, load_tokens
from model import GPT, GPTConfig

LN2 = float(np.log(2.0))


def load_model(out_dir, device):
    ckpt = torch.load(Path(out_dir) / "ckpt.pt", map_location=device)
    model = GPT(GPTConfig(**ckpt["model_args"]))
    state = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
    model.load_state_dict(state)
    model.eval().to(device)
    return model, ckpt


def histogram_logp(train_tokens: np.ndarray, vocab_size: int) -> np.ndarray:
    """log2-probabilities of the train histogram, with add-half smoothing."""
    counts = np.bincount(train_tokens, minlength=vocab_size) + 0.5
    return np.log2(counts / counts.sum())


def plan_windows(is_target: np.ndarray, block_size: int, stride: int):
    """Windows that score every target position of one series exactly once.

    Yields (a, b, lo): feed tokens[a:b] to the model, whose outputs predict
    tokens[a+1 : b+1]; keep the predictions for positions lo .. b (inclusive).
    Each scored position has at least block_size - stride tokens of context,
    unless the series itself starts later than that.
    """
    targets = np.flatnonzero(is_target)
    targets = targets[targets >= 1]  # position 0 has no context to predict from
    if len(targets) == 0:
        return
    lo, last = int(targets[0]), int(targets[-1])
    while lo <= last:
        hi = min(lo + stride - 1, last)       # last position scored by this window
        a = max(0, hi - block_size)           # inputs are tokens[a : hi]
        yield a, hi, lo
        lo = hi + 1


@torch.no_grad()
def score_split(model, df, split: str, block_size: int, stride: int, device, batch_size: int = 256):
    """Model log2-probability of every token in `split`. Returns a dict of arrays."""
    jobs = []  # (tokens array, a, hi, lo, row offset of the series in df)
    offset = 0
    for _, g in df.groupby(SERIES_KEYS, sort=False):
        toks = g["token"].to_numpy(dtype=np.int64)
        is_target = (g["split"] == split).to_numpy()
        for a, hi, lo in plan_windows(is_target, block_size, stride):
            jobs.append((toks, a, hi, lo, offset, is_target))
        offset += len(g)

    rows, logp, p_up = [], [], []
    half = model.config.vocab_size // 2
    jobs.sort(key=lambda j: j[2] - j[1])  # batch windows of equal length together
    i = 0
    while i < len(jobs):
        length = jobs[i][2] - jobs[i][1]
        batch = []
        while i < len(jobs) and len(batch) < batch_size and jobs[i][2] - jobs[i][1] == length:
            batch.append(jobs[i])
            i += 1
        x = torch.from_numpy(np.stack([t[a:hi] for t, a, hi, *_ in batch])).to(device)
        y = np.stack([t[a + 1:hi + 1] for t, a, hi, *_ in batch])
        # GPT.forward only returns the last position unless targets are given
        logits, _ = model(x, torch.from_numpy(y).to(device))
        lsm = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
        for k, (t, a, hi, lo, off, is_target) in enumerate(batch):
            pos = np.arange(lo, hi + 1)
            pos = pos[is_target[pos]]
            j = pos - a - 1  # index into this window's outputs
            rows.append(off + pos)
            logp.append(lsm[k, j, t[pos]] / LN2)
            p_up.append(np.exp(lsm[k, j, half:]).sum(axis=-1))

    rows = np.concatenate(rows)
    order = np.argsort(rows)
    return {"row": rows[order], "logp_model": np.concatenate(logp)[order],
            "p_up": np.concatenate(p_up)[order]}


def cluster_bootstrap_ci(values: np.ndarray, groups: np.ndarray, n_boot: int = 2000, seed: int = 0):
    """95% interval for mean(values), resampling whole groups (dates)."""
    _, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, weights=values)
    counts = np.bincount(inv)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    means = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate(out_dir, tokens: str, split: str = "val", stride: int = 32,
             device: str = "mps", unlock_test: bool = False,
             recent_since: str = "2005-01-01") -> dict:
    if split == "test" and not unlock_test:
        raise SystemExit("The test split is locked. Pass --unlock-test for the final run only.")
    if split == "train":
        raise SystemExit("Evaluate on val (or test at the very end), not train.")

    model, ckpt = load_model(out_dir, device)
    vocab, block = model.config.vocab_size, model.config.block_size
    df = load_tokens(tokens)

    scored = score_split(model, df, split, block, stride, device)
    ev = df.iloc[scored["row"]]
    tok = ev["token"].to_numpy()
    n_split = int((df["split"] == split).sum())

    logp_hist = histogram_logp(df.loc[df["split"] == "train", "token"].to_numpy(), vocab)[tok]
    gain = scored["logp_model"] - logp_hist  # per-token information gain, bits
    lo, hi = cluster_bootstrap_ci(gain, ev["date"].to_numpy())

    # A tougher baseline: the histogram of recent train data only. Old data has
    # many more unchanged closes (prices moved in 1/8 and 1/16 dollar steps
    # before 2001), so the all-train histogram is a poor fit to modern tokens.
    train = df[df["split"] == "train"]
    recent = train.loc[train["date"] >= recent_since, "token"].to_numpy()
    logp_recent = histogram_logp(recent, vocab)[tok]
    gain_recent = scored["logp_model"] - logp_recent
    lo_r, hi_r = cluster_bootstrap_ci(gain_recent, ev["date"].to_numpy())

    # Sign of the move: does the model's P(up) beat always guessing the train majority?
    up = tok >= vocab // 2
    train_up = float((df.loc[df["split"] == "train", "token"] >= vocab // 2).mean())
    return {
        "split": split,
        "tokens_scored": int(len(tok)),
        "tokens_in_split": n_split,
        "dates": int(ev["date"].nunique()),
        "H0_bits": round(float(-logp_hist.mean()), 4),
        "H_model_bits": round(float(-scored["logp_model"].mean()), 4),
        "delta_bits": round(float(gain.mean()), 4),
        "delta_ci95": [round(lo, 4), round(hi, 4)],
        "H0_recent_bits": round(float(-logp_recent.mean()), 4),
        "delta_recent_bits": round(float(gain_recent.mean()), 4),
        "delta_recent_ci95": [round(lo_r, 4), round(hi_r, 4)],
        "sign_acc_model": round(float(((scored["p_up"] > 0.5) == up).mean()), 4),
        "sign_acc_majority": round(float((up == (train_up > 0.5)).mean()), 4),
        "ckpt_iter": int(ckpt["iter_num"]),
        "ckpt_val_loss_bits": round(float(ckpt["best_val_loss"]) / LN2, 4),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out_dir", required=True, help="directory holding ckpt.pt")
    p.add_argument("--tokens", required=True, help="name of a table in data/tokens/")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--stride", type=int, default=32)
    p.add_argument("--device", default="mps")
    p.add_argument("--unlock-test", action="store_true")
    a = p.parse_args()
    print(json.dumps(evaluate(a.out_dir, a.tokens, a.split, a.stride, a.device, a.unlock_test), indent=2))


if __name__ == "__main__":
    main()

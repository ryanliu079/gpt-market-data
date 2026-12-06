"""M7: paired date-cluster intervals for the scaling steps and time gains (results/m7/scaling_pairs.json).

Gains are per row against each token table's own train histogram, so the
shuffled control (same rows and dates, tokens permuted within ticker and split)
pairs by row as in final_test.py.

    uv run python src/m7_scaling_pairs.py
"""
import sys, json, numpy as np
sys.path.insert(0, "src")  # run from the repo root
from dataset import load_tokens
from evaluate import cluster_bootstrap_ci
df = load_tokens("sp500_v256")
dates = df["date"].to_numpy()
def ld(run):
    s = np.load(f"out/{run}/val_scores.npz"); return s["row"], s["logp_model"] - s["logp_hist"]
runs = {"p012":"m7_p012","p082":"sp500_v256_s1337","p27":"m7_p27","p64":"m7_p64","p143":"m7_p143"}
shuf = {"p012":"m7_p012_shuf","p082":"sp500_v256_shuf0_s1337","p27":"m7_p27_shuf","p64":"m7_p64_shuf","p143":"m7_p143_shuf"}
L = {k: ld(v) for k, v in runs.items()}
S = {k: ld(v) for k, v in shuf.items()}
r0 = L["p082"][0]
for d in (L, S):
    for k,(r,_) in d.items(): assert np.array_equal(r, r0), k
dt = dates[r0]
out = {}
keys = list(runs)
for a, b in zip(keys, keys[1:]):
    d = L[b][1] - L[a][1]; lo, hi = cluster_bootstrap_ci(d, dt)
    out[f"{b}-{a}"] = [round(float(d.mean()),4), round(lo,4), round(hi,4)]
for a, b in [("p27","p143"), ("p27","p64")]:
    d = L[b][1] - L[a][1]; lo, hi = cluster_bootstrap_ci(d, dt)
    out[f"{b}-{a}"] = [round(float(d.mean()),4), round(lo,4), round(hi,4)]
for k in shuf:
    d = L[k][1] - S[k][1]; lo, hi = cluster_bootstrap_ci(d, dt)
    out[f"timegain_{k}"] = [round(float(d.mean()),4), round(lo,4), round(hi,4)]
for a, b in [("p082","p27"), ("p27","p64"), ("p27","p143")]:
    d = (L[b][1]-S[b][1]) - (L[a][1]-S[a][1]); lo, hi = cluster_bootstrap_ci(d, dt)
    out[f"timegain_{b}-{a}"] = [round(float(d.mean()),4), round(lo,4), round(hi,4)]
d = S["p64"][1] - S["p012"][1]; lo, hi = cluster_bootstrap_ci(d, dt); out["shuf_p64-p012"] = [round(float(d.mean()),4), round(lo,4), round(hi,4)]
# data sweep: d2 vs full
for k in ["d16","d8","d4","d2"]:
    r, lp = ld(f"m7_{k}"); assert np.array_equal(r, r0)
    L[k] = (r, lp)
d = L["p082"][1] - L["d2"][1]; lo, hi = cluster_bootstrap_ci(d, dt); out["full-d2"] = [round(float(d.mean()),4), round(lo,4), round(hi,4)]
d = L["d2"][1] - L["d4"][1]; lo, hi = cluster_bootstrap_ci(d, dt); out["d2-d4"] = [round(float(d.mean()),4), round(lo,4), round(hi,4)]
print(json.dumps(out, indent=1))
json.dump(out, open("results/m7/scaling_pairs.json","w"), indent=1)

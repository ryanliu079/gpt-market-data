"""Presentation figures for the M7b regime table and the M8 Chronos table.

Reads only saved results (no model is run):
    results/m7b/regime.json, results/m7b/combined.json      -> results/m7b/regime_summary.png
    results/m8/chronos.json, results/final_val/chronos.json -> results/m8/chronos_summary.png

    uv run python src/plot_summaries.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

# Same categorical order as the rest of the project's figures.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"
GREY, LIGHT, INK, INK2 = "#8c8c8c", "#cfcfcf", "#191919", "#666666"
FIFTHS = ["calmest", "2", "3", "4", "most\nturbulent"]

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": "#bdbdbd", "figure.dpi": 100})


def style(ax, grid_axis="both"):
    ax.grid(axis=grid_axis, alpha=0.25, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def calib_panel(ax, series):
    """Realised ÷ predicted variance by market-turbulence fifth; series = [(label, ratios, colour, ls, marker)]."""
    ax.axhspan(0.9, 1.1, color=AQUA, alpha=0.12, lw=0, label="well calibrated (0.9–1.1)")
    ax.axhline(1, color=INK2, lw=0.8, ls=":")
    for lab, r, c, ls, mk in series:
        hollow = ls == "--"
        ax.plot(range(1, 6), r, ls=ls, marker=mk, color=c, lw=2, ms=6, label=lab,
                mfc="white" if hollow else c, mec=c if hollow else "white", mew=1.4 if hollow else 0.8)
    ax.set_xticks(range(1, 6), FIFTHS)
    ax.set_xlim(0.7, 5.3)
    ax.set_xlabel("days grouped by market turbulence (fifths)")
    ax.set_ylabel("realised ÷ predicted variance\n(>1 = model under-predicts risk)")
    style(ax)


def regime_figure():
    reg = json.loads((RES / "m7b" / "regime.json").read_text())
    comb = json.loads((RES / "m7b" / "combined.json").read_text())
    turb_T = comb["m7b_turb_s1337"]["regime T"]          # leave-one-year-out, out of sample

    # (label, Δ, colour, hatch). m4b_none/m5_none and m4b_mkt duplicate rows already shown.
    bars = [
        ("Returns only (M4)", reg["sp500_v256_s1337"]["delta"], BLUE, None),
        ("+ market return", reg["m5_mkt_s1337"]["delta"], LIGHT, None),
        ("+ market, earnings", reg["m5_mkt_earn_s1337"]["delta"], LIGHT, None),
        ("+ market, implied vol", reg["m5_mkt_iv_s1337"]["delta"], LIGHT, None),
        ("+ market, implied vol, earnings (M5)", reg["m5_mkt_iv_earn_s1337"]["delta"], ORANGE, None),
        ("+ turbulence", reg["m7b_turb_s1337"]["delta"], YELLOW, None),
        ("+ turbulence, + regime T", turb_T["delta"], AQUA, None),
        ("+ market, turbulence", reg["m7b_mkt_turb_s1337"]["delta"], LIGHT, None),
        ("+ M5 inputs, turbulence", reg["m7b_s1_turb_s1337"]["delta"], MAGENTA, None),
        ("M5 inputs shuffled across dates", reg["m5_mkt_iv_earn_fshuf_s1337"]["delta"], "white", "////"),
        ("M5 + turbulence shuffled across dates", reg["m7b_s1_turb_fshuf_s1337"]["delta"], "white", "////"),
    ]
    lines = [
        ("Returns only (M4)", reg["sp500_v256_s1337"], BLUE, "-", "o"),
        ("+ M5 inputs", reg["m5_mkt_iv_earn_s1337"], ORANGE, "-", "s"),
        ("+ turbulence, + regime T", turb_T, AQUA, "-", "D"),
        ("+ turbulence", reg["m7b_turb_s1337"], YELLOW, "-", "^"),
        ("+ M5 inputs, turbulence", reg["m7b_s1_turb_s1337"], MAGENTA, "-", "v"),
    ]

    fig = plt.figure(figsize=(16.5, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.1, 0.75], wspace=0.62)
    ax = [fig.add_subplot(gs[i]) for i in range(3)]

    # A: Δ by inputs
    a = ax[0]
    m4 = bars[0][1]
    for i, (lab, d, c, h) in enumerate(bars):
        y = len(bars) - 1 - i
        a.barh(y, d, color=c, height=0.66, hatch=h, edgecolor=GREY if h else "white", lw=0.8 if h else 0)
        a.text(d + 0.0012, y, f"{d:.3f}", va="center", fontsize=8, color=INK)
    a.axvline(m4, color=BLUE, lw=1, ls="--")
    a.text(m4 + 0.0006, len(bars) - 0.45, "M4 level", color=BLUE, fontsize=7.5, ha="left")
    a.set_yticks(range(len(bars)), [b[0] for b in reversed(bars)])
    a.set_xlim(0.07, 0.132)
    a.set_xlabel("Δ, bits per return better than the train histogram")
    a.set_title("A. Gain from each set of inputs")
    style(a, "x")

    # B: calibration across regimes
    calib_panel(ax[1], [(l, r["ratio_by_fifth"], c, ls, mk) for l, r, c, ls, mk in lines])
    ax[1].set_ylim(0.78, 1.48)
    ax[1].set_title("B. Risk calibration, calm → turbulent markets")
    ax[1].legend(loc="upper left", fontsize=7.5, frameon=False)

    # C: Covid crash
    a = ax[2]
    cov = [(l, r["ratio_covid"], c) for l, r, c, *_ in lines]
    for i, (lab, v, c) in enumerate(cov):
        y = len(cov) - 1 - i
        a.barh(y, v, color=c, height=0.62)
        a.text(v + 0.02, y, f"{v:.2f}", va="center", fontsize=8, color=INK)
    a.axvline(1, color=INK2, lw=0.8, ls=":")
    a.axvspan(0.9, 1.1, color=AQUA, alpha=0.09, lw=0)
    a.set_yticks(range(len(cov)), [c[0] for c in reversed(cov)])
    a.set_xlim(0, 1.85)
    a.set_xlabel("realised ÷ predicted variance")
    a.set_title("C. Covid crash, Feb–May 2020")
    style(a, "x")

    fig.suptitle("M7b: feeding the GPT market-wide inputs fixes most of its under-reaction in turbulent markets",
                 x=0.06, ha="left", fontsize=12, fontweight="bold", y=1.0)
    fig.text(0.06, 0.935,
             "Validation 2019–21, seed 1337. Shuffling the inputs across dates removes the whole gain, so it comes from real "
             "information. Regime T is fitted leaving one year out. Every model still under-predicts the Covid crash.",
             fontsize=8.5, color=INK2)
    out = RES / "m7b" / "regime_summary.png"
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def chronos_figure():
    ch = json.loads((RES / "m8" / "chronos.json").read_text())
    fv = json.loads((RES / "final_val" / "chronos.json").read_text())   # same 50,000 rows (seed 0)
    gpt27 = fv["GPT, returns only, 2.7M (M7 scaling)"]
    assert abs(fv["GPT M4, returns only (0.82M)"]["delta"] - ch["GPT, returns only (M4)"]["delta"]) < 1e-9
    size = {"tiny": 8.4, "mini": 20.5, "small": 46.2}   # millions of parameters, counted from the checkpoints

    def ci(r):
        return r.get("delta_ci95") or [r["delta"], *r["vs_hist"][1:]]

    rows = [  # (label, result, colour, filled)
        ("histogram (train)", ch["histogram"], GREY, True),
        ("Chronos-tiny, raw returns", ch["Chronos-tiny, input raw returns"], ORANGE, False),
        ("Chronos-mini, raw returns", ch["Chronos-mini, input raw returns"], ORANGE, False),
        ("Chronos-small, raw returns", ch["Chronos-small, input raw returns"], ORANGE, False),
        ("Chronos-tiny, z", ch["Chronos-tiny, input z"], ORANGE, True),
        ("Chronos-mini, z", ch["Chronos-mini, input z"], ORANGE, True),
        ("Chronos-small, z", ch["Chronos-small, input z"], ORANGE, True),
        ("GARCH-t", ch["GARCH-t"], VIOLET, True),
        ("GJR-GARCH-t", ch["GJR-GARCH-t"], MAGENTA, True),
        ("GPT M4, returns only (0.82M)", ch["GPT, returns only (M4)"], BLUE, True),
        ("GPT, returns only (2.7M)", gpt27, BLUE, True),
    ]

    fig = plt.figure(figsize=(15, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1, 1], wspace=0.4)
    ax = [fig.add_subplot(gs[i]) for i in range(3)]

    # A: ranking with intervals
    a = ax[0]
    for y, (lab, r, c, filled) in enumerate(rows):
        d, lo, hi = ci(r)
        a.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="o", ms=7, color=c, mfc=c if filled else "white",
                   mec=c, mew=1.6, capsize=3, lw=1.4)
        a.text(hi + 0.003, y, f"{d:.3f}", va="center", fontsize=8, color=INK)
    a.axvline(0, color=INK2, lw=0.8, ls=":")
    a.set_yticks(range(len(rows)), [r[0] for r in rows])
    a.set_xlim(-0.03, 0.125)
    a.set_xlabel("Δ, bits per return better than the train histogram [95%]")
    a.set_title("A. Zero-shot Chronos vs the GPT and GARCH")
    style(a, "x")

    # B: size
    a = ax[1]
    for inp, filled, ls, lab in [("z", True, "-", "Chronos, input z"), ("raw returns", False, "--", "Chronos, input raw returns")]:
        xs = [size[s] for s in size]
        ys = [ch[f"Chronos-{s}, input {inp}"]["delta"] for s in size]
        a.plot(xs, ys, ls=ls, marker="o", color=ORANGE, mfc=ORANGE if filled else "white", mew=1.6, lw=2, ms=7, label=lab)
        for s, x, y in zip(size, xs, ys):
            a.annotate(s, (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5, color=INK2)
    gx, gy = [0.82, 2.7], [ch["GPT, returns only (M4)"]["delta"], gpt27["delta"]]
    a.plot(gx, gy, "-o", color=BLUE, lw=2, ms=7, label="our GPT, returns only")
    for x, y in zip(gx, gy):
        a.annotate(f"{x:g}M", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5, color=INK2)
    a.axhline(ch["GARCH-t"]["delta"], color=VIOLET, lw=1.4, ls="-.", label="GARCH-t (3 parameters per stock)")
    a.axhline(0, color=INK2, lw=0.8, ls=":")
    a.set_xscale("log")
    a.set_xticks([1, 3, 10, 30], ["1M", "3M", "10M", "30M"])
    a.set_xlim(0.5, 80)
    a.set_ylim(-0.01, 0.11)
    a.set_xlabel("parameters (log scale)")
    a.set_ylabel("Δ, bits per return")
    a.set_title("B. Bigger Chronos helps a little, still behind")
    a.legend(loc="upper right", bbox_to_anchor=(1, 0.82), fontsize=7.5, frameon=False)
    style(a)

    # C: calibration
    calib_panel(ax[2], [
        ("histogram (train)", ch["histogram"]["ratio_by_fifth"], GREY, "-", "o"),
        ("GARCH-t", ch["GARCH-t"]["ratio_by_fifth"], VIOLET, "-", "^"),
        ("GPT M4 (0.82M)", ch["GPT, returns only (M4)"]["ratio_by_fifth"], BLUE, "-", "o"),
        ("Chronos-small, z", ch["Chronos-small, input z"]["ratio_by_fifth"], ORANGE, "-", "s"),
        ("Chronos-small, raw returns", ch["Chronos-small, input raw returns"]["ratio_by_fifth"], ORANGE, "--", "s"),
    ])
    ax[2].set_ylim(0.65, 1.55)
    ax[2].set_title("C. Risk calibration, calm → turbulent markets")
    ax[2].legend(loc="upper left", fontsize=7.5, frameon=False)

    fig.suptitle("M8: a pretrained forecasting model (Chronos, zero-shot) is well behind the GPT and GARCH-t",
                 x=0.06, ha="left", fontsize=12, fontweight="bold", y=1.0)
    fig.text(0.06, 0.935,
             "Validation 2019–21, 50,000 sampled rows (seed 0); intervals resample dates. Chronos fed the volatility-scaled "
             "series z beats feeding it raw returns, and z lets it follow regimes more evenly (C), but it loses on Δ.",
             fontsize=8.5, color=INK2)
    out = RES / "m8" / "chronos_summary.png"
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


if __name__ == "__main__":
    for f in (regime_figure(), chronos_figure()):
        print(f.relative_to(ROOT))

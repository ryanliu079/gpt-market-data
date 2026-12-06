# Results so far (M0–M7)

Last updated 2026-12-06. All numbers are from the validation period (2019–21).
The test period (2022 onward) has not been touched.

## The headline

A 0.82M-parameter GPT trained on tokenised daily returns of S&P 500 stocks
predicts tomorrow's token **0.036 bits better when it is trained on returns in
their real order than when the same returns are shuffled in time**. The model
learns something from the sequence. It does not learn the direction of the move.

| | Bits per token |
|---|---|
| Histogram baseline H₀ (no memory) | 7.047 |
| Model trained on shuffled returns | 6.996 |
| Model trained on real returns | 6.960 |
| **Gain from time ordering** | **0.036** |

## What we built

| Milestone | What it produced |
|---|---|
| M0 | nanoGPT running on the laptop (MPS). Shakespeare smoke test: validation loss 4.19 → 1.65 in 3 minutes. |
| M1 | `fetch_lseg.py`. 12 ETFs, daily closes from 2005, checked for gaps, duplicates and split jumps. |
| M2 | `tokenise.py`. Log return → divide by past-only EWMA volatility → clip to ±4 → 256 bins. 25 tests, including look-ahead tests that fail when a leak is injected on purpose. |
| M3 | `dataset.py`, `evaluate.py`, `run_experiment.py`. Windows never cross tickers, every validation token is scored once, every run is logged. Checked on ETFs with a shuffled control (Δ ≈ 0) and a synthetic series with known structure (recovered 0.041 of a possible 0.068 bits). |
| M4 | S&P 500 past and present: 1,278 names, daily closes from 1981, 8.22M tokens. Three seeds each of the real run and the shuffled control. |

The only changes to nanoGPT's own code are the batch sampler and a seed option
in `train.py`. The model is unmodified.

## M4 in detail

**Data.** Every stock that has been in the S&P 500 since 1995 (the earliest
constituent record LSEG has), with its full price history back to 1981.
Train ≤ 2018: 6.83M tokens. Validation 2019–21: 0.54M. Test 2022+: 0.85M.

**Model.** 4 layers, 4 heads, 128-dimensional embeddings, context of 256 days.
3,000 steps at batch size 128, about 10 minutes per run.

**Runs.** 540,004 validation tokens over 757 dates. The interval is 95%, from
resampling whole dates, because stocks move together on the same day.

| Run | Seed | Model loss | Δ vs H₀ | 95% interval |
|---|---|---|---|---|
| Real | 1337 | 6.9592 | +0.0876 | 0.0831 to 0.0923 |
| Real | 1 | 6.9595 | +0.0874 | 0.0826 to 0.0923 |
| Real | 2 | 6.9622 | +0.0847 | 0.0805 to 0.0888 |
| Shuffled | 1337 | 6.9960 | +0.0509 | 0.0499 to 0.0518 |
| Shuffled | 1 | 6.9960 | +0.0508 | 0.0499 to 0.0517 |
| Shuffled | 2 | 6.9964 | +0.0505 | 0.0495 to 0.0514 |

Mean model loss is 6.9603 for real and 6.9961 for shuffled. The spread across
seeds is 0.0017 and 0.0002, so the 0.036 gap is about 20 times the seed noise.

**Direction.** The model's "up or down" call is right 53.0–53.1% of the time.
Always guessing the majority direction scores 53.2%.

## How I read it

**1. The model learned real temporal structure, and it is small.**
0.036 bits out of 7 is half a percent. Put another way, the model's uncertainty
about tomorrow's bin shrinks by about 2.5% (2^0.036 ≈ 1.025). That is the size
the brief expected: daily returns are close to unpredictable, and a result much
larger than this would have been a reason to suspect a leak.

**2. What it learned is almost certainly about the size of moves, not their sign.**
This is an inference, not something measured yet. The evidence is indirect:
the model has no skill on direction, yet it beats the control, so the gain must
come from the shape of the predicted distribution. The obvious candidate is
volatility clustering that the tokeniser's own volatility scaling did not remove.
The scaler is a simple EWMA with one fixed decay; a transformer with a year of
context can do better than that. M7 (calibration and attention) is where this
gets tested directly, for example by checking that the predicted spread widens
after large recent moves.

**3. The shuffled control learned something too, and that is interesting in itself.**
A model that never saw returns in their real order still beats the histogram by
0.051 bits. It can only be doing this by reading the context as a bag of
samples: this stock has many unchanged closes, or unusually wide moves, so
predict accordingly. That is in-context learning of a distribution, with no
gradient update, in a model with under a million parameters. It is a good
example for the talk.

**4. The plain Δ from the brief overstates the result, and the control is what fixes it.**
Against the histogram alone the model gains 0.087 bits, but more than half of
that is not about time at all. Reporting 0.087 as "what the model learned from
market dynamics" would have been wrong. The honest number is 0.036.

**5. Old data has a different texture.**
Before 2001 US prices moved in steps of 1/8 and 1/16 of a dollar. In 1981–96,
14% of closes are unchanged from the day before; in the validation years it is
0.6%. So a histogram of all training data is a poor description of modern
tokens, which makes H₀ easier to beat. Against a histogram of 2005–18 training
data only, the real runs gain 0.028 to 0.031 bits. (That baseline cannot be used
for the shuffled runs, because shuffling mixes the training years together.)

## Extra inputs (M4b and M5)

Each extra input enters the GPT as a small vector added to the day's token
embedding, starting at zero. Every input on day *t* uses only data known at the
close of *t*, and each has tests that fail if a later value leaks in. A linear
model (a softmax over the 256 bins with linear logits) gets the same inputs and
is scored the same way. Gains below are against the returns-only model with
the same seed, mean of 3 seeds.

**Tomorrow's token (M4b, M5 stage 1).**

| Inputs added | GPT gain (bits) | Linear gain |
|---|---|---|
| Market return | +0.012 | +0.000 |
| + implied volatility | +0.028 | +0.023 |
| + earnings timing | +0.019 | +0.008 |
| + both | **+0.032** | +0.026 |
| + both, shuffled in time (control) | +0.0005 | +0.002 |
| 12-1 momentum | −0.002 | |

**Next month's return (M5 stage 2).** Target: the 21-day return scaled by the
same volatility forecast and binned the same way. Intervals resample whole
months, because neighbouring 21-day windows overlap.

| Inputs | GPT gain | Linear gain [95%] |
|---|---|---|
| Stage 1 set (market, implied volatility, earnings timing) | +0.036 | +0.032 [+0.007, +0.051] |
| + estimate revisions, earnings surprise, short interest | +0.003 (seed range −0.006 to +0.010) | +0.002 [−0.001, +0.005] |
| + fundamentals (revenue growth, return on assets) | | +0.000 |

**6. Inputs that predict the size of the move help; inputs known for predicting
its direction do not show up.** Implied volatility is the market's own forecast
of how wide the next move will be, and it carries almost all the gain on both
targets. Sign accuracy never moves: 53% for tomorrow, 59.7% for next month,
exactly what always guessing "up" scores. This was the expectation going in.

**7. The slow signals were a fair test and came out null at this resolution.**
Revisions, surprises and short interest are documented to predict a stock's
return relative to other stocks over the following months. Against the raw
monthly return, which is mostly the market's move, they added nothing. Against
a market-relative target, only short interest cleared zero (+0.0026 bits,
interval +0.0005 to +0.0056, one of five inputs tested), and its gain is spread
again: days to cover tracks how large the stock's relative move will be, not
its sign. In the GPT it did not survive: adding it changed Δ by −0.001 (seed
range −0.004 to +0.001). The direction effects are visible in the raw data but tiny: on train,
stocks in the top fifth of 63-day revisions beat the bottom fifth by about 0.05
standard deviations of the monthly relative move, and on validation by about
zero. A mean shift that small is worth well under 0.001 bits, so a bits-per-token
measure cannot see effects of the size the literature reports.

**8. The transformer's edge is in reading returns, not in weighing inputs.**
It beats the linear model by 0.03–0.04 bits in every arm, but extra inputs add
about the same amount to both. On the monthly target the GPT gets 0.034 bits
from returns alone where the linear model gets 0.007: 256 days of context tell
it the stock's volatility regime.

## Tokeniser sweep (M6)

Five tokenisers, each changing one thing from M4 (256 equal-width bins, clip ±4):
64 or 1,024 bins, quantile bins (edges fitted on train), clip ±3 or ±6. Same
model, 3 seeds each, plus a shuffled-in-time control for each. Bits per token
are not comparable across bin counts, so the common unit is bits per return:
the model's probability for the bin divided by the bin's width, a density in
volatility-scaled units. It is scored on the same 528,186 validation returns for
every tokeniser (all except unchanged closes and the 2% beyond ±2.98).

| Tokeniser | Δ vs own histogram | Time gain | Bits per return (lower is better) |
|---|---|---|---|
| 64 bins | 0.054 | +0.035 | 1.903 |
| **256 bins, ±4 (M4)** | **0.087** | **+0.037** | **1.906** |
| 1,024 bins | 0.114 | +0.040 | 1.908 |
| 256 quantile bins | 0.095 | +0.037 | 1.906 |
| clip ±3 | 0.092 | +0.035 | 1.908 |
| clip ±6 | 0.078 | +0.039 | 1.904 |

**9. Δ depends on the tokeniser far more than the model does.** Going from 64
to 1,024 bins doubles Δ, from 0.054 to 0.114 bits, yet the model of returns is
the same to within 0.005 bits per return. Most of the rise comes from the
baseline: a histogram with 1,024 bins, fitted on 1981–2018, is a worse
description of 2019–21 returns. A Δ means nothing without its tokeniser.

**10. What the model learns from time order does not depend on the tokeniser.**
The gain over the shuffled control is 0.035–0.040 bits for every variant, with
overlapping intervals. The control is what changes: reading the context as a
bag of samples is worth 0.018 bits at 64 bins and 0.072 at 1,024, because finer
bins expose more of each stock's histogram texture.

**11. The M4 tokeniser stays.** No variant beats it by more than seed noise
(0.001–0.002 bits per return per run). Coarser bins and a wider clip are a
shade better, a narrower clip and 1,024 bins a shade worse, and quantile bins
make no difference.

## Scaling (M7)

Five model sizes on the full data, each with a shuffled-in-time control, and
the 0.82M model on 1/16 to 1/2 of the tickers. Same recipe as M4, seed 1337.

| Model | Validation loss (bits) | Δ vs histogram | Time gain [95%] |
|---|---|---|---|
| 0.12M | 6.975 | 0.072 | +0.022 [0.018, 0.026] |
| 0.82M (M4) | 6.959 | 0.088 | +0.037 [0.032, 0.042] |
| **2.7M** | **6.954** | **0.093** | **+0.044 [0.038, 0.050]** |
| 6.4M | 6.952 | 0.094 | +0.043 [0.036, 0.050] |
| 14.3M | 6.952 | 0.095 | (control not run yet) |

**12. Bigger models help up to about 3M parameters, then stop.** Going from
0.12M to 0.82M gains 0.016 bits and from 0.82M to 2.7M another 0.006, both
clearly above zero. Beyond 2.7M no step is distinguishable from zero: 14.3M is
0.002 [−0.001, +0.004] bits better than 2.7M.

**13. Everything a bigger model adds comes from the order of returns.** The
shuffled controls score Δ ≈ 0.050 at every size, so the size gain is all time
gain: 0.022 → 0.037 → 0.044 bits, then flat.

**14. More data of the same kind would not help.** The 0.82M model trained on
half the tickers matches the full set to four decimals. Together with the flat
size curve, this suggests daily returns alone hold about 0.095 bits per token
of predictable structure for a model like this, and the 2.7M model already
takes nearly all of it. The 2.7M model is the size proposed for the final test.

## Fixing the under-reaction in turbulent markets (M7b)

The M4 model's predicted spread is flat across market regimes while realised
variance moves by a factor of 1.7: it over-predicts in calm markets and
under-predicts in turbulent ones (realised ÷ predicted variance 0.83 in the
calmest fifth of days, 1.41 in the most turbulent). It sees one stock's
history only, so it cannot know the whole market is in turmoil.

| Fix | Δ | Realised ÷ predicted, calm → turbulent |
|---|---|---|
| none (M4) | 0.088 | 0.83 → 1.41 |
| temperature rising with past market turbulence (2 parameters, post hoc) | 0.095 | 0.98 → 1.15 |
| market-turbulence input, retrained | 0.103 | 0.99 → 1.21 |
| turbulence input + post-hoc temperature | 0.103 | 1.02 → 1.10 |
| M5 inputs (market return, implied vol, earnings) + turbulence | **0.123** | 1.04 → 1.18 |

**15. The model needs to be told the market regime; it does not find it from
one stock's history, and size does not help.** A turbulence input (the
cross-sectional mean z² over the last 5 and 21 days) adds 0.015 bits and
fixes the calm end. The 2.7M model needs the same post-hoc correction as the
0.82M one. With the inputs shuffled across dates, every gain disappears.

**16. The best model's tail risk is now calibrated.** For M5 inputs +
turbulence, in the tenth of days where it gives the highest P(|z| > 3), it
predicts 7.1% and 6.9% happen (M4: 2.6% predicted, 3.2% realised).

**17. The Covid crash is still under-predicted by every fix** (realised ÷
predicted 1.35–1.54 in Feb–May 2020). Once a model sees market inputs, the
post-hoc temperature only helps when 2020 is in its fit, so it no longer pays
out of sample.

## What this does not show

- **Nothing about the test period.** Everything here is validation. Model and
  tokeniser choices will keep being made on validation, and the test set is
  evaluated once at the end.
- **Nothing about trading.** A 0.036-bit improvement in predicting volatility-
  scaled bins says nothing about profit, and the direction result says there is
  no edge on sign.
- **One validation period, and an unusual one.** 2019–21 contains the March 2020
  crash, when volatility clustering was extreme. The gain may be smaller in
  calmer years.
- **One seed per size in the scaling sweep.** Seed noise at 0.82M is
  0.001–0.002 bits, the same order as the steps beyond 2.7M.
- **One shuffle.** The control used three training seeds but a single shuffled
  copy of the data.
- **Implied volatility and short interest exist only for stocks still listed
  today** (from 2006 and 2000). Their gains are measured on a universe with
  survivorship in it.
- **Earnings timing uses past report dates only.** LSEG has no historical
  scheduled dates. A ceiling using actual dates adds another 0.011 bits on the
  daily target.
- **No interval on the gap itself.** The 0.036 is a difference of two means; I
  compared it with seed noise and with each run's own interval, but did not
  compute a joint interval.

## Known data caveats

- **Survivorship in the early years.** 1981–94 contains only stocks that were
  in the index at the end of 1994 or joined later.
- **Missing names.** 11 delisted names returned no price data from LSEG and 4
  were too short to tokenise.
- **Extreme moves.** 143 one-day moves beyond ±0.7 in log terms (111 down).
  Large falls fit bankruptcies. Some of the 32 rises may be corporate actions
  that LSEG did not adjust for. All are clipped to ±4σ, but they distort the
  volatility estimate for the weeks that follow.
- **Unchanged closes** all fall in one bin (128), which will show as a spike in
  calibration plots.

## Where to find things

- Every run, including the ETF and control runs: `results/runs.jsonl`
- Per-run training log and loss curve: `results/runs/<name>/`
- Token histogram for the ETF set: `results/tokeniser/etf_v256_hist.png`
- M6 per-run metrics and tables: `results/m6/`
- M7 scaling, calibration, generation, attention and ablation: `results/m7/`
- Milestones and status, with every M4b, M5 and M6 table: `plan.md`

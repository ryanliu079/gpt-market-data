<<<<<<< HEAD
# Results so far (M0–M5, M7 direction probes)
=======
# Results so far (M0–M6)
>>>>>>> origin/main

Last updated 2026-12-05. All numbers are from the validation period (2019–21).
The test period (2022 onward) has not been touched.

## The headline

A 0.82M-parameter GPT trained on tokenised daily returns of S&P 500 stocks
predicts tomorrow's token **0.032 bits better when it is trained on returns in
their real order than when the same returns are shuffled in time** (95%
interval 0.028 to 0.036, both models scored on the same real validation
tokens). The gain holds in each validation year, including the calm 2019. The model
learns something from the sequence. It cannot call the direction of the move
(sign accuracy equals always guessing "up"), though its forecasts do carry a
weak short-term reversal that it learned unprompted (point 9).

| | Bits per token |
|---|---|
| Histogram baseline H₀ (no memory) | 7.047 |
| Model trained on shuffled returns, scored on real tokens | 6.992 |
| Model trained on real returns | 6.960 |
| **Gain from time ordering** | **0.032** |

The M4 runs first scored the shuffled model on the shuffled validation tokens
(6.996, a gap of 0.036). Scored on the real tokens, the same rows as the real
model, it does slightly better, because real recent context tells it a little
more. The paired number, 0.032, is the one to quote; the table below keeps the
original per-run scores.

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
seeds is 0.0017 and 0.0002, so the gap is about 20 times the seed noise. (That
gap is 0.036 with the shuffled model scored on shuffled tokens; paired on the
real tokens it is 0.032, see the headline and "By year" below.)

**Direction.** The model's "up or down" call is right 53.0–53.1% of the time.
Always guessing the majority direction scores 53.2%.

## How I read it

**1. The model learned real temporal structure, and it is small.**
0.032 bits out of 7 is under half a percent. Put another way, the model's
uncertainty about tomorrow's bin shrinks by about 2% (2^0.032 ≈ 1.022). That is the size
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

**3. The shuffled control learned something too, but it is the era, not the stock.**
A model that never saw returns in their real order still beats the histogram by
0.051 bits. It reads the context as a bag of samples, and what the bag mostly
tells it is which era it is in: the all-train histogram includes 1981–96, when
14% of closes were unchanged, against 0.6% in validation (point 5). A histogram
of 2005–18 train tokens alone, the same for every stock, gains 0.057 bits, a
little more than the shuffled model. Giving each stock its own histogram of its
previous 256 tokens adds only 0.0004 bits more: 256 samples spread over 256
bins say almost nothing about one stock beyond the shared histogram. So this is
in-context learning of a distribution, with no gradient update, but of the
market's era rather than of each stock's character.

**4. The plain Δ from the brief overstates the result, and the control is what fixes it.**
Against the histogram alone the model gains 0.087 bits, but more than half of
that is not about time at all. Reporting 0.087 as "what the model learned from
market dynamics" would have been wrong. The honest number is 0.032.

## By year: is it just the 2020 crash?

Validation split into its three years; mean of 3 seeds, bits per token; time
gain is real minus shuffled model on the same real tokens, 95% interval from
resampling dates.

| | 2019 (calm) | 2020 (crash) | 2021 (rally) | All |
|---|---|---|---|---|
| **Time gain** | **0.034** [0.030, 0.038] | **0.038** [0.029, 0.048] | **0.023** [0.018, 0.028] | 0.032 [0.028, 0.036] |
| Real model vs 2005+ histogram | 0.034 | 0.035 | 0.020 | 0.030 |
| Shuffled model vs 2005+ histogram | 0.000 | −0.003 | −0.003 | −0.002 |
| Gain from adding market return (M4b) | 0.009 [0.005, 0.013] | 0.027 [0.013, 0.044] | 0.003 [−0.002, 0.007] | 0.013 |
| Sign accuracy, real model vs always "up" | 54.4% vs 54.9% | 52.1% vs 51.9% | 52.6% vs 52.8% | 53.1% vs 53.2% |
| Reversal IC, model's predicted mean | 0.022 (t 2.7) | 0.018 (t 1.7) | 0.003 (t 0.3) | 0.014 |
| Reversal IC, minus yesterday's return | 0.012 | 0.014 | 0.027 (t 2.2) | 0.018 |

- **The headline is not a crash artefact.** The calm year 2019 gains as much
  as 2020; 2021 gains less, but its interval is well clear of zero.
- **Market return is mostly a crisis input.** Its gain is three times larger in
  2020 than in 2019 and not measurable in 2021, so the pooled M4b figure leans
  on 2020.
- **The learned reversal is not stable across years.** The model's lean
  against recent moves works in 2019–20 but not in 2021, the year plain
  reversal was strongest (point 9).
- **The shuffled model adds nothing beyond the 2005+ histogram in any year**
  (point 3).

Script: `src/per_year.py`.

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

<<<<<<< HEAD
## Direction: the model learned reversal unprompted (M7 probe)

Bits per token cannot see direction: a forecast whose ranking of stocks
correlates ρ with the outcome gains only about ρ²/(2 ln 2) bits, roughly 0.0003
at ρ = 0.02. So `src/probe_reversal.py` measures it directly, as the rank
correlation across stocks on each date between a forecast and tomorrow's move
(IC), on validation.

| Forecast (mean of 3 seeds) | IC with tomorrow's move |
|---|---|
| Minus yesterday's return (plain short-term reversal) | 0.017 (95% 0.005 to 0.030) |
| GPT's predicted mean, returns only | 0.014 |
| GPT's predicted mean, + market return | 0.017 |
| Linear probe on the GPT's last hidden state | 0.022 |
| GPT trained on shuffled returns, predicted mean | 0.007 |

**9. Trained only to predict the next token, the model picked up short-term
reversal by itself.** Its predicted mean leans against the past week's move
(correlation +0.54 with minus the 5-day return) and ranks stocks about as well
as the plain reversal signal. The model trained on shuffled returns has no such
lean, so it comes from the order of returns. A linear probe reads more
direction from the hidden state than the output head uses (0.022 against
0.014, paired t 2.1): the loss gives the head almost no reason to pass it on.
It is not stable across years either: the model's lean works in 2019 and
2020 (IC 0.022, 0.018) but not in 2021 (0.003), when plain reversal was at
its strongest (0.027). None of this moves sign accuracy, and part of a one-day reversal in closing
prices is bid-ask bounce, so it says nothing about trading. Details in
`plan.md` under M7.

**10. Scored by ranking, some M5 inputs do carry direction.** M5 judged every
input in bits and found only spread. `src/score_ic_m5.py` re-scores the same
checkpoints and inputs by IC.

| Next-day forecast (GPT, mean of 3 seeds) | IC |
|---|---|
| Returns only | 0.014 |
| + market, implied volatility | 0.024 (+0.010, t 2.7) |
| + market, earnings timing | 0.018 (+0.004, t 1.9) |

Implied volatility is the best direction input so far. On their own, estimate
revisions, return on assets and revenue growth each have an IC of about 0.01
with tomorrow's move, in train and in validation. But adding the slow inputs to
the GPT on the one-month target changed its IC by −0.001: the information is
there and cross-entropy gave the model no reason to use it. One warning: the
one-month ICs are contaminated by survivorship (inputs that exist only for
stocks still listed today tell the model who survived; the shuffled arm scores
highest), so only the next-day numbers should be trusted. A sector-relative
version of reversal was also tested and is no better than plain reversal.
=======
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
>>>>>>> origin/main

## What this does not show

- **Nothing about the test period.** Everything here is validation. Model and
  tokeniser choices will keep being made on validation, and the test set is
  evaluated once at the end.
- **Nothing about trading.** A 0.032-bit improvement in predicting volatility-
  scaled bins says nothing about profit, and the direction result says there is
  no edge on sign.
- **One validation period.** 2019–21 contains the March 2020 crash. Split by
  year the time gain holds in calm 2019 too (0.034), but input gains such as
  market return depend on the regime ("By year" above). A second, earlier
  validation fold would test the input results; it has not been run.
- **One model size, not fully trained.** Validation loss was still falling
  slowly at step 3,000. The scaling sweep will show how the gain changes with
  parameters and data.
- **One shuffle.** The control used three training seeds but a single shuffled
  copy of the data.
- **Implied volatility and short interest exist only for stocks still listed
  today** (from 2006 and 2000). Their gains are measured on a universe with
  survivorship in it.
- **Earnings timing uses past report dates only.** LSEG has no historical
  scheduled dates. A ceiling using actual dates adds another 0.011 bits on the
  daily target.
- **The gap's interval is from one validation set.** The paired time gain
  (0.032, interval 0.028 to 0.036) resamples dates; it does not cover a
  different period or a different shuffle.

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
- Milestones and status, with every M4b, M5 and M6 table: `plan.md`

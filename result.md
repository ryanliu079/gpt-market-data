# Results so far (M0–M4)

Last updated 2026-12-02. All numbers are from the validation period (2019–21).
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
- **One model size, not fully trained.** Validation loss was still falling
  slowly at step 3,000. The scaling sweep will show how the gain changes with
  parameters and data.
- **One shuffle.** The control used three training seeds but a single shuffled
  copy of the data.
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
- Milestones and status: `plan.md`

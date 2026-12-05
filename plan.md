# Plan: a GPT trained on market data

Milestones for the project described in [PROJECT_BRIEF.md](PROJECT_BRIEF.md).
Each milestone has a pass/fail test. Status last updated 2026-12-05.

## Status

| # | Milestone | When | Status |
|---|---|---|---|
| M0 | Repo and toolchain | Days 1–2 | Done, except the data-licence check |
| M1 | ETF data in hand | Week 1 | Done |
| M2 | Tokeniser is correct | Week 2 | Done |
| M3 | End-to-end pipeline on ETFs | Week 2 | Done |
| M4 | Full universe and headline result | Week 3 | Done |
| M4b | Market inputs (side quest of M4) | With M4 | Done |
| M5 | Combining signals and their weights | After M4 | Stages 1–2 done |
<<<<<<< HEAD
| M6 | Tokeniser sweep: bins, quantiles, clipping | Week 4 | Running |
| M7 | Scaling, calibration, generation, attention | Week 5 | Reversal probe and M5 IC re-score done |
=======
| M6 | Tokeniser sweep: bins, quantiles, clipping | Week 4 | Done |
| M7 | Scaling, calibration, generation, attention | Week 5 | |
>>>>>>> origin/main
| M8 | Final numbers and write-up | Week 6 | |
| M9 | Path B (optional) | If time | |

## Additions to the brief

- **Noise-floor control.** The expected gain Δ is tiny (a few hundredths of a bit
  out of about 7), so "Δ > 0" alone proves little. Train the same model on tokens
  shuffled within each series. That should give Δ ≈ 0, and the real result has to
  clear it.
- **Fair baseline.** Measure H₀ as the cross-entropy of the *train* histogram on
  the evaluation set, not the evaluation set's own entropy.
- **Comparable tokenisers.** Bits/token at V = 64 and V = 1024 are different units.
  Compare either Δ against each tokeniser's own baseline, or log-likelihood per
  return (bits/token plus log₂ of bin width).
- **No separate demo milestone.** The original M5 (talk demo v1) is dropped; the
  temperature demo is built from the M7 generation work and polished in M8.

## Milestones

### M0 — Repo and toolchain (done)

- **Goal:** everything needed to train a model runs on the laptop.
- **Done when:** nanoGPT trains on Shakespeare on MPS and samples readable text;
  `data/` is gitignored; LSEG licence checked and one test pull succeeds.
- **Result:** 0.80M-parameter GPT, validation loss 4.19 → 1.65 in 2,000 steps
  (about 3 minutes). LSEG test pull works through Workspace with an app key in `.env`.
- **Still open:** confirm the educational LSEG licence allows this personal project.

### M1 — ETF data in hand (done)

- **Goal:** the sanity-check set is on disk and clean.
- **Done when:** 12 Parquet files (11 SPDR sector ETFs plus SPY) of daily closes,
  checked for gaps, duplicates and split jumps.
- **Result:** 12 of 12 saved to `data/raw/`. Ten ETFs have 5,513 days from
  2005-01-03; XLRE starts 2015-10-08 and XLC 2018-06-19. No duplicates, no
  non-positive prices, largest one-day log return 0.225.
- **Carry forward:** XLRE has one 6-day gap (others max 5); check it in M2.

### M2 — Tokeniser is correct (done)

- **Goal:** turn closes into integer tokens with no look-ahead.
- **Build:** `src/tokenise.py`: log return → divide by past-only EWMA volatility →
  clip to [-4, 4] → 256 equal-width bins. Time split: train ≤ 2018,
  validation 2019–2021, test 2022+.
- **Done when:**
  - unit tests pass, including a leakage test (changing the price at day *t*
    never changes σ at day *t* or any earlier token);
  - the token histogram is roughly bell-shaped with small clip bins;
  - missing days and the XLRE gap are handled deliberately.
- **Result:** 25 tests pass in `tests/test_tokenise.py`; a deliberately injected
  look-ahead bug makes them fail. 59,799 ETF tokens (train 35,919, val 9,084,
  test 14,796) in `data/tokens/etf_v256.parquet`. z has standard deviation 1.05;
  0.24% of tokens sit in the bottom clip bin and 0.05% in the top one. Histogram
  entropy is 7.05 bits of a possible 8. Plot: `results/tokeniser/etf_v256_hist.png`.
- **Gap policy:** a calendar gap over 10 days starts a new segment with its own
  burn-in; shorter gaps are one multi-day return. XLRE's 6-day gap is 7 days
  without a trade in its first four months, kept as multi-day returns.
- **Carry forward:** unchanged closes (z = 0 exactly) all land in bin 128, so that
  bin is over-full and bin 127 under-full. Harmless for training, but remember it
  when reading calibration plots in M7.

### M3 — End-to-end pipeline on ETFs (done)

- **Goal:** the smallest model trains on real tokens and the measurement is trustworthy.
- **Build:** data loader that samples windows within one ticker, never across
  tickers; run logging to `results/` from the first run; `src/evaluate.py` for
  H₀, H_θ and Δ.
- **Done when:** the model trains on ETFs with validation loss logged per run,
  and the shuffled-token control gives Δ ≈ 0.
- **Result** (0.82M parameters, validation 2019–21, 9,084 tokens, 757 dates;
  Δ in bits/token with a 95% interval from resampling dates):

  | Run | H₀ | H_θ | Δ | 95% interval |
  |---|---|---|---|---|
  | Real ETF tokens | 7.0310 | 7.0317 | −0.0007 | −0.0038 to 0.0022 |
  | Shuffled control | 7.0310 | 7.0339 | −0.0029 | −0.0053 to −0.0007 |
  | Synthetic AR(1), ρ = 0.3 | 7.0546 | 7.0134 | +0.0412 | 0.0325 to 0.0499 |

  - The control gives Δ ≈ 0 as required (slightly negative: the network's copy
    of the histogram is a little worse than the histogram itself).
  - The synthetic run has a known best-possible gain of 0.068 bits; the model
    recovers 0.041, so the pipeline can detect structure of that size.
  - On real ETF data the model only matches the histogram. With 36k training
    tokens that is expected; it is not yet evidence for or against Δ > 0.
  - Best validation loss is at step 100–125; after that the model memorises
    (train loss falls to 3.67 nats while validation rises to 5.35).
- **Carry forward:** XLC has too little pre-2019 history for a training window,
  so it appears in validation only. Each run uses one seed; M4 should repeat the
  headline run and control over a few seeds.

### M4 — Full universe and headline result (done)

- **Goal:** answer "does it learn anything?"
- **Build:** scale the fetch to a few thousand stocks (about 15M tokens); train
  the ~1M-parameter config with early stopping on validation loss.
- **Done when:** Δ on validation is reported with a bootstrap confidence interval
  and is clearly above the shuffled control; sign-of-move accuracy is reported
  separately.
- **Data:** S&P 500 past and present (every member since 1995, the earliest
  constituent record LSEG has), daily closes from 1981. 1,282 of 1,293 names
  pulled (11 delisted names had no price data); 1,278 tokenised.
  8.22M tokens: train 6.83M, validation 0.54M, test 0.85M.
- **Result** (0.82M parameters, validation 2019–21, 540,004 tokens, 757 dates,
  3 seeds each; bits/token; interval is 95% from resampling dates):

  | Run | Seed | H_θ | Δ vs all-train histogram | 95% interval |
  |---|---|---|---|---|
  | Real | 1337 | 6.9592 | +0.0876 | 0.0831 to 0.0923 |
  | Real | 1 | 6.9595 | +0.0874 | 0.0826 to 0.0923 |
  | Real | 2 | 6.9622 | +0.0847 | 0.0805 to 0.0888 |
  | Shuffled | 1337 | 6.9960 | +0.0509 | 0.0499 to 0.0518 |
  | Shuffled | 1 | 6.9960 | +0.0508 | 0.0499 to 0.0517 |
  | Shuffled | 2 | 6.9964 | +0.0505 | 0.0495 to 0.0514 |

  - **Gain from time ordering: 0.036 bits/token** (mean real H_θ 6.9603 vs
    shuffled 6.9961; H₀ = 7.0468). Seed standard deviation is 0.0017 for real
    and 0.0002 for shuffled.
  - **Correction (2026-12-05):** the shuffled runs were scored on the shuffled
    validation tokens (`tokens: sp500_v256_shuf0` in `results/runs.jsonl`).
    Scored on the real tokens, the same rows as the real model, the shuffled
    model gets 6.9918, so the paired time gain is **0.032 [0.028, 0.036]**
    (seeds 0.032, 0.030, 0.033). That is the headline from now on.
  - **By year** (`src/per_year.py`; mean of 3 seeds; paired on real tokens):

    | | 2019 | 2020 | 2021 |
    |---|---|---|---|
    | Time gain | 0.034 [0.030, 0.038] | 0.038 [0.029, 0.048] | 0.023 [0.018, 0.028] |
    | Real model vs 2005+ histogram | 0.034 | 0.035 | 0.020 |
    | Market-return gain (M4b) | 0.009 [0.005, 0.013] | 0.027 [0.013, 0.044] | 0.003 [−0.002, 0.007] |
    | Reversal IC of predicted mean | 0.022 | 0.018 | 0.003 |
    | Reversal IC of minus yesterday's z | 0.012 | 0.014 | 0.027 |

    The time gain holds in the calm 2019, so it is not a crash artefact. The
    market-return gain is mostly 2020, and the model's reversal lean fails in
    2021. A second validation fold (train ≤ 2014, validate 2015–17) would test
    the regime-dependent input results; not run.
  - The shuffled control is not zero: +0.051 bits. It comes from the trading
    era, not the stock: a histogram of 2005–18 train tokens alone, the same for
    every stock, gains +0.057 [+0.055, +0.059] on the same rows. A per-stock
    histogram of each stock's previous 256 tokens, shrunk towards it with the
    smoothing fitted on train 2014–18, adds only 0.0004 more (checked
    2026-12-05). So the shuffled model reads "modern market, few unchanged
    closes" off its context, and slightly less well than the plain 2005+
    histogram; stock-level character is not measurable here.
  - Sign of the move: model 53.0–53.1% vs 53.2% for the majority guess. No skill.
  - Validation loss was still falling slowly at step 3,000; runs are not fully
    converged.
- **Tick-size effect:** before 2001 US prices moved in 1/8 and 1/16 dollar
  steps, so 14% of 1981–96 closes are unchanged against 0.6% in validation. The
  all-train histogram is therefore an easy baseline. Against a 2005+ train
  histogram the real runs give Δ = +0.028 to +0.031. That baseline is not valid
  for the shuffled runs, because shuffling mixes training years.
- **Carry forward:** 1981–94 only contains stocks still in the index at the end
  of 1994 or later (extra survivorship). 143 one-day moves beyond ±0.7 log
  (111 down) are unchecked; some rises may be unadjusted corporate actions.

### M4b — Market inputs (side quest of M4) (done)

- **Goal:** a quick first check of whether anything beyond a stock's own past
  returns helps, using only data already pulled. Runs alongside or straight after
  M4 and does not hold up M6.
- **Build:** add market return (average across the universe on day *t*) and
  momentum as extra input embeddings added to the return-token embedding. Next-day
  target only; same model, data split and Δ as M4.
- **Leakage:** every input at day *t* uses only closes up to day *t*; the market
  average uses only the stocks that traded that day.
- **Done when:** Δ for returns only vs returns plus each input, over a few seeds
  with intervals, and shuffling an added input across dates removes its gain. A
  null result is recorded as a result.
- **Built:** `src/aux_features.py` (features and the shuffled control),
  `src/model_aux.py` (GPT plus a zero-initialised projection of the features
  onto the token embedding), `src/train_aux.py`, `src/evaluate_aux.py`,
  `src/run_m4b.py`; `train.py`, `model.py` and `evaluate.py` are unchanged.
  Market return is the mean vol-scaled return z across stocks trading on day *t*;
  momentum is mean z over days *t*−251 to *t*−21. Both are standardised on train.
- **Result** (M4 config and data, validation 2019–21, 540,004 tokens; mean over
  seeds 1, 2, 1337; bits/token; gain is paired by seed against returns only):

  | Inputs | Δ vs all-train histogram | Seed s.d. | Gain over returns only | Δ vs 2005+ histogram |
  |---|---|---|---|---|
  | Returns only | 0.0879 | 0.0021 | — | 0.0309 |
  | + market return | 0.0997 | 0.0005 | **+0.0118** (0.0099 to 0.0137) | 0.0428 |
  | + momentum | 0.0864 | 0.0009 | −0.0015 (−0.0037 to 0.0003) | 0.0295 |
  | + both | 0.1003 | 0.0018 | +0.0125 (0.0087 to 0.0153) | 0.0434 |
  | + both, shuffled across dates | 0.0888 | 0.0004 | +0.0009 (−0.0010 to 0.0029) | 0.0319 |

  - **Market return helps:** +0.012 bits/token, about 6 times the seed s.d., and
    the gain is in every seed. Against the stricter 2005+ baseline it lifts Δ by
    about 40% (0.031 → 0.043).
  - **Momentum does not:** the model already sees about a year of the stock's own
    returns in its 256-token context, which covers 12-1 momentum.
  - **The control works:** shuffling the inputs across dates removes the gain.
  - **Spread, not direction:** sign accuracy is unchanged (53.1% vs 53.2% for the
    majority guess), so the gain is in predicting the size of the next move.
  - The returns-only arm reproduces M4 (0.0879 vs 0.0866 mean) through separate
    training code.
  - Best validation loss is at step 2,500–3,000 in every run, so these models
    are still undertrained, as in M4.

### M5 — Combining signals and their weights

- **Goal:** find out which information helps beyond past returns, and whether a
  transformer weighs it better than a linear model does.
- **Starts from:** the M4 model (returns only) and the M4b inputs as baselines.
- **Stages,** each starting only when the one before has a result:
  1. add LSEG data for the next-day target: stock option implied volatility,
     scheduled earnings dates, and daily news counts per stock;
     (news is deferred, decided 2026-12-02: revisit only if implied volatility
     and earnings show a gain. `src/fetch_news.py` is ready; all validation names
     for 2019-21 cost about 100,000 requests, roughly a day of pulling);
  2. add LSEG data for the one-month target: analyst estimate revisions, earnings
     surprises and short interest, then fundamentals.
- **Test pull first:** before stage 1, pull about 5 tickers (including a few
  delisted ones) to see which fields the educational LSEG account returns, how far
  back they go, and how well they cover delisted stocks.
- **What to expect:** the stage 1 inputs mostly predict how big the next move will
  be (the spread of the next token), not its direction, so their gain shows up in
  Δ rather than in sign accuracy. Stage 2 inputs carry a documented, slow drift
  after surprises and revisions, so they belong with the one-month target.
- **Slow data as events:** feed infrequent data as events (days since the last
  revision, size of the change, earnings tomorrow), not as slowly changing levels.
- **Two ways of weighting, compared:**
  - one composite signal, with weights from a linear regression;
  - separate input embeddings added to the return-token embedding, so the network
    learns the combination.
- **Targets:** the next-day return token, as in M4, and a one-month-ahead return.
  For the one-month target, drop training samples whose target window crosses into
  validation (and likewise at the test boundary), and bootstrap over blocks of
  dates because neighbouring targets overlap.
- **Fair comparison:** the linear model and the transformer get the same inputs and
  targets and are scored with the same Δ.
- **Leakage rules:**
  - every input at day *t* uses only data known at the close of day *t*;
  - a fundamental figure enters from its publication date, and later restatements
    do not overwrite it;
  - earnings dates are the scheduled dates as known in advance, not the actual
    announcement dates filled in afterwards;
  - news published after the close counts towards the next trading day;
  - analyst estimates and short interest use the values as published on each date
    (short interest from its release date, not its settlement date);
  - no raw price levels, only returns and ratios;
  - weights are fitted on train and versions chosen on validation; test stays locked.
- **Done when:** one table shows Δ for returns only and for each added input, for
  both targets, over a few seeds with intervals. An input counts as helping only if
  removing it loses more than the seed-to-seed spread. Shuffling an added input
  across dates must remove its gain. Null results are recorded too.
- **If January runs short:** stage 2 moves to after the write-up.
- **Stage 1 progress (2026-12-03):**
  - Data pulled (`src/fetch_m5.py`, all to `data/m5/`): implied volatility for 664
    tickers (still-listed only, from 2006), earnings 1,244, fundamentals 1,266,
    estimates 1,245, short interest 669 (still-listed only).
  - **Earnings dates:** LSEG has no historical *scheduled* dates, only actual ones.
    The leak-free input uses only past reports: days since the last report dated
    before day *t*, and a bump when the next one is due (reports are 89–94 days
    apart in the middle half). An "oracle" arm flags actual report dates on *t* or
    *t*+1; it is a ceiling showing what scheduled dates would be worth, never a result.
  - Built: `src/m5_features.py` (implied volatility against the tokeniser's own
    volatility forecast, term slope, daily change; earnings timing),
    `src/aux_features.py` now takes feature groups, `src/linear_m5.py` (the linear
    way of weighting: a softmax over the 256 bins with linear logits, so it is
    scored with the same Δ), `run_m4b.py --set m5` for the GPT grid. Validation
    coverage: 83% of tokens have implied volatility, 98% a past report.
  - **Linear results** (validation, Δ vs all-train histogram, bits/token; the
    linear inputs are a returns summary plus the same extra columns as the GPT):

    | Inputs | Linear Δ | Gain over linear returns only |
    |---|---|---|
    | Returns summary only | 0.0559 | — |
    | + market return | 0.0563 | +0.0004 |
    | + market, implied volatility | 0.0792 | +0.0233 |
    | + market, earnings timing | 0.0643 | +0.0084 |
    | + market, implied volatility, earnings | 0.0817 | +0.0258 |
    | same, shuffled across dates | 0.0575 | +0.0016 |
    | Oracle (actual earnings dates; ceiling) | 0.0921 | +0.0362 |

    The linear model cannot use market return (+0.0004), while the GPT gained
    +0.012 from it in M4b: what matters is the size of yesterday's market move,
    which a linear function of the signed return cannot express.
  - **GPT results** (2026-12-04; validation, 3 seeds, 3,000 steps each, about
    10 minutes a run on MPS; gain is paired by seed against returns only, with the
    seed range in brackets):

    | Inputs | GPT Δ (s.d.) | Gain over returns only | Δ, 2005+ baseline | Linear Δ |
    |---|---|---|---|---|
    | Returns only | 0.0879 (0.0021) | — | 0.0309 | 0.0559 |
    | + market return | 0.0997 (0.0005) | +0.0118 [+0.010, +0.014] | 0.0428 | 0.0563 |
    | + market, implied volatility | 0.1161 (0.0010) | +0.0282 [+0.026, +0.030] | 0.0591 | 0.0792 |
    | + market, earnings timing | 0.1067 (0.0018) | +0.0189 [+0.016, +0.021] | 0.0498 | 0.0643 |
    | + market, implied volatility, earnings | **0.1197** (0.0008) | **+0.0319** [+0.030, +0.033] | 0.0628 | 0.0817 |
    | same, shuffled across dates | 0.0884 (0.0007) | +0.0005 [−0.001, +0.003] | 0.0315 | 0.0575 |
    | Oracle (actual earnings dates; ceiling) | 0.1309 (0.0005) | +0.0430 [+0.042, +0.045] | 0.0740 | 0.0921 |

    - Each input passes the removal test: dropping implied volatility from the full
      set loses 0.013 bits, dropping earnings timing loses 0.004, against a seed
      spread of about 0.001. Shuffling removes the whole gain.
    - Best single-seed interval (seed 1, full set): Δ 0.119 [0.110, 0.129], against
      0.086 [0.081, 0.090] for returns only, so the intervals do not overlap.
    - Spread, not direction, as expected: sign accuracy stays at 0.530–0.532 in
      every arm (always guessing "up" gets 0.532). In the linear model the implied
      volatility gain splits into −0.001 bits of direction and +0.030 of size.
    - The GPT beats the linear model by about 0.03–0.04 bits in every arm, mostly
      because it reads more from the past returns. The extra inputs add about as
      much to either model (+0.032 GPT, +0.026 linear), so the transformer's edge
      is in the returns, not in weighing the new inputs. Implied volatility adds
      less on top of market return in the GPT (+0.016) than in the linear model
      (+0.023), likely because the GPT already estimates volatility from context.
    - Scheduled earnings dates would be worth about 0.011 bits more (oracle minus
      the leak-free full set). Worth finding a source of scheduled dates, if one exists.
    - Limits: implied volatility covers only still-listed stocks from 2006 (22% of
      train tokens, 83% of validation), so the gain is measured on a universe with
      survivorship in it. Models are still undertrained (best validation at
      2,500–3,000 steps of 3,000).
  - **Stage 1 verdict:** implied volatility and earnings timing both help, by
    0.032 bits together on top of market return, and the gain is in the spread
    only. Next: decide whether to pull news counts (the deferred stage 1 input), or
    go to stage 2 (one-month target). Decided 2026-12-04: stage 2; news stays deferred.
- **Stage 2 build (2026-12-04):**
  - **One-month target** (`src/m5_stage2.py`): for stock and day *t*,
    log(P<sub>t+21</sub>/P<sub>t</sub>) divided by σ<sub>t+1</sub>·√21 (the tokeniser's
    own past-only volatility forecast), clipped and binned like the daily tokens.
    The input sequence is unchanged (daily tokens plus extra columns); position *t*
    is trained and scored against the one-month token of *t*, read from the output
    at *t* itself. A row has no target when its 21 days leave the series or cross
    into another split, so no train target uses validation returns and no
    validation target uses test returns. Intervals resample whole calendar months.
  - **Inputs,** each known at the close of *t*:
    - revisions: change in the FY1 mean EPS estimate over 21 and 63 trading days,
      divided by the close; estimate taken as of *t*−1; the 5 days after a
      fiscal-year-end report are left out, because FY1 rolls to the next year
      there; plus log number of estimates;
    - surprise: last report's surprise (signed log of the percent, and
      actual − estimate over the close), from the day after the report;
    - short interest: % of float, change since the last release, days to cover;
      each release enters 14 calendar days after its settlement date;
    - fundamentals: revenue growth on the year and return on assets, from the
      day after the original announcement.
  - **Grid** (`run_m4b.py --set m5s2`, 3 seeds): returns only; stage 1 set
    (market, implied volatility, earnings timing); stage 1 plus each of revisions,
    surprise, short interest; stage 1 plus all three; that set shuffled; and all
    plus fundamentals. The linear model runs the same arms
    (`linear_m5.py --target m21 --all`).
  - **Screen first** (decided 2026-12-04): the linear model runs all 8 arms; the
    GPT runs only the 4 arms the conclusion needs (returns only, stage 1 set, stage
    1 plus revisions, surprise and short interest, and that set shuffled), 12 runs.
    An input gets GPT runs of its own only if the screen shows a gain.
  - **Linear screen** (validation, one-month target; intervals resample whole
    months; the "paired" column compares the same rows against the reference arm):

    | Inputs | Linear Δ [95%] | Paired gain [95%] | Reference |
    |---|---|---|---|
    | Returns summary only | 0.007 [−0.013, 0.028] | — | |
    | Stage 1 set | 0.039 [−0.001, 0.072] | +0.032 [+0.007, +0.051] | returns only |
    | Stage 1 + revisions | 0.040 | +0.0014 [−0.001, +0.005] | stage 1 |
    | Stage 1 + surprise | 0.041 | +0.0024 [−0.001, +0.007] | stage 1 |
    | Stage 1 + short interest | 0.041 | +0.0024 [−0.000, +0.006] | stage 1 |
    | Stage 1 + all three | 0.041 | +0.0017 [−0.001, +0.005] | stage 1 |
    | Stage 1 + all three, shuffled | 0.005 | −0.002 [−0.012, +0.005] | returns only |
    | Stage 1 + all three + fundamentals | 0.041 | +0.0000 [−0.003, +0.003] | stage 1 + all three |

    - Returns alone tell the linear model nothing about the one-month return
      (Δ 0.007, interval includes 0). The stage 1 set gains 0.032, again from the
      size of the move: implied volatility tracks how wide the month will be.
    - None of the stage 2 inputs passes: each adds 0.001–0.002 bits with an
      interval that includes 0, and fundamentals add nothing on top. Sign accuracy
      is 0.597 in every arm, the same as always guessing "up".
    - So no extra GPT runs: only the core 12. If the GPT shows a gain from the
      three together, single-input runs would follow to find which one.
  - **GPT results** (one-month target, validation, 3 seeds; gain paired by seed,
    seed range in brackets):

    | Inputs | GPT Δ (s.d.) | Gain | Reference | Linear Δ |
    |---|---|---|---|---|
    | Returns only | 0.034 (0.004) | — | | 0.007 |
    | Stage 1 set | 0.070 (0.005) | +0.036 [+0.028, +0.046] | returns only | 0.039 |
    | Stage 1 + revisions, surprise, short interest | 0.073 (0.003) | +0.003 [−0.006, +0.010] | stage 1 | 0.041 |
    | same, shuffled | 0.039 (0.002) | +0.005 [+0.004, +0.008] | returns only | 0.005 |

    - The three slow inputs fail in the GPT too: +0.003 bits, inside the seed
      spread (s.d. 0.003–0.005, larger than for the daily target because
      neighbouring one-month targets overlap and there is less to learn from).
      So no single-input runs.
    - Unlike the linear model, the GPT gets something from returns alone (0.034
      vs 0.007): it reads the stock's volatility regime from 256 days of context,
      which a 21-day horizon makes matter more.
    - The stage 1 set gains +0.036, the same size as on the daily target, and
      again it is spread: sign accuracy is at or below the 0.597 of always
      guessing "up" in every run.
    - The shuffled control keeps +0.005 (stage 1: +0.0005). Shuffling within a
      stock keeps the stock's own typical level of each slow input (its usual
      implied volatility, number of analysts, short interest), which says how
      wide its month tends to be. That is stock character, not timing.
    - Overfitting: with extra inputs the best validation loss comes at step
      750–1,750 of 3,000 (returns only: 2,250–2,750). The one-month target has far
      fewer independent samples than its 6.8M rows suggest.
  - **Market-relative target** (`m21x`, added 2026-12-04): the raw one-month
    return is mostly the market's move, which no stock-level signal predicts,
    while revisions, surprises and short interest are known for predicting a
    stock against other stocks. So the same screen was rerun on the 21-day return
    minus the equal-weighted mean of all stocks that day (same scaling and bins;
    `python src/m5_stage2.py --target m21x <datasets>` adds it to built datasets).

    | Inputs (linear, relative target) | Linear Δ [95%] | Paired gain [95%] | Reference |
    |---|---|---|---|
    | Returns summary only | 0.010 [−0.013, 0.034] | — | |
    | Stage 1 set | 0.053 [0.017, 0.085] | +0.043 [+0.023, +0.060] | returns only |
    | Stage 1 + revisions | 0.053 | +0.0002 [−0.001, +0.001] | stage 1 |
    | Stage 1 + surprise | 0.054 | +0.0010 [−0.000, +0.003] | stage 1 |
    | Stage 1 + short interest | 0.055 | **+0.0026 [+0.0005, +0.0056]** | stage 1 |
    | Stage 1 + all three | 0.054 | +0.0016 [−0.000, +0.004] | stage 1 |
    | Stage 1 + all three, shuffled | 0.006 | −0.004 [−0.007, −0.001] | returns only |
    | Stage 1 + all three + fundamentals | 0.055 | +0.0000 [−0.001, +0.001] | stage 1 + all three |

    - Short interest is the only input whose interval clears 0, just, and it is
      one of five tested. Its gain is spread again: days to cover correlates with
      the size of the relative move (+0.09 on validation, +0.04 on train), not
      with its sign (+0.003).
    - The documented direction effects show up but are tiny in bits. On train,
      stocks in the top fifth of 63-day revisions beat the bottom fifth by 0.05
      standard deviations of the monthly relative move (roughly 0.4% a month);
      on validation the gap is about zero. Return on assets and revenue growth
      point the right way in both periods (+0.04 to +0.09). A mean shift of a few
      hundredths of a standard deviation is worth well under 0.001 bits, so Δ in
      bits cannot see effects of the size the literature reports. They would
      need a ranking measure (rank correlation of forecast mean with outcome).
    - GPT check (`run_m4b.py --set m5s2x --arms s1,s1_short`, 3 seeds): stage 1
      set Δ 0.095 (s.d. 0.002; linear 0.053); adding short interest changes it by
      −0.001 (seed range −0.004 to +0.001). The borderline linear gain does not
      carry over. Sign accuracy 0.505–0.513, against 0.504 for always guessing up.
  - **Stage 2 verdict:** on a one-month horizon, as on a one-day one, what helps
    is information about the size of the move (implied volatility, and the
    stock's own volatility regime read from context). Estimate revisions,
    earnings surprises, short interest and fundamentals add nothing measurable,
    on the raw or the market-relative target, in either model. Their documented
    direction effects are too small to register in bits per token. M5 is done;
    next is M6 (tokeniser sweep). If the slow signals are revisited, score them
    with a ranking measure rather than Δ.

### M6 — Tokeniser sweep: bins, quantiles, clipping

- **Goal:** research question 2 — which tokeniser choices matter. Follows directly
  from M4, using the M4 model config and data.
- **Compare:**
  - number of bins: V = 64 / 256 / 1024;
  - equal-width bins vs quantile bins (edges fitted on train only);
  - clipping range, e.g. ±3 / ±4 (current) / ±6.
- **Done when:** one table reports Δ with bootstrap intervals for each variant, in
  common units (Δ against each tokeniser's own baseline, or log-likelihood per
  return), with the shuffled control run for each tokeniser.
- **Stretch:** patching and digits-as-text, which need model changes beyond vocab size.
- **Build (2026-12-05).** `src/m6_tokenisers.py` re-bins the M4 z values, so
  each variant changes one thing from M4 (V=256, clip ±4, equal width):
  V=64, V=1024, quantile bins, clip ±3, clip ±6. Quantile bins put 128 bins on
  each side of zero, with edges at quantiles of train z inside the clip, so
  token ≥ V/2 still means an up move and unchanged closes still share one bin.
  The shuffled controls reuse the M4 permutation exactly. `src/run_m6.py` trains
  3 seeds per variant plus one shuffled control (seed 1337), with the M4 model
  and config, and rescores the M4 checkpoints for the V=256 row.
- **Metrics.** Δ against each tokeniser's own train histogram; the time gain
  Δ(real) − Δ(shuffled), paired by row with dates resampled; and bits per
  return as a density in z units (−log₂ p(bin) + log₂ width), on the same rows
  for every variant: z ≠ 0 and |z| < 2.977, which is inside the interior bins
  of every tokeniser. The density metric is the common unit that answers "which
  tokeniser gives the best model of returns"; Δ and the time gain answer "how
  much does the model learn beyond the histogram at this resolution".
- **Results (3 seeds each; shuffled control seed 1337; 528,186 rows for bits per return).**

  | Tokeniser | Δ vs own histogram (sd) | Δ shuffled | Time gain [95%] | Bits/return, model | vs M4 [95%] | Bits/return, histogram |
  |---|---|---|---|---|---|---|
  | V=64 | 0.054 (0.001) | 0.018 | +0.035 [+0.029, +0.041] | 1.9033 | −0.0027 [−0.0046, −0.0008] | 1.960 |
  | V=256, ±4 (M4) | 0.087 (0.002) | 0.051 | +0.037 [+0.032, +0.042] | 1.9060 | — | 2.002 |
  | V=1024 | 0.114 (0.001) | 0.072 | +0.040 [+0.035, +0.045] | 1.9076 | +0.0015 [−0.0007, +0.0039] | 2.036 |
  | V=256 quantile | 0.095 (0.001) | 0.057 | +0.037 [+0.033, +0.041] | 1.9058 | −0.0002 [−0.0016, +0.0013] | 2.012 |
  | V=256, ±3 | 0.092 (0.002) | 0.057 | +0.035 [+0.030, +0.040] | 1.9080 | +0.0020 [+0.0008, +0.0030] | 2.011 |
  | V=256, ±6 | 0.078 (0.001) | 0.040 | +0.039 [+0.034, +0.044] | 1.9044 | −0.0016 [−0.0025, −0.0008] | 1.989 |

  "vs M4" is paired by row with dates resampled, after averaging the 3 seeds;
  it leaves out seed noise (sd of one run's bits per return 0.001–0.002).
  Sign accuracy is 0.530–0.533 everywhere, against 0.532 for always guessing up.
- **Verdict.**
  - Δ against the tokeniser's own histogram is mostly a property of the
    tokeniser: it doubles from V=64 to V=1024 (0.054 → 0.114) while the model
    of returns barely moves. Finer bins make the train histogram a worse fit to
    validation (2.036 bits per return at V=1024, 1.960 at V=64), and Δ is
    measured against that. A Δ is only meaningful with its tokeniser named.
  - The time gain, what the model learns from the order of returns, is
    0.035–0.040 bits for every tokeniser, with overlapping intervals.
  - The shuffled control's gain is what moves with resolution (0.018 at V=64,
    0.072 at V=1024): the in-context "bag of samples" learning reads fine
    texture of the histogram that coarse bins blur away.
  - As a model of returns, every tokeniser is within 0.003 bits per return of
    every other. Coarser bins and the wider clip are a little better, the
    narrower clip and V=1024 a little worse, all at about the size of seed
    noise. Quantile bins change nothing.
  - **Choice for M7:** keep V=256, clip ±4. No variant beats it by more than
    seed noise, and keeping it leaves every M4 and M5 number comparable.

### M7 — Scaling, calibration, generation, attention

- **Goal:** research questions 3, 4, 5 and 6.
- **Done when:**
  - one loss-vs-parameters plot and one loss-vs-tokens plot, about 4 sizes each,
    using the tokeniser chosen in M6;
  - a reliability plot for large moves, and a temperature T fitted on validation;
  - a stylised-facts panel for real vs sampled paths (tails, autocorrelation of
    returns and of absolute returns);
  - attention maps for at least one head, with an interpretation.
- **Reversal probe (done 2026-12-05).** Question: has the model learned
  short-term reversal (stocks that fell yesterday rise slightly more than others
  today) without being asked to? Cross-entropy cannot show it: an effect with
  rank correlation ρ is worth about ρ²/(2 ln 2) bits, about 0.0003 bits at
  ρ = 0.02, far below the seed spread of Δ. So direction is measured as a rank
  correlation across stocks on each date (IC), averaged over dates.
  - **Built:** `src/probe_reversal.py` (results in `results/probe/reversal.json`).
    For each M4/M4b checkpoint, on validation:
    - the predicted mean, Σ p<sub>i</sub> × bin centre;
    - a linear probe on the last hidden state (after `ln_f`), fitted on train
      rows 2014–18 to predict tomorrow's rank among that day's stocks;
    - the same probe on the stock's own last 21 z values as a baseline.
    The shuffled-control models are run on the real tokens like the others.
    Targets that would reach into the next split are dropped; the test split
    is never scored.
  - **Plain signals** (validation, IC with tomorrow's z; 756 dates):
    minus yesterday's z +0.017 (t 2.7, 95% +0.005 to +0.030); minus the 5-day
    sum +0.012 (t 1.9); probe on 21 lags as ranks +0.011 (t 1.9); probe on 21
    lags as levels −0.001. Reversal shows in ranks, not levels: in a pooled
    regression yesterday's z gets almost no weight, because large moves tend
    not to reverse.
  - **Result** (mean of seeds 1, 2, 1337; seed range in brackets; one IC has a
    standard error of about 0.006 from date sampling):

    | | Returns only (M4) | + market return (M4b) | Shuffled control |
    |---|---|---|---|
    | IC of predicted mean, tomorrow | 0.014 [0.013, 0.014] | 0.017 [0.016, 0.018] | 0.007 [0.006, 0.008] |
    | IC of predicted mean, next 5 days | 0.016 | 0.020 | 0.013 |
    | IC of hidden-state probe, tomorrow | 0.022 [0.020, 0.023] | 0.021 [0.021, 0.021] | 0.009 [0.007, 0.011] |
    | Correlation of predicted mean with −1-day / −5-day return | +0.30 / +0.54 | +0.39 / +0.45 | −0.03 / −0.02 |
    | Past 5-day return decoded from hidden state, R² | 0.47 | 0.37 | 0.06 |

  - **Paired tests** (seed 1, differences of daily ICs on the same dates,
    Newey–West t; daily ICs have lag-1 autocorrelation within ±0.08, so the
    plain t values above stand):
    - predicted mean − minus yesterday's z: −0.004 (t −0.6);
    - hidden-state probe − predicted mean: +0.008 (t 2.1);
    - hidden-state probe − minus yesterday's z: +0.005 (t 1.0);
    - hidden-state probe − 21-lag rank probe: +0.011 (t 2.1);
    - real hidden-state probe − shuffled one: +0.011 (t 3.8);
    - + market predicted mean − returns-only predicted mean: +0.003 (t 1.1).
  - **Reading:**
    - The model learned reversal on its own. Its predicted mean leans against
      the last week's move (correlation +0.54 with minus the 5-day return) and
      ranks stocks about as well as the plain reversal signal does. The
      shuffled-control model has no such lean (−0.02), so this comes from time
      order.
    - The hidden state holds more direction than the output uses: a linear
      probe reads IC 0.022 against 0.014 for the predicted mean (t 2.1).
      Cross-entropy barely rewards direction, so the output head has little
      reason to carry it through. The probe does not beat plain reversal by a
      clear margin (t 1.0).
    - The shuffled control's predicted mean has an IC of its own (0.007,
      t 3.5) that is unrelated to reversal (its daily ICs correlate 0.02 with
      those of plain reversal). It reads something from the stock's mix of
      returns in its context, not from their order; what exactly is not yet
      checked.
    - By year the lean is not stable: IC 0.022 in 2019, 0.018 in 2020, 0.003
      in 2021, while plain reversal was strongest in 2021 (0.027); see the
      per-year table under M4.
    - Market return may add a little (0.017 vs 0.014), but not significantly
      (t 1.1).
    - Sign accuracy does not show any of this: an IC of 0.02 is far too weak to
      move the share of correctly called days.
    - Part of a one-day reversal in daily closes is bid-ask bounce, so this is a
      statement about what the model learned, not about tradable returns.
- **M5 re-scored by IC (done 2026-12-05).** M5 judged every input in bits,
  which cannot see direction. `src/score_ic_m5.py` scores the raw M5 inputs and
  all 39 M5 GPT checkpoints by IC instead (results in
  `results/probe/m5_ic.json`). One-month t values are Newey–West with 25 lags.
  A sector-relative reversal signal was also checked and dropped (below).
  - **Tomorrow's move, stage 1 checkpoints** (validation, mean of 3 seeds, IC
    of the predicted mean; gain is paired by date against returns only):

    | Inputs | IC | Gain over returns only |
    |---|---|---|
    | Returns only | 0.014 | — |
    | + market | 0.017 | +0.003 (t 1.4) |
    | + market, implied volatility | **0.024** | **+0.010 (t 2.7)** |
    | + market, earnings timing | 0.018 | +0.004 (t 1.9) |
    | + market, implied volatility, earnings | 0.024 | +0.010 (t 2.6) |
    | same, shuffled across dates | 0.016 | +0.002 (t 3.3) |
    | Oracle (actual earnings dates; ceiling) | 0.024 | +0.010 (t 2.9) |

  - **Raw inputs** (IC with tomorrow's z, rows where the input exists):

    | Input | Train 2005–18 | Validation |
    |---|---|---|
    | Implied volatility over the tokeniser's forecast | 0.018 (t 8.0) | 0.019 (t 4.0) |
    | Estimate revisions, 63 days | 0.011 (t 7.1) | 0.010 (t 2.2) |
    | Return on assets | 0.010 (t 6.0) | 0.021 (t 3.6) |
    | Revenue growth | 0.009 (t 5.2) | 0.013 (t 2.3) |
    | Earnings surprise (%) | 0.003 (t 3.4) | 0.004 (t 1.6) |
    | Short interest, % of float | −0.003 (t −1.9) | −0.013 (t −2.8) |
    | Days to cover | −0.000 (t −0.1) | −0.002 (t −0.6) |

  - **One-month target, stage 2 checkpoints** (validation, 736 dates, about 35
    independent months; seed range in brackets):

    | Inputs | Target | IC | Paired |
    |---|---|---|---|
    | Returns only | m21 | 0.029 [0.022, 0.034] | — |
    | Stage 1 set | m21 | 0.040 [0.022, 0.055] | +0.011 (t 0.8) vs returns only |
    | Stage 1 + revisions, surprise, short interest | m21 | 0.039 [0.026, 0.053] | −0.001 (t −0.3) vs stage 1 |
    | same, shuffled | m21 | 0.074 [0.073, 0.075] | +0.045 (t 2.0) vs returns only |
    | Stage 1 set | m21x | 0.023 [0.020, 0.026] | — |
    | Stage 1 + short interest | m21x | 0.027 [0.024, 0.032] | +0.005 (t 0.5) |

  - **Reading:**
    - Implied volatility helps direction, not only spread: it lifts the IC of
      the next-day forecast from 0.014 to 0.024, more than the hidden-state
      probe reads from returns alone (0.022). M5 filed it under "spread only"
      because sign accuracy did not move.
    - Revisions, return on assets and revenue growth each rank stocks about as
      well as reversal does, in train and in validation. M5's null for them was
      partly the measure.
    - The GPT did not pick that up: adding revisions, surprise and short
      interest changes the one-month IC by −0.001. The information is in the
      inputs, and cross-entropy gave the model no reason to use it. Same story
      as the reversal probe; it argues for a loss that rewards direction.
    - **Survivorship warning.** The shuffled one-month arm has the highest IC
      (0.074). Shuffling keeps each stock's typical levels and its has-data
      flags, and implied volatility and short interest exist only for stocks
      still listed today, so the flags say which stocks survived. That is the
      likely source, not yet confirmed. Treat every one-month IC here as
      contaminated. Next-day ICs are much less affected (shuffled arm +0.002).
      Fix the flags before trusting any one-month direction result.
  - **Sector-relative reversal (checked, dropped).** TRBC economic sectors
    pulled from LSEG for 1,290 of 1,293 names (`data/universe/sp500_sectors.parquet`,
    not committed; GICS is missing for most delisted names). IC with tomorrow's z
    of minus yesterday's stock-minus-sector return: 0.014 in train (same as
    plain reversal, but steadier: t 10.3 vs 7.0) and 0.011 in validation, against
    0.017 for plain reversal (difference −0.006, t −2.4). In 2019–21 the
    sector's own move reversed too (IC 0.015; train 0.003), so removing it
    loses signal. GICS sectors and industry groups agree. Not added to the GPT.

### M8 — Final numbers and write-up

- **Goal:** a finished result and a talk-ready demo.
- **Done when:** the config is frozen in a commit, the test set (2022+) is
  evaluated exactly once, the LaTeX write-up is done and the demo is polished.

### M9 — Path B (optional)

- **Goal:** LoRA fine-tune of a small open LLM on news and prices.
- **Only after M8.**

## Rules that apply throughout

- All choices are made on validation data. The test set is touched once, in M8.
- The volatility scaler uses past data only.
- Never commit raw LSEG data; raw prices stay on this machine.
- Log every run, including failures.

## Risks to watch

- **Survivorship:** a universe of today's constituents omits delisted stocks.
  It doesn't matter for the AI questions, but say so in the write-up.
- **Stock-ID embedding:** it can let the model memorise per-stock quirks. Leave it
  out until after M4, then add it as one experiment.
- **Laptop time:** the scaling sweep is the only step likely to need Colab.

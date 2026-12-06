# Plan: a GPT trained on market data

Milestones for the project described in [PROJECT_BRIEF.md](PROJECT_BRIEF.md).
Each milestone has a pass/fail test. Status last updated 2026-12-06.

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
| M6 | Tokeniser sweep: bins, quantiles, clipping | Week 4 | Done |
| M7 | Scaling, calibration, generation, attention | Week 5 | Done (14.3M shuffled control pending) |
| M7b | Fix under-reaction in turbulent markets | After M7 | Done; the Covid crash is still under-predicted |
| M8 | Final numbers and write-up | Week 6 | Benchmarks and freeze tooling done on validation; test not run |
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
    shuffled 6.9961, on identical validation tokens; H₀ = 7.0468). Seed standard
    deviation is 0.0017 for real and 0.0002 for shuffled.
  - The shuffled control is not zero: +0.051 bits comes from reading a stock's
    general character (rate of unchanged closes, width of moves) off the context.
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

### M7 — Scaling, calibration, generation, attention (done)

- **Goal:** research questions 3, 4, 5 and 6.
- **Done when:**
  - one loss-vs-parameters plot and one loss-vs-tokens plot, about 4 sizes each,
    using the tokeniser chosen in M6;
  - a reliability plot for large moves, and a temperature T fitted on validation;
  - a stylised-facts panel for real vs sampled paths (tails, autocorrelation of
    returns and of absolute returns);
  - attention maps for at least one head, with an interpretation.
- **Code (2026-12-05).** `src/m7_scaling.py` (size and data sweeps),
  `src/m7_analysis.py` (calibration, generation, attention on the M4 model
  `sp500_v256_s1337`). Figures and numbers in `results/m7/`.
- **Scaling result (2026-12-06, `results/m7/scaling.md`, `scaling.png`,
  `scaling_pairs.json` from `src/m7_scaling_pairs.py`).** Seed 1337, the M4 recipe (3,000 steps, best
  validation checkpoint), V=256 clip ±4. Paired differences resample dates.

  | Model | Params | Val loss (bits) | Δ vs histogram [95%] | Shuffled Δ | Time gain [95%] | Bits/return | Best step |
  |---|---|---|---|---|---|---|---|
  | 2L/64d | 0.12M | 6.9749 | 0.072 [0.068, 0.076] | 0.050 | +0.022 [0.018, 0.026] | 1.918 | 3000 |
  | 4L/128d (M4) | 0.82M | 6.9592 | 0.088 [0.083, 0.092] | 0.051 | +0.037 [0.032, 0.042] | 1.905 | 3000 |
  | 6L/192d | 2.71M | 6.9535 | 0.093 [0.088, 0.100] | 0.050 | +0.044 [0.038, 0.050] | 1.902 | 2750 |
  | 8L/256d | 6.36M | 6.9524 | 0.094 [0.088, 0.102] | 0.051 | +0.043 [0.036, 0.050] | 1.904 | 2500 |
  | 8L/384d | 14.26M | 6.9518 | 0.095 [0.088, 0.102] | (not run) | | 1.902 | 2500 |

  | Data (0.82M model) | Train tokens | Val loss | Δ |
  |---|---|---|---|
  | 1/16 of tickers | 0.43M | 6.9870 | 0.060 |
  | 1/8 | 0.89M | 6.9702 | 0.077 |
  | 1/4 | 1.75M | 6.9637 | 0.083 |
  | 1/2 | 3.45M | 6.9592 | 0.088 |
  | all | 6.83M | 6.9592 | 0.088 |

  - **Size helps up to about 3M parameters, then stops.** Each step, paired:
    0.12M → 0.82M +0.016 [0.012, 0.020] bits; 0.82M → 2.7M +0.006 [0.003,
    0.009]; 2.7M → 6.4M +0.001 [−0.001, +0.003]; 6.4M → 14.3M +0.001 [−0.002,
    +0.003]. 14.3M against 2.7M is +0.002 [−0.001, +0.004]: not distinguishable.
  - **All of the size gain is time structure.** The shuffled controls sit at
    Δ ≈ 0.050 for every size (0.12M to 6.4M differ by 0.002), so what a bigger
    model adds is reading the order of returns. The time gain grows from 0.022
    to 0.037 to 0.044 bits and then stops (6.4M against 2.7M: −0.001 [−0.002,
    +0.001]).
  - **Data stops helping at half the tickers.** The 0.82M model on half the
    series (3.45M tokens) matches the full set exactly (difference 0.0000
    [−0.0007, +0.0007]); quarter to half is still +0.0045 [0.003, 0.006]. More
    of the same daily S&P returns would not help this model, and the bigger
    models suggest the information in returns-only daily tokens is close to
    used up at Δ ≈ 0.095 bits.
  - The bigger models reach their best validation loss at step 2,500–2,750 of
    3,000, so they start to overfit; more regularisation might add a little,
    but nothing points to a large gain.
  - **Choice for the freeze: 2.7M (6L/192d).** It takes nearly all of the
    available gain, with the largest time gain; 6.4M and 14.3M add nothing
    measurable at 2–5× the cost.
  - Not run: the 14.3M shuffled control (deferred; queued after M7b step 2).
    One seed per size; seed noise at 0.82M was 0.001–0.002 bits (M4, M6), the
    same order as the steps beyond 2.7M.
- **Calibration and temperature** (`calibration.png`).
  - The fitted temperature is T = 1.017 on all of validation (1.012 fitted on
    2019–20 only). It improves the loss by 0.0001 bits: on average the model's
    spread is already right, and the Boltzmann "temperature knob" has almost
    nothing to fix.
  - The predicted spread tracks the realised one across deciles of the model's
    own forecast: rms z from 0.72 to 1.21 predicted, 0.73 to 1.29 realised
    (correlation of predicted sd with |z| is 0.18). This is the direct test of
    the M4 claim that the gain is in the size of moves: confirmed.
  - The miscalibration is conditional, which one temperature cannot fix. Tail
    risk is ranked correctly but compressed: in the decile where the model
    gives P(z < −2) = 4.7%, it happens 6.6% of the time; for |z| > 3, 2.6%
    predicted against 3.2% realised. The model under-reacts to high-volatility
    regimes. 2019–21 contains March 2020, so part of this may be one episode.
- **Generation** (`stylised_facts.png`). 256 paths of 750 days, each started from
  a stock's last 256 days of 2018, compared with the same stocks' real 2019–21
  paths, with random real 750-day stretches from 2001–18 (many different
  dates, so one market episode cannot dominate), and with iid draws from the
  train histogram.
  - Fat tails: kurtosis of z 1.83 (model) against 1.70 (real, many dates) and
    1.86 (real 2019–21); P(|z| > 3) 1.45% against 1.45–1.54%.
  - Returns uncorrelated: ACF of z within ±0.01 at lags 1–10, like real data.
  - Volatility clustering beyond the tokeniser's own EWMA scaling: ACF of |z|
    at lag 1 is 0.045 (model), 0.035 (real, many dates), 0.000 (iid); it fades
    by lag 3–5 in both. Real 2019–21 shows 0.08, which is the Covid regime
    shared by every path, not a property of a typical stock.
  - At T = 1.02 the samples are slightly less fat-tailed; there is no reason to
    sample at anything but T = 1.
- **Attention** (`attention_by_lag.png`, `attention_example.png`; 128 val windows).
  - Every head decays with lag, but at different rates: lower layers mostly look
    at the last few days (L0H1 puts 57% of its weight on lags 1–5), layer 3
    heads put 67–78% of their weight beyond 20 days.
  - Several heads prefer large moves over what their lag profile predicts
    ("big-move lift", attention on |z| > 2 keys divided by the lag-only
    expectation): L3H3 3.4×, L1H3 3.1×, L2H1 2.8×, L0H1 2.5×. L3H3 is a
    long-memory head: in the example window, each large move draws a vertical
    stripe of attention from every later day for 100+ days. This is the
    mechanism behind the spread forecast, and answers the brief's question 6.
  - Two heads (L0H2, L3H2) prefer unchanged closes (lift 2.2 and 1.9) and avoid
    large moves: they read the stock's price texture, which is what the
    shuffled control also learns.
  - L0H0 is sharp (entropy 1.2 nats) and avoids both large moves and unchanged
    closes; it is not an attention sink (0.01% of weight on the first token).
    What it selects is open.
- **Next: L3H3 ablation (causal test of the volatility head).** The attention
  maps show where L3H3 looks, not whether the model uses it. Switch the head
  off in the trained M4 model, with no retraining, and rescore validation.
  - Method: a forward hook on layer 3's attention replaces head 3's output
    with its mean over many validation contexts (mean ablation; zero ablation
    reported alongside). `model.py` is not edited.
  - Measure, full model against ablated:
    - loss, Δ, and how much of the 0.036-bit time gain is lost;
    - the predicted vs realised spread deciles, and whether the predicted
      spread still rises after a |z| > 2 day;
    - loss on days following a large move against calm days (the damage
      should land after shocks if L3H3 is the shock memory).
  - Controls: ablate a low-lift head (L2H2 or L3H2) and another head in
    layer 3; then ablate the other big-move heads (L1H3, L2H1, L0H1) singly
    and together with L3H3, to test for redundancy.
  - Reading: a large loss with a flattened spread response means L3H3 is
    causally the volatility memory; damage only when several big-move heads are
    removed together means the job is shared; no damage even then means the
    attention pattern is a correlate and the forecast lives elsewhere (MLPs).
  - Done when one table gives Δ, time gain and spread response for each
    ablation, with date-cluster intervals.
- **Ablation result (2026-12-05, `src/m7_ablation.py`, `results/m7/ablation.md`).**
  Mean ablation unless marked; change in bits/token against the full model,
  paired by row; "spread response" is predicted E[z²] the day after a |z| > 2
  day divided by that after a |z| < 1 day (full model 1.32, realised 1.57).

  | Ablated | Change [95%] | Share of time gain | 5 days after a big move | Other days | Spread response |
  |---|---|---|---|---|---|
  | L3H3 | −0.0001 [−0.0003, +0.0001] | 0% | +0.0001 | −0.0002 | 1.32 |
  | L3H3, zeroed | −0.0015 [−0.0020, −0.0011] | 4% | −0.0013 | −0.0016 | 1.35 |
  | L3H2 (low lift) | −0.0009 | 2% | −0.0014 | −0.0008 | 1.29 |
  | L3H0 | +0.0002 | 0% | +0.0002 | +0.0002 | 1.32 |
  | L2H2 (low lift) | +0.0006 | −2% | +0.0005 | +0.0006 | 1.32 |
  | L1H3 | +0.0003 | −1% | +0.0026 | −0.0004 | 1.30 |
  | L2H1 | +0.0004 | −1% | +0.0012 | +0.0002 | 1.32 |
  | **L0H1** | **−0.0026 [−0.0042, −0.0012]** | **7%** | **−0.0092** | −0.0006 | **1.26** |
  | L1H3 + L2H1 + L0H1 | −0.0053 [−0.0069, −0.0035] | 14% | −0.0070 | −0.0047 | 1.23 |
  | all four big-move heads | −0.0065 [−0.0082, −0.0048] | 18% | −0.0085 | −0.0059 | 1.24 |

  - **L3H3 is a correlate, not the mechanism.** Replacing its output with its
    average costs nothing; the striking stripes in its attention map carry no
    information the model uses. (Zeroing costs 0.0015 bits, but that removes
    the head's constant offset too, so mean ablation is the fair test.)
  - **L0H1 is the most important single head:** a short-memory head in layer 0
    (57% of its weight on lags 1–5). Removing it costs 0.009 bits in the five
    days after a large move and almost nothing otherwise, and the spread
    response drops from 1.32 to 1.26: it carries the "yesterday was a shock"
    signal.
  - **The job is shared.** L1H3 and L2H1 alone cost nothing, but together with
    L0H1 the loss nearly doubles. Even with all four big-move heads gone, 82% of
    the time gain and most of the spread response remain: the volatility
    forecast is spread across heads and MLPs, not one circuit.
  - Leverage: after a −2σ day the M4 model predicts 1.48× the calm-day spread,
    after a +2σ day 1.11×; realised 1.79× and 1.29×. The asymmetry is learned,
    and both responses are too small (the same under-reaction as in M7b).

### M7b — Fix the under-reaction in turbulent markets (done)

- **Goal:** make the predicted spread follow the market regime. M7 found that
  tail risk is ranked correctly but compressed, and that the model under-reacts
  in volatile periods.
- **Diagnosis (2026-12-05, M4 model `sp500_v256_s1337`, validation).**
  - Realised ÷ predicted variance of z (slope of realised z² on predicted
    variance in brackets; 1 = reacts the right amount): all validation 1.04
    (1.19); excluding Feb–May 2020 0.98 (0.92); Feb–May 2020 only 1.66 (3.44).
    Outside the Covid crash the model is well calibrated.
  - By market turbulence over the previous 21 days (cross-sectional mean z²,
    known at forecast time), in fifths from calmest to most turbulent:
    predicted variance 0.97 / 1.03 / 1.02 / 1.01 / 0.99, realised
    0.79 / 0.94 / 0.98 / 1.15 / 1.39. The forecast is flat across the market
    regime while reality moves by a factor of 1.8.
  - Cause: the model sees one stock's own history, already divided by that
    stock's EWMA volatility. Nothing tells it the whole market is calm or in
    turmoil, so it over-predicts the spread in calm markets and under-predicts
    it in stressed ones.
- **Steps, cheapest first** (start after the M7 scaling grid, to keep the GPU free):
  1. Rescore the existing market-input models (M4b `mkt`, M5 stage 1
     `mkt_iv_earn`) with the same diagnostic. The day's market return and
     implied volatility carry the regime; they may already fix most of it,
     which would also explain where their +0.03 bits came from.
  2. Add an explicit market-turbulence input: cross-sectional mean z² over the
     past 5 and 21 days, known at the close of day t. Train through
     `train_aux.py` with 3 seeds and a shuffled-input control, as in M5.
  3. Post-hoc baseline: rescale the width of the predicted distribution as a
     function of past market turbulence, fitted on two validation years and
     tested on the third (leave one year out). If it matches retraining, the
     simple fix is enough.
- **Done when**, for the best fix against the M4 model:
  - realised ÷ predicted variance is near 1 in every fifth of past market
    turbulence (target: within 0.9–1.1);
  - tail reliability in the most volatile decile improves (P(z < −2),
    P(|z| > 3));
  - Δ on the most turbulent fifth of days rises, with no loss of Δ overall;
  - the shuffled-input control loses the improvement.
- **Caveat:** 2019–21 contains a single crash. The leave-one-year-out fit, and
  the test set in M8, are the checks that the fix is not tuned to March 2020.
- **Step 1 result** (`src/m7b_regime.py`, `results/m7b/regime.md`; seed 1337;
  realised ÷ predicted variance by fifth of past market turbulence, calm →
  turbulent; target 0.9–1.1 everywhere):

  | Model | Δ | Ratio by fifth | Feb–May 2020 | Δ, most turbulent fifth | Top-decile P(z<−2), predicted / realised |
  |---|---|---|---|---|---|
  | M4, returns only | 0.088 | 0.83 / 0.88 / 0.99 / 1.10 / 1.41 | 1.66 | 0.095 | 0.048 / 0.066 |
  | + market return | 0.100 | 0.99 / 0.95 / 1.06 / 1.19 / 1.33 | 1.47 | 0.136 | 0.055 / 0.080 |
  | + market, implied vol | 0.117 | 1.01 / 0.89 / 0.98 / 1.07 / 1.24 | 1.50 | 0.156 | 0.070 / 0.091 |
  | + market, implied vol, earnings | 0.121 | 0.97 / 0.89 / 0.98 / 1.04 / 1.25 | 1.54 | 0.156 | 0.074 / 0.096 |
  | same, inputs shuffled across dates | 0.088 | 0.80 / 0.87 / 0.98 / 1.09 / 1.37 | 1.58 | 0.101 | 0.048 / 0.066 |

  The market inputs fix the calm end and half of the turbulent end; the
  shuffled control loses it all. Much of the M5 gain sits in turbulent
  markets (Δ in the top fifth 0.095 → 0.156). Not done: the top fifth is
  still at 1.25.
- **Step 3 result** (`src/m7b_posthoc.py`, `results/m7b/posthoc.json`): a
  temperature that depends on past market turbulence, log T = a + b·log(turb /
  median), on the M4 model, fitted leaving one validation year out, so every
  row is scored out of sample.

  | | Ratio by fifth | Δ | Δ, most turbulent fifth | Change vs T = 1 |
  |---|---|---|---|---|
  | M4, T = 1 | 0.83 / 0.88 / 0.99 / 1.10 / 1.41 | 0.0876 | 0.095 | — |
  | one constant T | 0.82 / 0.86 / 0.96 / 1.08 / 1.38 | 0.0868 | 0.094 | −0.0008 |
  | **regime T** | **0.98 / 0.93 / 0.97 / 1.02 / 1.15** | **0.0949** | **0.119** | **+0.0072** |

  b is 0.38, 0.27 and 0.43 with 2019, 2020 and 2021 held out: T grows roughly
  as turbulence^0.35, and the fit made without 2020 still works on 2020. Two
  parameters give +0.007 bits and nearly flatten the regime curve; the top
  fifth (1.15) and the Feb–May 2020 ratio (1.47) are still above target, and
  tail risk in the top decile is still compressed (5.6% predicted, 8.3%
  realised for z < −2). This is the bar step 2 has to beat.
- **Ruled out: clipping at ±4 is not the cause** (checked 2026-12-05). The
  realised line in the regime plots is itself clipped (bin centres), so the two
  sides are in the same units. The share of returns beyond ±4 rises from 0.4%
  (calm fifth) to 1.1% (turbulent), but M4's predicted P(end bin) stays flat
  at 0.5%. Swapping the end-bin centre² (15.9) for the train tail mean
  (E[z²|z<−4] = 56.6, E[z²|z>4] = 37.2) raises every fifth's predicted
  variance by the same ~0.17. Ratio of raw z² (capped at |z| ≤ 10) to the
  swapped prediction: 0.77 / 0.81 / 0.94 / 1.04 / 1.36. The tilt is the same.
  The clip 6 model (M6) gives 0.82 → 1.43, and GARCH-t, which has no clip, gives
  1.40. The tail-mean swap is still the right way to turn end-bin
  probability into return-unit variance or expected shortfall in M8, but it
  moves the level, not the slope.
- **Step 2 setup:** feature group `turb` in `src/aux_features.py` (turb5,
  turb21: log of the cross-sectional mean z² over the last 5 and 21 dates up
  to t; tests in `tests/test_m7b.py`), datasets `sp500_v256_m7b` and
  `_fshuf0`, arms turb, mkt_turb, s1_turb, s1_turb_fshuf in
  `run_m4b.py --set m7b` (3 seeds). The M5 runs are the baselines: their
  shared columns are identical. Queued to start when the M7 scaling grid ends.
- **Step 2 result (2026-12-06; `results/m7b_grid.log`, `results/m7b/regime.md`;
  regime diagnostic on seed 1337, Δ as mean ± sd over seeds 1337, 1, 2).**

  | Model | Δ (3 seeds) | Ratio by fifth, calm → turbulent | Feb–May 2020 | Δ, top fifth | Top-decile P(z<−2) pred / real |
  |---|---|---|---|---|---|
  | M4, returns only | 0.088 ± 0.002 | 0.83 / 0.88 / 0.98 / 1.10 / 1.41 | 1.66 | 0.095 | 0.048 / 0.066 |
  | + turbulence | 0.103 ± 0.001 | 0.99 / 0.97 / 1.04 / 1.11 / 1.21 | 1.41 | 0.141 | 0.059 / 0.094 |
  | + market return, turbulence | 0.107 ± 0.000 | 1.03 / 0.98 / 1.04 / 1.12 / 1.24 | 1.43 | 0.145 | 0.060 / 0.089 |
  | M5 (market, implied vol, earnings) | 0.120 ± 0.001 | 0.97 / 0.89 / 0.98 / 1.04 / 1.25 | 1.54 | 0.156 | 0.074 / 0.096 |
  | **M5 inputs + turbulence** | **0.123 ± 0.001** | 1.04 / 0.91 / 0.97 / 1.00 / 1.18 | 1.52 | 0.157 | **0.082 / 0.099** |
  | same, inputs shuffled across dates | 0.087 ± 0.001 | 0.84 / 0.89 / 0.98 / 1.11 / 1.41 | 1.71 | 0.093 | 0.047 / 0.063 |

  - Turbulence alone is worth +0.015 bits on top of returns, half of what the
    full M5 input set gives, and it fixes the calm end of the regime curve
    (0.83 → 0.99). On top of the M5 inputs it adds +0.003 (seed sd 0.001):
    the market return and implied volatility already carry most of the regime.
  - M5 inputs + turbulence has the best tail calibration so far: in its top
    decile, P(|z| > 3) is 7.1% predicted against 6.9% realised (M4: 2.6% /
    3.2%), and P(z < −2) 8.2% / 9.9%.
  - The shuffled-input control loses everything (Δ 0.087, ratios back to
    0.84 → 1.41): the gain is the regime information, not extra parameters.
- **Regime T on top of each model** (`src/m7b_combined.py`,
  `results/m7b/combined.md`; leave one year out as in step 3, so every row is
  out of sample; change in bits with date-cluster intervals).

  | Model | Δ, T = 1 → regime T | Change [95%] | Ratio by fifth with regime T | b with 2019 / 2020 / 2021 held out |
  |---|---|---|---|---|
  | M4 (step 3) | 0.0876 → 0.0949 | +0.0072 | 0.98 / 0.93 / 0.97 / 1.02 / 1.15 | 0.38 / 0.27 / 0.43 |
  | 2.7M, returns only | 0.0934 → 0.0980 | +0.0047 [+0.0012, +0.0084] | 0.99 / 0.91 / 0.94 / 1.00 / 1.14 | 0.32 / 0.25 / 0.36 |
  | + turbulence | 0.1025 → 0.1032 | +0.0007 [−0.0012, +0.0027] | **1.02 / 0.96 / 1.00 / 1.03 / 1.10** | 0.20 / 0.08 / 0.24 |
  | M5 | 0.1205 → 0.1206 | +0.0000 [−0.0018, +0.0020] | 1.04 / 0.91 / 0.95 / 0.99 / 1.16 | 0.21 / 0.10 / 0.25 |
  | M5 inputs + turbulence | 0.1225 → 0.1200 | −0.0025 [−0.0039, −0.0008] | 1.06 / 0.90 / 0.93 / 0.94 / 1.12 | 0.14 / 0.00 / 0.21 |

  - A bigger model does not learn the regime by itself: the 2.7M model needs
    nearly the same correction as M4 (b ≈ 0.3), and gains from it.
  - Once a model sees market inputs, regime T stops paying in bits. What is
    left for it to fix is learned from 2020 only: with 2020 held out, b is
    0.00–0.10; with 2020 in the fit, 0.14–0.25. On the best model it costs
    0.0025 bits out of sample.
- **Against the done-when criteria** (best fix vs M4):
  - ratio within 0.9–1.1 in every fifth: met only by returns + turbulence +
    regime T (1.02 / 0.96 / 1.00 / 1.03 / 1.10). M5 inputs + turbulence stops
    at 1.18 in the top fifth. **No model fixes Feb–May 2020** (1.35–1.54
    against M4's 1.66): the crash itself stays under-predicted;
  - top-decile tail reliability improves: yes, most for M5 inputs +
    turbulence (P(|z| > 3) now calibrated; P(z < −2) 8.2% vs 9.9%);
  - Δ in the top fifth rises with no overall loss: yes for every fix
    (0.095 → 0.141–0.157);
  - shuffled-input control loses the improvement: yes.
- **Choice (pending the user, in `config/freeze_proposal.json`):** M5 inputs +
  turbulence at T = 1 as the main model (best Δ, best tails, near-flat regime
  curve), and returns + turbulence + regime T as the calibration-first variant
  without the survivorship-affected implied-volatility input. M4 + regime T and
  2.7M + regime T stay as the returns-only references. Status: M7b done except
  the Covid crash, which the test period (2022 rate shock) will check again.

### M8 — Final numbers and write-up

- **Goal:** a finished result and a talk-ready demo.
- **Done when:** the config is frozen in a commit, the test set (2022+) is
  evaluated exactly once, the LaTeX write-up is done and the demo is polished.
- **Volatility-model benchmark (before the test set is touched).** M7 shows the
  GPT is in effect a volatility and tail-risk forecaster. Compare it with
  standard risk models, scored in the same bits per token:
  - baselines: EWMA with a Gaussian or Student-t shape, GARCH(1,1) with
    Student-t errors, and GJR-GARCH(1,1) with Student-t errors (adds the
    leverage effect: falls raise volatility more than rises), each fitted per
    stock on train only (pooled fit for short series);
  - leverage check on the GPT side: does the large-move head (L3H3 in the M4
    model) attend more to down moves than to up moves of the same size, and
    does the predicted spread rise more after a −2σ day than after a +2σ day?
  - turn each baseline's forecast for day t+1 into probabilities over the 256
    bins (divide by the tokeniser's EWMA σ, integrate the density over each
    bin's z range, clip mass into the end bins);
  - report Δ and bits per return against the same rows as the GPT, with
    date-cluster intervals, plus reliability curves for |z| > 2 and |z| > 3;
  - **done when** one table ranks histogram, EWMA-t, GARCH-t, GJR-GARCH-t, GPT (returns
    only) and GPT with M5 inputs on validation, and the same table is run once
    on test in the final evaluation;
  - framing: if the GPT beats GARCH-t, "a GPT trained on tokens is a better
    risk model"; if it only matches it, "a GPT rediscovers GARCH from raw
    tokens". Both are talk results.
  - **Validation result (2026-12-05, `src/m8_benchmark.py`, `results/m8/`).**
    Baselines fitted per stock on train returns June 2001–2018 (692 of 756
    series; the other 64, too short, use the median parameters), then run
    forward with fixed parameters. Same 540,004 rows for every model; bits per
    return on the 528k-row common subset; intervals resample dates.

    | Model | Δ vs histogram [95%] | vs GARCH-t [95%] | Bits/return | Ratio by turbulence fifth | Top-decile P(z<−2) pred / real |
    |---|---|---|---|---|---|
    | EWMA-normal | −0.010 [−0.021, −0.000] | −0.070 | 1.937 | 0.81 → 1.38 | 0.023 / 0.032 |
    | EWMA-t (ν = 5.1) | 0.052 [0.048, 0.055] | −0.008 | 1.930 | 0.84 → 1.44 | 0.025 / 0.032 |
    | GARCH-t | 0.060 [0.055, 0.065] | — | 1.928 | 0.85 → 1.40 | 0.046 / 0.051 |
    | GJR-GARCH-t | 0.066 [0.061, 0.070] | +0.006 [+0.003, +0.009] | 1.923 | 0.89 → 1.35 | 0.050 / 0.057 |
    | **GPT M4, returns only** | **0.088 [0.083, 0.092]** | **+0.028 [+0.023, +0.034]** | **1.905** | 0.83 → 1.41 | 0.048 / 0.066 |
    | GPT M4 + regime T (M7b) | 0.095 [0.088, 0.103] | +0.035 [+0.027, +0.044] | 1.900 | 0.98 → 1.15 | 0.056 / 0.083 |
    | GPT + M5 inputs | 0.121 [0.112, 0.131] | +0.061 [+0.051, +0.072] | 1.883 | 0.97 → 1.25 | 0.074 / 0.096 |

    - **The GPT on returns alone beats GARCH-t by 0.028 bits per token and
      GJR-GARCH-t by 0.022**, with intervals well clear of zero, using the same
      information (one stock's past returns). On the plan's framing: a GPT
      trained on tokens is a better next-day risk model than GARCH here, not
      just a rediscovery of it.
    - Part of the gap is the shape, not the volatility: the GPT also learns
      the point mass at unchanged closes and the discreteness that parametric
      densities cannot represent. The bits-per-return column excludes
      unchanged closes and still has the GPT ahead (1.905 vs 1.928).
    - **Regime blindness is shared by every univariate model.** GARCH-t and
      GJR-t under-react in turbulent markets as much as the GPT (1.40 and 1.35
      in the top fifth). Only inputs that see the whole market (M5 inputs, the
      regime temperature) flatten it.
    - **Tails:** GARCH-t is close to calibrated in its top decile of tail risk
      (and over-predicts |z| > 3: 3.4% predicted, 2.8% realised); the GPT ranks
      tail risk more sharply but compresses it (|z| > 3: 2.6% vs 3.2%).
    - **Leverage** (`benchmark_leverage.png`; spread the day after a −2σ / +2σ
      day relative to after a calm day, beyond the tokeniser's own EWMA
      update): realised 1.79 / 1.29; GPT M4 1.48 / 1.11; GJR-t 1.22 / 0.91;
      GARCH-t 1.05 / 1.03. The GPT has learned a stronger and better-shaped
      response to its own shocks than either GARCH.
    - Plots: `benchmark_ranking.png`, `benchmark_calibration.png`,
      `benchmark_regime.png` (with the 2019–21 market-wide time series),
      `benchmark_leverage.png`.
- **Chronos comparison (time-series foundation model, zero-shot).** Does a
  general model pretrained on many non-financial series already know what our
  0.82M GPT learned from stocks?
  - Models: Chronos (Amazon; binned tokens, cross-entropy, T5) at tiny (8M),
    mini (20M) and small (46M); base (200M) only if timing allows; large is out
    of reach on this laptop.
  - Leakage check first: confirm from the Chronos paper and dataset card what
    its training corpus contains and up to what date. If it includes stock
    prices from 2019 onwards, the validation comparison is contaminated and
    only the test period (if after its cutoff) counts.
  - Input: the stock's previous 256 values, run twice, once as z (already
    vol-scaled) and once as raw log returns; report both.
  - Output: the next-day distribution mapped onto our 256 z bins, from the
    model's token probabilities where available (sampling as fallback, with
    enough samples that sampling noise is under 0.001 bits).
  - Rows: a fixed random sample of 50,000 validation rows (20,000 for base),
    seeded and saved; the M4 GPT, the histogram and GARCH-t are rescored on the
    same rows. Δ, bits per return and date-cluster intervals as above.
  - Compute (M2 Pro, 19-core GPU, 32 GB): time 1,000 rows per model first,
    then size the sample. Rough expectation: minutes for tiny to small,
    tens of minutes for base; run while nothing else is training.
  - Reading: our GPT ahead means domain pretraining matters for market
    volatility; Chronos level or ahead means the structure is generic, and the
    follow-up is a fine-tune of Chronos-small on our training tokens (optional,
    M9-sized).
  - **Validation result (2026-12-06, `src/m8_chronos.py`, `results/m8/chronos.md`).**
    - Leakage: Chronos pretraining (paper appendix, Table 3) has no stock
      prices. Its only finance-tagged training data is in M4 (daily, hourly,
      monthly, weekly), which ends before 2019, so 2019–21 is clean.
    - Method: Chronos-T5 tiny (8M), mini (20M) and small (46M), zero-shot.
      Context is the previous 256 values. The first decoder step's softmax is
      read directly, with no sampling. Each Chronos token is a point at its bin
      centre × scale, binned with the tokeniser's rule, with a 1e-9 floor per
      bin.
    - Rows: 50,000 validation rows (seed 0, `out/m8/chronos_rows_50000.npy`),
      with the other models rescored on the same rows. Speed on MPS:
      2.5 / 4.5 / 9.5 ms per row.

    | Model | Δ vs histogram [95%] | vs GPT M4 [95%] | Bits/return | Ratio by turbulence fifth |
    |---|---|---|---|---|
    | GARCH-t | 0.059 [0.053, 0.066] | −0.029 | 1.934 | 0.84 → 1.42 |
    | GPT M4 (0.82M) | **0.089** [0.083, 0.094] | — | **1.910** | 0.82 → 1.43 |
    | Chronos-tiny, z | 0.031 [0.023, 0.040] | −0.058 | 1.948 | 0.85 → 1.13 |
    | Chronos-mini, z | 0.037 [0.030, 0.044] | −0.052 | 1.942 | 0.84 → 1.22 |
    | Chronos-small, z | 0.039 [0.032, 0.047] | −0.049 [−0.056, −0.042] | 1.938 | 0.85 → 1.21 |
    | Chronos-small, raw returns | 0.011 [−0.014, 0.033] | −0.078 | 1.968 | 0.75 → 1.46 |

    - **Zero-shot Chronos is well behind:** small on z gets 44% of the GPT's
      Δ, and is 0.020 bits behind even GARCH-t. The gain from tiny to small
      is small (+0.009 bits for 5.5× the parameters).
    - Fed raw returns, Chronos is barely above the histogram. Our
      vol-scaling does most of the work it manages.
    - Chronos on z is flatter across turbulence fifths (top 1.21 vs 1.43), but
      it over-predicts calm-to-middle risk and its tail probabilities are
      noisy (top-decile P(z<−2) 0.056 predicted vs 0.066 realised).
    - Reading: domain training matters. A 0.82M GPT trained on stock tokens
      beats a 46M general model by 0.049 bits per token. Chronos-base (200M)
      not run: about 800 MB to download, left for the user to decide. The
      Chronos fine-tune stays an optional M9 item.
- **Order before the test set:** M7 (including the scaling grid) → M7b (fix
  the under-reaction) → the volatility benchmark above → freeze → one test run.
  The benchmark comes before the freeze so the baselines are scored on 2022+
  in the same single pass.
- **Freeze.** One commit holds, and nothing changes after it:
  - the tokeniser (V=256, clip ±4) and every model to be scored, with their
    checkpoints recorded by path and hash: the M4 GPT (returns only), the best
    M7b fix, the GPT with M5 inputs, and the model size chosen in M7;
  - the fitted baselines: histogram, EWMA-t, GARCH-t, GJR-GARCH-t, and the
    chosen Chronos size (parameters
    fitted on train only);
  - one script, `src/final_test.py`, and the list of outputs it must produce,
    written before it is run.
- **Freeze tooling (2026-12-06, written, test not run).**
  - `out/m8/garch_params.json`: the per-series GARCH-t and GJR-t parameters,
    pooled medians and EWMA-t ν, saved by `m8_benchmark.py fit`. A refit gives
    identical validation forecasts.
  - `config/freeze_proposal.json`: a draft manifest with sha256 of every
    checkpoint and parameter file. Model choices are pending the user. The
    draft (updated after M7b step 2) has five GPTs: M4; M4 + regime T; 2.7M +
    regime T; returns + turbulence + regime T; M5 inputs + turbulence. Regime T
    parameters in the manifest are fitted on all of validation, so their
    numbers in `results/final_val/` (dry run 2026-12-06) are in sample; the
    leave-one-year-out numbers are in the M7b section.
  - `src/final_test.py`: one pass over a split.
    - It checks every hash before scoring.
    - On test it also needs `--unlock-test`, a committed and unchanged
      `config/freeze.json` and script, and no earlier `results/final_test/`.
      A repeat needs `--rerun-reason`, and the first run is kept.
  - Dry run on validation (`results/final_val/`, 5 minutes plus 8 for
    Chronos) reproduces every validation number: M4 Δ 0.0876, GARCH-t 0.0598,
    time gain 0.0368 [0.032, 0.042], M5 0.1205, 2.7M 0.0934, Chronos-small
    0.039.
  - Regime T fitted on all of validation gives 0.0965 and ratios 1.01 → 1.09
    in sample. The out-of-sample figure is 0.0949.
- **One test run (2022+).** `src/final_test.py --unlock-test` scores everything
  in a single pass and writes `results/test/`:
  - the ranking table: Δ against the train histogram, bits per return, both
    with date-cluster intervals, and sign accuracy against always guessing up;
  - the time gain against the shuffled control for the M4 GPT;
  - the M7b calibration table: realised ÷ predicted variance by fifth of past
    market turbulence, for the M4 model, the M7b fix and GARCH-t;
  - tail reliability curves for P(z < −2), P(z > 2) and P(|z| > 3).
- **After the run:** results go into the write-up as they come out, including
  any that are worse than on validation. A bug found after the run may be
  fixed and the run repeated, but the first run's numbers are reported too,
  with the reason.
- **What 2022+ tests:** a rate-hike bear market, a different regime from the
  2020 crash in validation. It is the check that the M7b fix is not tuned to
  March 2020, and that the volatility forecast and the ranking against GARCH
  carry over.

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

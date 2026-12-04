# Plan: a GPT trained on market data

Milestones for the project described in [PROJECT_BRIEF.md](PROJECT_BRIEF.md).
Each milestone has a pass/fail test. Status last updated 2026-12-04.

## Status

| # | Milestone | When | Status |
|---|---|---|---|
| M0 | Repo and toolchain | Days 1–2 | Done, except the data-licence check |
| M1 | ETF data in hand | Week 1 | Done |
| M2 | Tokeniser is correct | Week 2 | Done |
| M3 | End-to-end pipeline on ETFs | Week 2 | Done |
| M4 | Full universe and headline result | Week 3 | Done |
| M4b | Market inputs (side quest of M4) | With M4 | Done |
| M5 | Combining signals and their weights | After M4 | Stage 1 done |
| M6 | Tokeniser sweep: bins, quantiles, clipping | Week 4 | |
| M7 | Scaling, calibration, generation, attention | Week 5 | |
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
    go to stage 2 (one-month target).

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

### M7 — Scaling, calibration, generation, attention

- **Goal:** research questions 3, 4, 5 and 6.
- **Done when:**
  - one loss-vs-parameters plot and one loss-vs-tokens plot, about 4 sizes each,
    using the tokeniser chosen in M6;
  - a reliability plot for large moves, and a temperature T fitted on validation;
  - a stylised-facts panel for real vs sampled paths (tails, autocorrelation of
    returns and of absolute returns);
  - attention maps for at least one head, with an interpretation.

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

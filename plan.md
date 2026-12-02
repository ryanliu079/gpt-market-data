# Plan: a GPT trained on market data

Milestones for the project described in [PROJECT_BRIEF.md](PROJECT_BRIEF.md).
Each milestone has a pass/fail test. Status last updated 2026-12-02.

## Status

| # | Milestone | When | Status |
|---|---|---|---|
| M0 | Repo and toolchain | Days 1–2 | Done, except the data-licence check |
| M1 | ETF data in hand | Week 1 | Done |
| M2 | Tokeniser is correct | Week 2 | Done |
| M3 | End-to-end pipeline on ETFs | Week 2 | Done |
| M4 | Full universe and headline result | Week 3 | Next |
| M5 | Talk demo v1 | Week 3 | |
| M6 | Tokeniser and scaling sweeps | Week 4 | |
| M7 | Calibration, generation, attention | Week 5 | |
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
- **Demo early.** The talk demo only needs one trained model, so build it in
  week 3, not week 6.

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

### M4 — Full universe and headline result

- **Goal:** answer "does it learn anything?"
- **Build:** scale the fetch to a few thousand stocks (about 15M tokens); train
  the ~1M-parameter config with early stopping on validation loss.
- **Done when:** Δ on validation is reported with a bootstrap confidence interval
  and is clearly above the shuffled control; sign-of-move accuracy is reported
  separately.

### M5 — Talk demo v1

- **Goal:** a working version of the temperature demo for the Brasenose talk.
- **Done when:** a notebook samples paths at a chosen T and plots them next to a
  real path.

### M6 — Tokeniser and scaling sweeps

- **Goal:** research questions 2 and 3.
- **Done when:**
  - one table compares V = 64 / 256 / 1024 and quantile bins in common units;
  - one loss-vs-parameters plot and one loss-vs-tokens plot, about 4 sizes each.
- **Stretch:** patching and digits-as-text, which need model changes beyond vocab size.

### M7 — Calibration, generation, attention

- **Goal:** research questions 4, 5 and 6.
- **Done when:**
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

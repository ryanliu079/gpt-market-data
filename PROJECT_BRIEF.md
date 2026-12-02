# Project brief: a GPT trained on market data

Personal vacation project (Dec 2026 – Jan 2027).

**Goal:** learn how LLMs are trained by building one from scratch.
Market data is just an unusual dataset. The questions are about AI, not trading.

---

## 1. Decisions made

- **Path A: pretrain a small GPT from scratch** on tokenised daily returns.
- **Path B (optional, later):** LoRA fine-tune of a small open LLM on news + prices.
  Only if time allows. Text needs a pretrained language model, not one trained from scratch.
- **Daily data only.** No intraday.
- **Runs on a laptop.** CPU or Apple Silicon (MPS) is enough. Use Colab only if scaling up.
- **Data source: LSEG.** I pull it myself with LSEG's Python library (`lseg-data`).
  - Check that the licence allows personal-project use.
  - **Never commit raw LSEG data.** Keep `data/` in `.gitignore`.
- **Not a trading project.** No backtests or PnL needed.

---

## 2. Data

- **Universe:** a few thousand stocks, about 20 years of daily closes.
- **Sanity-check set:** 11 SPDR sector ETFs plus SPY. Use these to test the pipeline first.
- **Size:** about 15M tokens in total (the whole dataset, not the context length).
- Store as Parquet: one file per ticker, or one long table.

---

## 3. Tokenisation (returns → integers)

Raw prices aren't stationary, so tokenise scaled returns instead.

1. **Log return:** $r_t = \ln(P_t / P_{t-1})$
2. **Volatility-scale:** $z_t = r_t / \sigma_t$
   - $\sigma_t$ is a rolling or EWMA standard deviation using **past data only** (up to $t-1$).
3. **Clip:** $z_t \in [-4, 4]$
4. **Bin:** $V = 256$ equal-width bins. Each bin index is a token.

Optional extras:
- A **stock-ID embedding** added to each token, so the model knows which stock it is reading.
- Special tokens: `<BOS>`, plus a gap or missing-day token if needed.

Alternative tokenisers to compare later:
- Different $V$ (64 / 256 / 1024)
- Quantile bins instead of equal-width bins
- **Patching:** 16 returns into one token vector (PatchTST / TimesFM style)
- **Digits as text** (LLMTime style)

---

## 4. Model

- Start from **Karpathy's nanoGPT**. Change only the vocab size and the data loader.
- A decoder-only transformer with causal attention.
- Starting config (about 1M parameters, close to Chinchilla's ~20 tokens/param for 15M tokens):
  - `vocab_size = 256`
  - `n_embd = 128`
  - `n_layer = 4`
  - `n_head = 4`
  - `block_size = 256` (about one trading year of context)
  - `dropout = 0.1`
- **Loss:** standard next-token cross-entropy.
  The softmax over bins gives a full **predictive distribution** for tomorrow's move.

---

## 5. Splits and leakage rules

- Split **by time**. Example:
  - train ≤ 2018
  - validation 2019–2021
  - test 2022+ (**locked**, touch once at the end)
- The volatility scaler uses past data only.
- Log every run, including failures.

---

## 6. Research questions (the AI part)

1. **Does it learn anything?** Compare information gain against a memoryless baseline:
   - $H_0$ = entropy of the token histogram
   - $H_\theta$ = model test cross-entropy (bits/token)
   - $\Delta = H_0 - H_\theta$
   - Expect $\Delta > 0$ from **volatility clustering**, but about zero for the *sign* of the move.
2. **Tokeniser comparison:** which scheme gives the lowest loss per unit of information?
3. **Scaling laws:** sweep model size and data size. Plot loss against parameters and tokens.
4. **Calibration and temperature:**
   - Do big moves happen as often as the model says they will?
   - Fit a single temperature $T$ on validation data (**temperature scaling**).
     The "right" $T$ is the one where the predicted spread matches reality.
5. **Generation:** sample synthetic paths. Do they reproduce the stylised facts?
   - fat tails
   - volatility clustering
   - near-zero autocorrelation of returns
6. **Interpretability:** what do the attention heads attend to? For example, do some heads track recent large moves?

---

## 7. Link to the Brasenose pizza talk

Talk theme: *from the Boltzmann distribution to attention: why LLMs need a temperature.*

- The output softmax **is** a Boltzmann distribution:
  $p_i = e^{z_i/T} / \sum_j e^{z_j/T}$, with logits $z_i$ playing the role of $-E_i$.
- **Demo idea:** sample market paths live at different $T$.
  - Low $T$: flat, boring paths.
  - High $T$: wild swings and fat tails.
- Hook: words and returns both become tokens, and the transformer only ever sees vectors.
  You don't need words to train an LLM.

---

## 8. Plan

| Week | Task |
|---|---|
| 1 | Run nanoGPT on Shakespeare; pull ETF data from LSEG |
| 2 | Tokeniser + train on ETFs (pipeline check) |
| 3 | Scale to thousands of stocks; info-gain test |
| 4 | Tokeniser comparison + scaling sweep |
| 5 | Calibration, temperature, generation, attention |
| 6 | Write-up (LaTeX) + talk demo; optional Path B |

---

## 9. Suggested repo layout

```
llm-market-data/
├── PROJECT_BRIEF.md
├── data/            # raw + tokenised (gitignored)
├── src/
│   ├── fetch_lseg.py
│   ├── tokenise.py
│   ├── model.py     # from nanoGPT
│   ├── train.py
│   └── evaluate.py
├── notebooks/
└── results/
```

**Suggested first task for Claude Code:** set up the repo, write `fetch_lseg.py` for the ETF set and `tokenise.py`, then train the smallest model end to end.

# Wealth Portfolio Risk & Rebalancing Model

A risk and rebalancing model for a balanced private-wealth portfolio, built
in Python (Pandas, scikit-learn) from public market data only. The project
asks three questions a wealth manager actually has to answer:

1. **How often should this portfolio be rebalanced?**
2. **How much risk is it carrying right now — and is a rough month likely next?**
3. **Should the target mix itself change?**

Every conclusion is tied to a decision rule stated *before* the results were
computed, and the findings are reported as found — including where the
machine-learning layer adds only a thin edge over a naive baseline.

## The portfolio

A hypothetical balanced portfolio of eight ETFs, $100,000 starting value:

| Ticker | Holding | Weight | Role |
|---|---|---|---|
| SPY | S&P 500 | 20% | Core US equities |
| QQQ | Nasdaq-100 | 10% | US growth / tech tilt |
| EFA | MSCI EAFE | 10% | Developed international equities |
| EEM | MSCI Emerging Markets | 5% | Emerging markets equities |
| AGG | US Aggregate Bond | 25% | Core bonds / ballast |
| LQD | Investment Grade Corporate Bond | 10% | Corporate credit |
| GLD | Gold | 10% | Diversifier |
| VNQ | US Real Estate (REITs) | 10% | Real estate |

## Method

1. **Setup** — target portfolio defined and validated in Pandas.
2. **Data** — daily prices via yfinance, cached locally (2016–2026 for the
   core model; 2006–2026 total-return data for the allocation review).
3. **Backtest** — monthly vs quarterly rebalancing, buy-and-hold as control;
   scored on ending value, CAGR, volatility, Sharpe, max drawdown, drift,
   and turnover at a 0.10% trading cost.
4. **Risk analytics** — correlations, rolling volatility, drawdown,
   historical VaR/CVaR, per-asset scorecard, allocation drift over time.
5. **ML layer** — Logistic Regression and Random Forest predicting whether
   the next 21 trading days will be a high-volatility regime, from lagged
   features only (no look-ahead), time-based 70/30 split, benchmarked
   against a persistence baseline and a "never high-vol" floor.
6. **Decision output** — a drift table and a one-page decision card
   combining drift with the ML probability, under pre-stated action rules.
7. **Package** — results document and CSVs generated from computed values.
8. **Allocation review** — candidate mixes tested against the current
   target on 20 years of total-return data, across six market regimes,
   under a pre-stated adoption rule.

## Key findings (run of Nov 20, 2026; data through Nov 20)

- **Quarterly rebalancing is the model's approach.** It beat monthly on
  ending value ($182,029 vs $180,127) and Sharpe (0.608 vs 0.597) with
  ~38% less turnover (0.78 vs 1.26). Buy-and-hold returned more ($210,281)
  but drifted 17.3 points off target into a riskier portfolio — rebalancing
  is risk discipline, not a return enhancer.
- **Risk profile:** max drawdown −24.1%; daily VaR 95% −1.02%, CVaR 95%
  −1.62%. The eight holdings behave like roughly four bets: equities
  correlate 0.82–0.93 with each other, the two bond funds 0.85, and gold
  (≤0.31 against everything) is the true diversifier.
- **The ML layer earns a thin edge, reported honestly.** Logistic
  regression AUC 0.658 vs the persistence baseline's 0.638; the Random
  Forest underperforms at its default threshold. Volatility clustering
  does most of the work — the model adds a measured probability, not a
  dramatic improvement.
- **Per-asset (price returns):** QQQ was the decade's engine (Sharpe
  0.838); VNQ the weakest holding (0.178) with equity-level volatility.

## A live prediction, graded

On Nov 13, 2026 the model read trailing volatility at 13.0% (cut-off
10.3%) and put the probability of a high-volatility month at 69% —
risk call: **ELEVATED**. The following week was the S&P 500's worst since
April 2025; by Nov 20 trailing volatility had risen to 15.0% and the
model's probability to 85%. Graded at the Dec 8 rerun, with 15 of the
window's 21 trading days elapsed: volatility never settled — trailing
vol reached 15.5%, still roughly half again the cut-off, and the
remaining days cannot mathematically pull the window's realised
volatility back below the high-vol threshold. **The call was right:**
the regime the model predicted is the regime that happened.

## Should the mix change? (allocation review, Nov 24, 2026)

Four candidate mixes — a VNQ trim, a bond simplification (LQD folded into
AGG), a gold upweight, and all three combined — were tested against the
current target on 2006–2026 total-return data (so dividends and coupons
count) across six regimes: the GFC, the recovery, the late-cycle bull,
COVID, the 2022 rate shock, and 2023–2026. Adoption required beating the
current mix on full-window Sharpe, in a majority of regimes, with no
materially worse drawdown.

All four candidates passed, the combined mix most strongly (best Sharpe
in five of six regimes, +0.05 to +0.09 over the current mix) — at a
consistent cost in long, calm recoveries, the one regime the current mix
wins. **Decision: keep the current mix.** The edges were modest, and the
review's purpose was to make the target a *tested* choice rather than an
inherited one.

## Limitations

- Steps 1–7 use unadjusted closes, so dividends and coupons are excluded
  and total returns — especially for the bond funds — are understated.
  The allocation review (Step 8) uses adjusted, total-return prices.
- The backtest is one historical path. The sub-period analysis in Step 8
  is the partial remedy; it cannot create paths that did not happen.
- Taxes depend on account type and tax lots, which the model cannot see;
  turnover is the proxy.
- The ML test years were calmer than the training years, which flatters
  naive baselines on accuracy — one reason AUC, not accuracy, is the
  headline metric.

## Running it

```bash
conda env create -f environment.yml
conda activate wealth-portfolio-risk
jupyter lab   # open model.ipynb and Run All
```

The notebook downloads its own data from yfinance on first run and
caches it under `data/`; results are written to `output/`.

## Project structure

- `model.ipynb` — the full model, Steps 1–8
- `model.py` — the Step 1 setup as a plain script
- `environment.yml` — the conda environment
- `data/` — cached price files (public data)
- `output/` — generated results document and CSVs

---

*An educational modelling project using public data and a hypothetical
portfolio. Not investment advice.*

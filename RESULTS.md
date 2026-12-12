# Wealth Portfolio Risk & Rebalancing Model - Results

Data: daily prices, 2016-11-16 to 2026-12-07 (2527 trading days), yfinance.
Target portfolio: SPY 20%, QQQ 10%, EFA 10%, EEM 5%, AGG 25%, LQD 10%, GLD 10%, VNQ 10%.
Starting value $100,000; trading cost 0.10% on traded amount; unadjusted closes (dividends not modelled).

## Backtest - quarterly rebalancing selected
Quarterly beat monthly on ending value ($187,796 vs $186,013)
and Sharpe (0.634 vs 0.623) with lower turnover
(0.78 vs 1.27). Buy-and-hold returned more
($220,085) but drifted 17.3%
off target at higher volatility - it stopped being the target portfolio.
Rebalancing is risk discipline, not a return enhancer.

## Risk analytics (quarterly portfolio)
- Max drawdown -24.1%; daily VaR 95% -1.02%, CVaR 95% -1.61%.
- Drift over the decade: the portfolio stayed close to target between quarterly resets;
  the worst single-asset drift was 5.42%.

## ML layer - predicting a high-volatility month
Logistic Regression and Random Forest, trained on lagged features only (no look-ahead),
time-based 70/30 split, against a persistence baseline. Logistic regression edges the persistence baseline on AUC (0.654 vs 0.627) - a real but thin edge.
Volatility clustering does most of the work; the ML layer adds a measured probability,
not a dramatic improvement - reported as found.

## Current decision (as of 2026-12-07)
- Largest drift: AGG +1.08 pts from target.
- Trailing 21-day vol 15.5% vs high-vol cut-off 10.2%;
  P(high-vol next 21 days) 84% (logistic regression).
- Drift call: HOLD - drift is within tolerance; the quarterly cadence is doing its job.
- Risk call: ELEVATED RISK - a high-vol month is likely. If a rebalance is due, do not defer it; check drift weekly until vol settles.

## Limitations
One historical path (2016-2026); unadjusted prices understate total return; taxes depend on
account type and tax lots, which the model cannot see (turnover is the proxy); the ML test
years were calmer than the training years, which flatters naive baselines on accuracy.

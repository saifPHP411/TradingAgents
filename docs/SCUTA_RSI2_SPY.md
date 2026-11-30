# SCUTA RSI(2) on SPY

The published rules reproduced a positive net historical return on daily SPY. In the study's 2010–2026 holdout, they earned 3.07% annualized at the reported cost and 2.54% at twice that cost. Win rate was 69.23% at the reported cost and 67.83% at twice that cost, below the 75% project threshold. The holdout Sharpe was also lower than SPY buy-and-hold, and the exposure-matched comparison was inconclusive. Status: research candidate.

## Run the backtest

From the repository root with Python 3.11 or newer:

```sh
python tradingagents/research/scuta_rsi2.py --include-trades --out scuta-rsi2-results.json
```

The runner downloads daily USD SPY bars from Yahoo Finance and requires all 8,516 sessions from 1993-01-29 through 2026-11-27. For a rerun with a saved raw chart response, pass `--yahoo-json path/to/spy.json`. The [chart endpoint](https://query1.finance.yahoo.com/v8/finance/chart/SPY?period1=728265600&period2=1795824000&interval=1d) is also recorded in the result. Baseline snapshot SHA-256: `ce6f41a84719f25e9807fa500f61bd06accc2f57b5f5287504ca374c6d5f182f`. Yahoo output can vary slightly across requests. A second download reproduced the trade counts and the rounded headline rates.

## Rules and accounting

- Enter at the next session's open when the daily close is above SMA(200) and Wilder RSI(2) is below 10. Exit at the next open after a close above SMA(5).
- Use Yahoo's adjusted close and multiply the unadjusted open by adjusted close divided by unadjusted close. This applies the same corporate-action adjustment to both prices.
- Start each window with $10,000 in cash, with indicator history and the last pre-window close signal available for the first open. Hold one long position using available cash and fractional shares, with no leverage or cash yield. Deduct modeled commission and slippage at each fill. An open position at the end is marked at the last close.
- Mark equity at each session's close. Buy-and-hold starts at the first close with no modeled fees. Sharpe uses daily returns, 252 sessions per year, and a zero risk-free rate. Profit factor is gross winning trade returns divided by absolute gross losing trade returns, after costs.

## Results

| Window | Cost per side | Closed trades | Win rate | Profit factor | CAGR | Max drawdown at daily closes | Sharpe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full study, 1993-01-29 to 2026-10-14 | 0.03% | 265 | 73.58% | 2.53 | 4.21% | −14.94% | 0.67 |
| Development, through 2009 | 0.03% | 122 | 78.69% | 3.76 | 5.35% | −7.80% | 0.86 |
| Holdout, 2010-01-04 to 2026-10-14 | 0.03% | 143 | 69.23% | 1.86 | 3.07% | −14.94% | 0.49 |
| Same holdout, double cost | 0.06% | 143 | 67.83% | 1.69 | 2.54% | −15.02% | 0.41 |
| Same holdout, higher cost | 0.10% | 143 | 67.83% | 1.48 | 1.84% | −15.48% | 0.31 |
| Same holdout, stress cost | 0.20% | 143 | 62.24% | 1.05 | 0.12% | −18.03% | 0.05 |
| 2020-01-02 to 2026-10-14, within the holdout | 0.03% | 62 | 70.97% | 2.41 | 4.51% | −8.79% | 0.76 |
| SPY buy-and-hold, holdout | 0 | — | — | — | 14.09% | −33.72% | 0.86 |

At 0.03% per side, the full-period $10,000 grew to $40,101.01, compared with $40,100.81 in the study. The closed-trade equity drawdown reproduced the study's −10.31%, while daily closing equity fell −14.94%. Buy-and-hold returned 10.83% annualized with a −55.19% full-period drawdown. The strategy held SPY over 10.52% of the full study and 11.66% of the holdout. In the 31 sessions after the study cutoff, the strategy lost 1.93% across three closed trades at the 0.03% cost. That period included a trade entered on October 15 from the previous close's signal.

### Exposure-matched comparison

In the holdout, compare daily strategy returns to a daily rebalanced mix of 11.66% SPY and the rest in zero-yield cash, with no modeled costs for the mix. The annualized arithmetic excess return was +1.54 percentage points at 0.03% per side, with a 95% block-bootstrap interval of −0.76 to +3.73 points. At 0.06% per side, the excess was +1.02 points, with an interval of −1.24 to +3.18 points. The intervals use 5,000 circular resamples of 20-session blocks to retain short-run dependence. Both include zero. The exposure is matched to observed holdout exposure for this diagnostic, and the control does not match the strategy's trend regime.

The report tests the PDF's fixed rules on SPY. The study's rule hash identifies a rules file, but the PDF provides no independently verifiable timestamp of that file before the holdout. The backtest models commissions and slippage as fixed rates, with no taxes or idle-cash interest. This code is a historical study. SPY results leave Bybit perpetual performance untested.

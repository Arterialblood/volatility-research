# Volatility factors & rough volatility

This repository contains two lines of research. The Python studies examine variance forecasts and option pricing. The R project uses volatility as a stock-selection signal.

## Rough volatility in Python

[Research overview](rough-volatility/) · [Papers and data sources](rough-volatility/references/)

| Question | Experiment |
| --- | --- |
| Does roughness add information to HAR? | [Forecast realized variance from historical observations](rough-volatility/roughness/forecast.py) |
| How does the implied smile respond to shocks? | [Simulate skew dynamics](rough-volatility/roughness/skew.py) · [Results and assumptions](rough-volatility/roughness/) |
| Does calibration transfer to unseen SPX maturities? | [Compare pricing models](rough-volatility/benchmark/) · [Check grid sensitivity](rough-volatility/benchmark/stress.csv) |

On one SPX snapshot, quadratic rough Heston led on the coarse grid and lost that lead on refinement. The pricing exercise and the historical forecasting exercise use different samples and answer different questions.

The pricing scripts run with the included inputs. The empirical forecasts require an external course dataset. Each experiment links to its run instructions and saved results.

## Equity volatility factors in R

Start with the [GARCH volatility calculation](R代码/GARCHVOL.R), then explore the [factor construction and backtest scripts](R代码/) for idiosyncratic volatility, portfolio performance and market regimes.

[Browse the quantitative finance portfolio](https://github.com/Arterialblood/quant-research-portfolio)

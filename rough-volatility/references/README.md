# Research inputs

| Paper | Application |
|---|---|
| [Volatility is rough](https://arxiv.org/abs/1410.3394) | Scaling estimates and finite-history predictor in roughness/forecast.py |
| [A Simple Approximate Long-Memory Model of Realized Volatility](https://doi.org/10.1093/jjfinec/nbp001) | Daily, weekly and monthly HAR baseline, adapted to log variance |
| [Pricing under rough volatility](https://doi.org/10.1080/14697688.2015.1099717) | Rough Bergomi simulations and forward variance shocks |
| [Deep calibration of the quadratic rough Heston model](https://arxiv.org/abs/2107.01611) | Equations 2.1–2.2 only. The benchmark uses direct simulation and least squares. |

## Data

[SPX close, 15 September 2005](spx_atm.csv) reproduces the seven rounded, SVI-smoothed inputs embedded in pricing.py and valuation.py. IV is the square root of variance. Divide the log-strike variance slope by twice IV for the IV slope. Overnight excluded.

The original coursework panel realized_variance_stocks_20261030.csv is excluded from redistribution. Supply ISO date, symbol, rv5 (five-minute realized variance), rk (realized kernel variance), open_price and close_price. Keep both variance proxies in consistent units.

The synthetic smile and SSR data come from skew.py and dynamics.py. No option feed is needed.

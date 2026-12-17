# Does roughness add information to HAR?

Run with Python 3, numpy, scipy and pandas from this directory.
Run python forecast.py /path/to/realized_variance_stocks_20261030.csv for the empirical study. The input is the original course data, excluded from this archive. Required columns are date (ISO), symbol, rv5 and rk. Run python skew.py independently for synthetic pricing. The CSVs contain the results from both runs.

## Pricing | a separate risk-neutral experiment
Bergomi, Smile Dynamics IV (2009), links skew decay to smile dynamics. Test only the maturity profile here. No realized SSR or SPX/VIX joint calibration is inferred.

Use a rough Bergomi specification, flat forward variance 0.04, vol of vol 1.3 and correlation -0.7. Simulate the normalized power kernel with an exact final cell and cell averages elsewhere, compensating for discrete variance. Integrate out the independent price driver, invert Black prices and difference IV at log strikes ±0.005. Each grid uses 12 independent batches of 4,096 paths including antithetics. The zero vol-of-vol and zero correlation check recovers 20% flat IV.

| H | Steps per quarter | 1/48 year skew | 1 month | 3 months |
|---|---:|---:|---:|---:|
| 0.10 | 96 | -0.821 | -0.523 | -0.339 |
| 0.10 | 192 | -0.896 | -0.539 | -0.347 |
| 0.50 | 96 | -0.199 | -0.218 | -0.219 |
| 0.50 | 192 | -0.213 | -0.222 | -0.221 |

The rough case generates a steeper short end. At H=0.1 the shortest skew changes by 0.075 on refinement, exceeding its fine-grid batch standard error of 0.015. Refine further before calibration. The two H values are scenarios chosen independently of historical estimates. No option quotes were used. AI-assisted implementation and analysis.

## Dynamics extension | run python dynamics.py
Question: if spot moves, how much does the volatility at the *new* ATM strike move relative to the smile slope? In a constant-rate homogeneous model the moving ATM response is zero for a sticky-moneyness smile and equals the skew for a frozen strike surface. These give SSR benchmarks 0 and 1. They are conventions, not bounds.

We define SSR as instantaneous ATM IV regression beta on log spot divided by ATM log-strike skew. We adapt the state shift to a rough forward variance curve. At inception, perturb log forward variance at u by b times rho eta sqrt(2H) u^(H-1/2) / sqrt(v0), from projecting the variance driver on log spot. Use cell averages to integrate the singularity. Keep normalized strike 1, use identical shocks for both signs and divide the IV difference by 2b. Halve b from 1e-4 to 5e-5. The singular first cell makes grid checks important.

For the denominator differentiate the conditional call at strike 1. IV skew equals (Black digital minus model digital) / Black vega at unit forward. Check the digital with a call spread of width 0.002 and compare skew against a direct IV difference. Take the ratio of batch means and estimate its standard error from the linearized paired residuals. SE measures simulation error only.

| H | 768 steps per quarter | ATM skew | beta | SSR ± 1 SE |
|---|---|---:|---:|---:|
| 0.1 | 1 month | -0.539 | -0.891 | 1.654 ± 0.014 |
| 0.5 | 1 month | -0.225 | -0.450 | 1.997 ± 0.006 |

For H=0.1 the one-month SSR moved from 1.651 to 1.654 when refining 192 to 768 steps. At 1/48 year it moved from 1.743 to 1.667. Avoid short-end precision claims. At one month a local +1% log spot shock implies roughly -0.89 volatility points for H=0.1 under the regression projection. This is a model sensitivity, not a forecast of realized IV. No market calibration or empirical SSR is claimed.


# Does roughness improve out-of-sample performance?
Bohong Wang | Research benchmark | December 2026

## What the two experiments can identify
The pricing test asks whether a four-parameter fit transfers to unseen maturities on one historical SPX surface. The forecasting test asks whether return histories add information to log-HAR on individual stocks. These are distinct samples and probability measures. They do not measure whether the best pricing parameters predict future SPX variance.

## Run
Tested with Python, numpy 2.3.5, scipy 1.17.0, pandas 2.2.3. Run in this folder.
    
    export OPENBLAS_NUM_THREADS=1
    python pricing.py
    python stress.py
    python forecast.py /path/to/realized_variance_stocks_20261030.csv

Pricing inputs are embedded. For forecasts use the original course file (not redistributed), columns date, symbol, open_price, close_price, rv5. Outputs include signed errors in stress.csv, all fit parameters and timings in pricing.csv, stock-level validation choices and paired daily losses. Timing depends on hardware.

## Pricing design
SPX close 15 Sep 2005. These are SVI-smoothed historical ATM summaries. Exclude the overnight observation. Use rounded month labels. Convert variance skew to IV skew by dividing by twice ATM IV. Price targets are Black-implied normalized ATM calls reconstructed from those same levels. This reweights maturities and adds no independent prices. There are no raw bid-ask quotes or wings.

Fit 1, 3, 6, 15 months. Test 2 and 9 months for interpolation and 21 months for extrapolation. Minimize equal sums of squared errors scaled by 0.01 for IV and 0.10 for log-strike IV slope. Estimate slope by a centered difference at ±0.01. Use three scrambled Sobol seeds with antithetics, 4096 paths per fit, four time steps per month, common draws within optimization. Repeat valuation with independent draws. Stress uses four new 8192-path batches per grid shared across fitted seeds. Pool squared errors across three test maturities and three calibrations before taking the square root. Repeated seeds check numerical sensitivity only.

- Heston: initial vol s, long-run vol l, vol of vol and correlation. Fixed mean reversion 3. Full truncation Euler. Negative pre-truncation frequency is reported.
- Rough Bergomi: forward variance l²+(s²-l²)exp(-3t), vol of vol and correlation. H=0.1. Cell-average kernel with discrete variance compensator. This kernel approximation differs from the earlier hybrid SSR study and misses intrastep variance.
- Quadratic rough Heston: Rosenbaum & Zhang (2021), https://arxiv.org/abs/2107.01611 eqs. 2.1–2.2. Direct Volterra Euler with cell-averaged fractional kernel and common price/state shock. Free s,l,eta,alpha. Fix a=1, c=0.3s², b=sqrt(0.7)s, lambda=1.5, theta0=b-sqrt(l²-c). Here l is the deterministic target scale. Cap positive Z-b at 2 as a tail safeguard. This restriction and the coarse grid can bias results. No neural calibration or VIX instruments.
- Normalize each simulated forward to one. Inspect mart_error before normalization. Coefficients near bounds, especially rBergomi correlation, suggest weak identification. No global optimum guarantee.

## Recommendation
Held-out IV RMSE in volatility points at 4/32 steps per month: Heston 0.466/0.431, rough Bergomi 0.289/0.253, QRH 0.183/0.567. Repricing with a finer grid reverses the QRH advantage. Use rough Bergomi as the next pricing benchmark for this snapshot. Refit QRH on finer grids and test multiple dates before attributing the result to the model. The same seeds generate different paths across dimensions. Numerical errors and parameter identification remain confounded.


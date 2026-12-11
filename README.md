# Diebold–Li Yield Curve Forecast: AI Extension

Replicating Diebold & Li (2006) on U.S. Treasury yields (FRED), extended with
LLM sentiment (FOMC) and gradient boosting.

## Key results

Each backtest makes one 12-month-ahead forecast of the Treasury curve (3m to 10y)
from a fixed origin, then scores it against realized yields. Three forecasts are compared:

- **Random walk**: no change from the origin month (the standard benchmark).
- **Diebold-Li baseline**: Nelson-Siegel factors (λ = 0.0609) forecast with AR regressions.
- **Diebold-Li + XGBoost**: the baseline plus a predicted error, trained only on errors realized
  by the origin. The **beta-error** model corrects the three factors (the base correction);
  the **yield-error** model corrects each maturity directly. Each has six configurations
  (depth 2 or 3, 100/150/200 trees, learning rate 0.05); results below average all six.

### Summary by backtest window

RMSE in basis points, averaged over the 8 maturities. Lower is better.

| Window | Origin | Random walk | Diebold-Li | + XGBoost beta-error | + XGBoost yield-error | Beta-error vs Diebold-Li |
|---|---|---:|---:|---:|---:|---:|
| 2008 financial crisis | Aug 2008 | 115 | 151 | **74** (66–77) | 87 (80–92) | **51% better**, 8/8 maturities |
| 2014 recovery | Dec 2013 | 20 | 50 | 38 (30–48) | **18** (15–22) | 25% better, 6/8 |
| 2017 low volatility | Dec 2016 | 31 | **29** | 57 (53–62) | 34 (32–35) | 98% worse, 0/8 |
| 2019 policy pivot | Dec 2018 | 66 | **47** | 63 (59–66) | 65 (63–66) | 35% worse, 2/8 |
| 2020 COVID shock | Feb 2020 | 75 | 69 | **51** (40–64) | 58 (53–64) | 25% better, 8/8 |
| 2022 rate hikes | Dec 2021 | 234 | **232** | 237 (218–255) | 256 (252–263) | 2% worse, 0/8 |
| 2025 holdout | Sep 2025 | **41** | 56 | 59 (54–65) | 73 (67–82) | 5% worse, 1/8 |

Ranges in brackets are the best and worst of the six XGBoost configurations.

![RMSE by backtest window](backtesting/figures/rmse_by_scenario.png)

### What the backtests show

- **2008 is the strongest case for the correction.** The Diebold-Li baseline kept forecasting
  rising short rates while the Fed cut to zero, missing the 3-month yield by about 200 bps.
  The beta-error correction roughly halves the error at every maturity and also beats the random walk.
- **2020 is a qualified win.** The beta-error correction beats Diebold-Li at all eight maturities,
  but it does so by pulling the short end far down: its mean forecast for the 3-month yield reaches
  about -1% by early 2021 (every configuration goes below -0.7%). The 2008 correction also dips
  below zero (to between -0.2% and -0.6%). The models are not constrained by the zero lower bound.
- **In calm years the correction hurts.** In 2017 the beta-error model shifted the whole curve
  down while rates rose, doubling the baseline's error. In 2019 it erased the baseline's
  advantage at the short end. The yield-error model was close to the baseline in 2017 and best
  of all in 2014.
- **No model anticipated the 2022 hikes.** All forecasts miss by 150 to 300 bps; the correction
  does not learn a hiking cycle that has no precedent in its training window.
- **The 2025 holdout is the one untouched test, and no model beats the random walk there.**

Taken together, the correction helps in easing shocks (2008, 2020), where the baseline's
mean reversion is most wrong, and is neutral to harmful otherwise. With one forecast origin
per window, these are case studies, not a statistical test.

### Error by maturity

![RMSE by maturity](backtesting/figures/rmse_by_maturity.png)

The beta-error correction moves the level of the whole curve together, so its gains and
losses tend to be similar across maturities. The yield-error model can help at one end of the
curve and hurt at the other (2020: better at the short end, worse at 7y and 10y).

### Forecast paths: 2008, 2017, 2020 and 2022

![Forecast paths](backtesting/figures/forecast_paths.png)

### Reproducing

The figures and tables are built only from the committed results in `backtesting/results/`:

```bash
python backtesting/make_readme_figures.py
```

This writes `backtesting/figures/*.png`, `backtesting/results/readme_summary.csv` and
`backtesting/results/readme_rmse_by_maturity.csv`. The underlying results come from
`backtesting/backtest_baseline.py` (baseline and random walk), the training and correction
scripts in `main_model/`, and `backtesting/backtest_ml.py` (scoring the XGBoost versions).

## Folders

- data/: yield data
- explore/: notebooks for testing
- main_model/: final model code

## Other Folders

- gitignore/: what Git shouldn't upload to Github (.env/: your viru) (**pycache**/: junk that regenerates every run) (.ipynb_checkpoints/: autosave backups jupyter)
- Requirements.txt/: libraries that are used for this project

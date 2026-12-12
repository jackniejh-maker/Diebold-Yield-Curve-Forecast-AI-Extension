# Alternative error-correction models

Jupyter notebooks that build the alternative models listed in the model-analytics project
description and compare them with the existing XGBoost beta-error and direct yield-error
corrections. Every model is evaluated **out of sample** on identical origins, targets, features
and scoring.

| notebook | contents |
|---|---|
| `00_reference_models.ipynb` | no correction, horizon-mean intercept, the six production XGBoost configurations (beta and direct yield) |
| `01_linear_models.ipynb` | OLS, Ridge, Lasso, Elastic Net, MultiTask Elastic Net, horizon-interaction variants; coefficients and Lasso selection stability |
| `02_nonlinear_models.ipynb` | Random Forest, Extra Trees, linear and RBF SVR, MLP (Optuna-tuned); permutation importance |
| `03_gam.ipynb` | pygam GAMs (plain and with an extra L2 penalty); partial-effect plots and effective degrees of freedom |
| `04_time_series_error_models.ipynb` | residual diagnostics (ACF, Ljung-Box, ARCH, tails); direct AR, iterated ARMA(1,1), iterated VAR, direct VAR / VARX, XGBoost with realized-error lags |
| `05_cross_sectional_models.ipynb` | PCA of the error curves; target-PCA + Ridge / XGBoost, reduced-rank Ridge, PyMC Bayesian pooling across maturities |
| `07_feature_augmentation.ipynb` | adds each `model_analytics` candidate-feature group (and a noise placebo) to Ridge, XGBoost, Extra Trees and `var_direct`, compared with each model's own base |
| `06_model_comparison.ipynb` | all models together: RMSE / MAE / bias, by maturity and horizon, curve level / slope / curvature errors, win rates, Diebold-Mariano (HAC), block bootstrap, Holm, Clark-West, Model Confidence Set, regimes, forecast combinations |

`common.py` holds the shared walk-forward engine and `evaluation.py` the metrics and tests.

## Protocol

* **Data and features:** `data/MLdatabase.csv` and `data/MLyielddatabase.csv`, with the feature lists
  imported from `main_model/train_error_models.py` and `main_model/train_yield_error_models.py`. Lagged
  realized errors (notebook 04) use only errors whose target date is on or before the origin.
* **Training rule:** at origin *O*, train on rows with `target <= O` and predict all 12 horizons of *O*,
  the rule the production scripts use.
* **Windows:** screening = every origin from 2008-01 to 2020-12 (156 origins). Holdout = origins from
  2022-01. The 2021 origins are left out so no screening target date reaches the holdout period.
  **Everything committed here is screening-window output.** The holdout has not been looked at.
* **Tuning:** hyper-parameters are re-tuned once a year inside the training window, on purged
  time-ordered folds (`common.purged_folds`), and models are re-fitted every month. The XGBoost
  references use the production parameters without tuning.
* **Scoring:** yield-space errors in basis points against **actual** Treasury yields. Beta-error
  predictions are mapped to maturities with the fixed Nelson-Siegel loadings (the baseline yield
  forecast equals `forecast_beta @ loadings`), so both families carry the NS fitting residual.
* **Inference:** per-origin losses. Newey-West lag 12, moving blocks of 12 origins.

## Headline screening results (RMSE in bps, all horizons and maturities)

The comparison is against `yield:xgb_d2_n100`. The interval is a 95% moving-block bootstrap of the
RMSE difference.

| model | RMSE | skill vs none | win rate | 95% CI of diff | DM p | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| yield:var_direct (Ridge on realized lags of all 8 maturity errors) | 54.6 | 23.0% | 0.63 | [-14.2, -0.6] | 0.04 | 1.00 |
| combo: equal-weight one model per family | 55.9 | 21.1% | 0.67 | [-10.8, -1.6] | 0.02 | 1.00 |
| yield:extra_trees | 56.0 | 20.9% | 0.49 | [-11.3, 1.7] | 0.12 | 1.00 |
| yield:ar_direct | 57.2 | 19.2% | 0.60 | [-12.0, 1.9] | 0.18 | 1.00 |
| beta:xgb_lags (XGBoost + realized-error lags) | 57.2 | 19.2% | 0.58 | [-8.2, -1.6] | 0.02 | 1.00 |
| yield:target_pca1_xgb | 58.0 | 18.1% | 0.70 | [-6.5, -1.6] | 0.01 | 0.77 |
| yield:random_forest | 58.5 | 17.3% | 0.51 | [-7.5, 1.5] | 0.18 | 1.00 |
| yield:gam_shrunk | 60.3 | 14.8% | 0.49 | [-6.8, 5.6] | 0.59 | 1.00 |
| beta:xgb_d2_n100 (production, beta) | 60.6 | 14.4% | 0.51 | [-7.6, 2.2] | 0.57 | 1.00 |
| **yield:xgb_d2_n100 (production, direct)** | **62.1** | 12.3% | | | | |
| yield:multitask_elastic_net | 63.9 | 9.8% | 0.41 | [-3.3, 8.4] | 0.58 | 1.00 |
| yield:ridge | 64.2 | 9.3% | 0.44 | [-3.0, 8.7] | 0.52 | 1.00 |
| yield:no_correction (Diebold-Li baseline) | 70.8 | 0.0% | 0.31 | | | |

What the screening suggests, to be treated as hypotheses until the holdout confirms them:

1. **Temporal structure is the biggest untapped source.** Realized-error lags alone (`var_direct`,
   `ar_direct`) match or beat every feature-based model, and adding them to XGBoost (`xgb_lags`) helps.
   At *k* = 1 the production XGBoost is *worse* than no correction (29 vs 22 bps), while `ar_direct`
   improves on it (20 bps). Short-maturity errors fail Ljung-Box at *k* = 1, and so do the corrected
   XGBoost residuals.
2. **The edge over linear models is from nonlinear trees generally, not boosting.** Random Forest and
   Extra Trees beat XGBoost. Ridge, MultiTask EN and the shrunk GAM land between no correction and
   XGBoost. Heavy shrinkage is always selected, so the linear signal is weak.
3. **The error curve is very low-dimensional.** One principal component explains 92% of the error
   variance (two explain 99%). Predicting only that one component with XGBoost (`target_pca1_xgb`) beats
   the eight-model direct XGBoost at 70% of origins.
4. **No improvement survives a multiple-testing correction.** With 67 models compared on one window,
   the smallest Holm-adjusted p-value for an improvement over the direct XGBoost is 0.77, and the 10% Model Confidence Set keeps 39 of 68 models
   (including no correction). The window has only 156 overlapping origins.
5. **Unshrunk models overfit.** OLS, the plain GAM (its linear parts are unpenalized) and the PyMC
   pooled model (shrinkage learned from the in-sample likelihood, refitted only yearly) are all worse
   than no correction.

## Do the `model_analytics` candidate features help? (notebook 07)

`features/export_features.py` runs the feature cells of `model_analytics/additional_feature_screen.ipynb`
unchanged on the cached `data/external` files. I used its timing and vintage rules as they are. There
were 84 augmented-vs-base comparisons on the same 156 screening origins. Results are in bps of RMSE
change (negative = better):

| feature group | yield Ridge | yield XGB | beta XGB | yield Extra Trees | yield var_direct |
|---|---:|---:|---:|---:|---:|
| priority (realized-error lags, `ar_move_*`) | **-5.5** | **-4.2** | **-3.5** | +1.4 | +1.8 |
| sentiment_dynamics | -3.0 | -0.4 | -1.4 | +0.4 | +0.4 |
| curve_shape | +1.1 | -1.0 | -1.5 | +1.0 | +1.3 |
| real_activity / global_supply | +7.8 / +7.4 | +1.3 / +6.0 | -0.4 / +2.4 | +0.4 / +4.0 | +20.0 / +10.8 |
| all groups (81 features) | -1.7 | +1.3 | +0.6 | -0.7 | +8.0 |
| noise placebo | -0.1 | -0.1 | +0.1 | +0.4 | +0.5 |

* The only group that helps is `priority`, which holds the realized-error features. It lifts the
  feature-based models, mostly at short horizons: yield Ridge at *k* = 1 drops from 51 to 31 bps. It
  adds nothing to `var_direct`, which already has those lags. This is the same temporal signal as
  notebook 04, not new macro information.
* The macro, market and external groups do not help any model. Real activity and global supply hurt
  badly. All 81 features at once are no better than the base.
* No comparison survives Holm (smallest adjusted p = 0.84). The best single model is still the base
  `var_direct` (54.6 bps).
* `cleveland_infl10y*` has no values on the evaluation origins, so it enters as a constant.

## Holdout test (notebook 10)

The model list was frozen before any holdout forecast was made (`results/holdout/preregistration.json`).
Every screening model was then run on origins 2022-01 to 2026-08 (56 origins) with unchanged code.
The 2021 origins serve only as training data and selector history.

| | holdout RMSE (bps) | screening RMSE (bps) |
|---|---|---|
| direct VAR (primary) | 79.8 | 54.6 |
| soft regime rule, no-regime control | 83.3 | 56.0 |
| soft[inflation] | 84.2 | 55.0 |
| ridge + priority features | 84.4 | 58.7 |
| AR (direct) | 86.0 | 57.2 |
| no correction | 100.8 | 70.8 |
| XGBoost baseline (yield, d2 n100) | 109.4 | 62.1 |

* **Primary test passes.** VAR beats the XGBoost baseline by 30.9 bps (95% block-bootstrap interval
  −44.0 to −0.4; one-sided DM p = 0.039).
* **Against no correction, nothing is significant.** VAR is 19.7 bps better, but no Holm-adjusted DM
  or Clark–West test reaches 5%. The MCS keeps VAR, the soft rules, ridge + priority, AR and no correction.
* **The tree models and XGBoost variants do worse than making no correction on the holdout.** The
  error-dynamics models (VAR, AR, priority lags) hold up. Every model has a large positive bias
  (+30 to +70 bps), because the baseline under-forecast yields during the 2022 hiking cycle.
* The screening ranking carries over moderately (Spearman 0.58 across the frozen list). The regime
  rule adds nothing over its own no-regime control, which matches notebook 09.
* Power is limited: 56 overlapping origins are about 4–5 independent years, and 2022 dominates the
  loss.

## Choosing the model by regime (notebook 09)

`09_regime_switching.ipynb` tests whether a combined model that picks or weights the correction model
by regime beats the best single model. The candidates are no correction, VAR, AR, beta XGBoost and
yield XGBoost. The rules use 13 signals known at each origin: volatility, policy, inflation, curve,
credit and uncertainty, the labour cycle and Fed sentiment. They include single-signal switches,
kernels and soft weights, and multi-signal "analog" and ridge-gate rules. The selection is fully out
of sample: candidates were also run on 2005–2007 burn-in origins so that the 2008 decisions have
history.

**Result: not viable on the screening window.** None of the 49 rules beats direct VAR (54.6 bps); the
best is soft weighting by inflation at 55.0 bps. Even an ex-post oracle that picks with hindsight
gains at most 2.5 bps over VAR, because the gaps between candidates within any regime are small
next to the noise. Regime-aware soft weighting does beat the XGBoost baseline (35 of 49 rules) and
improves on its own no-regime control in 21 of 49 cases. Tables: `results/screening/regime_switching*.csv`;
figures 09–11.

## Figures (notebook 08)

`08_figures.ipynb` builds the report figures in `figures/` from the saved results and predictions; it
re-estimates nothing. The figures are: (01) every model against direct XGBoost with bootstrap intervals,
(02, 03) RMSE by horizon and by maturity, (04) regime heatmap, (05) cumulative loss over time, (06) the
feature-augmentation heatmap, and (07, 08) the effect of the priority features overall and by horizon.

## Running

```
pip install -r other_models/alt_models/requirements.txt
jupyter lab   # open the notebooks from inside the repository and run 00 -> 06 in order
```

Each model notebook writes its predictions to `predictions/<WINDOW>/`. Notebook 06 reads all of
them and writes tables to `results/<WINDOW>/`, including `run_settings.json` with data hashes and
package versions. Runtime on 4 cores: about 2 minutes for 00, 01, 03 and 04 each, about 25 minutes
for 02 and about 15 minutes for 05 (PyMC). To evaluate the holdout, set `WINDOW = "holdout"` in
every notebook **once**, after the model and feature choices are frozen.

Caveat carried over from the production models: the macro features come from the revised-data
snapshot, not real-time vintages.

# Phase 5 - Model Comparison

1,824 scored cells | 10 models | 6 series | 9 folds | horizons [np.int64(1), np.int64(24), np.int64(168), np.int64(720)]

All figures in this section use the constant-lead-time protocol: a forecast for each hour is issued exactly h hours before it occurs, and scored over the 720-hour evaluation block. Classical fixed-origin results are reported separately below and are not directly comparable.

## Headline: mean MAPE (%) on the folds every model ran

Restricted to ['fold6', 'fold9'] — the folds the deep branch covers — so every model is scored on identical problems. Averaging each model over whatever folds it happened to run would compare different tasks: fold 1 trains on a single year and is far harder than fold 9.

```
horizon               1      24     168     720
model                                          
lasso               0.911  2.826  4.770   6.721
linear              0.898  2.869  4.941   6.716
ridge               0.904  2.870  4.932   6.871
gru                 2.011  2.886  4.604   7.694
lstm                2.152  2.962  4.531   7.530
lightgbm            1.102  3.100  4.840   6.774
xgboost             1.108  3.136  4.845   6.655
naive_24h           3.248  3.248  4.766   9.812
naive_weekly        4.766  4.766  4.766  10.351
naive_weekly_drift  4.813  4.813  4.813   9.446
```

Winner by horizon on this common set: h=1 linear, h=24 lasso, h=168 lstm, h=720 xgboost.

No branch wins everywhere, and that is the main result. Linear models take the short leads, the sequence models take the week-ahead, and gradient boosting takes the month-ahead. The plan expected gradient boosting to dominate outright given the richer feature set; it wins only at h=720.

Two caveats on reading this table. Plain OLS heads the h=1 column here because both common folds carry 3.5+ years of training data; on one year it collapses entirely (see the full grid below), so ridge is the linear model to actually deploy. And the sequence models' win at h=168 is narrow — LSTM 4.53% against 4.77% for the daily naive — which says more about how little *any* model adds at week-ahead lead than about the architecture.

## Full grid: mean MAPE (%) across all nine folds

Baselines, linear and gradient-boosting branches only — these ran on every fold. Not comparable to the deep-branch rows above.

```
horizon               1      24      168     720
model                                           
ridge               0.923  3.128   5.328   6.885
lasso               0.924  3.199   5.952   7.437
lightgbm            1.136  3.316   5.133   5.813
xgboost             1.154  3.344   5.162   5.770
naive_24h           3.467  3.467   5.121   8.160
naive_weekly        5.121  5.121   5.121   8.506
naive_weekly_drift  5.232  5.232   5.232   8.524
linear              1.450  8.334  15.925  22.885
```

The `linear` row is misleading as a mean. Unregularised OLS is catastrophic on fold 1 alone — 50% MAPE at h=24 and 153% at h=720 on a single year of training data — and competitive with ridge on every other fold (2.4-7.7%). The design matrix is near-singular throughout (condition number 10^17-10^18: `month` against `dayofyear` against `month_sin`, `year` against `t_index`, `temp_sq` against `max_temp`), but 8,760 rows against 50 collinear columns is where that actually bites. It is an argument for regularisation, not evidence that OLS cannot fit this problem.

## Region-wise comparison: which model wins where

Also on the common folds ['fold6', 'fold9'], so a region's winner is not an artefact of which folds a model was run on.

```
horizon                   1                 24                          168              720
series                                                                                      
national        linear (0.5%)   xgboost (1.82%)               linear (2.6%)   linear (3.08%)
northern       linear (1.11%)     ridge (3.75%)             xgboost (5.95%)    lasso (8.25%)
western        linear (0.53%)   xgboost (1.94%)  naive_weekly_drift (4.04%)   linear (6.94%)
eastern         ridge (0.91%)       lstm (2.1%)                 gru (2.87%)     lstm (3.42%)
southern       linear (0.86%)  lightgbm (2.37%)             xgboost (4.09%)  xgboost (4.98%)
north_eastern  linear (1.49%)     lasso (3.85%)  naive_weekly_drift (5.62%)   xgboost (8.2%)
```

**A naive baseline is the outright winner in 2 cell(s): north_eastern at h=168 (5.62%), western at h=168 (4.04%).** Worth stating plainly rather than burying: where a seasonal-naive lookup wins, the fitted models are adding nothing, and the honest recommendation for that region and lead time is the lookup.

Best achievable MAPE (%) per series and horizon:

```
horizon          1      24     168    720
series                                   
national       0.497  1.819  2.599  3.081
northern       1.108  3.745  5.949  8.246
western        0.529  1.939  4.039  6.943
eastern        0.907  2.096  2.871  3.422
southern       0.859  2.374  4.091  4.979
north_eastern  1.486  3.848  5.619  8.202
```

## Skill against the seasonal-naive benchmark

MASE scales MAE by the **in-sample** one-week-naive MAE. Below 1 means the model beats same-hour-last-week measured on the training period.

Read the h=720 column carefully: every model exceeds 1 there, and that does *not* mean none of them has skill. The denominator is a one-week reach-back scored in-sample, which is a far easier task than forecasting a month out. Against a naive benchmark at the *same* horizon the fitted models are clearly ahead — at h=720 on the common folds, XGBoost scores 6.66% MAPE against 9.81% for the daily naive, and even the weakest fitted branch (GRU, 7.69%) beats it. MASE above 1 at long leads measures how much harder the horizon is, not a lack of skill.

```
horizon               1      24     168    720
model                                         
gru                 0.363  0.523  0.831  1.435
lstm                0.389  0.534  0.818  1.416
ridge               0.157  0.538  0.921  1.188
lasso               0.157  0.549  1.011  1.264
lightgbm            0.199  0.581  0.912  1.054
xgboost             0.202  0.586  0.921  1.047
naive_24h           0.605  0.605  0.899  1.486
naive_weekly        0.899  0.899  0.899  1.548
naive_weekly_drift  0.911  0.911  0.911  1.497
linear              0.229  1.245  2.624  3.572
```

## Does more training history help?

Mean MAPE (%) by training-window length, best model per cell.

```
horizon        1      24     168    720
train_years                            
1.0          0.580  1.648  2.449  2.417
1.5          0.470  2.455  3.631  3.595
2.0          0.537  2.169  2.651  3.680
2.5          0.573  2.615  4.592  5.119
3.0          0.551  1.914  2.451  3.532
3.5          0.546  1.785  2.973  2.938
4.0          0.470  1.662  2.466  2.438
4.5          0.406  1.758  2.857  3.555
5.0          0.447  1.410  1.782  3.043
```

## Peak-tracking accuracy

Daily peak MAPE and how far off the predicted peak hour is. A utility dispatches against the peak, so a model with a tidy average error that misses the evening ramp is still the wrong model.

Day-ahead (h=24):

```
                    peak_mape  peak_hour_mae  peak_hour_exact_pct
model                                                            
lstm                    2.191          1.319               50.833
gru                     2.277          1.153               53.889
ridge                   2.391          1.132               59.568
lasso                   2.471          1.140               59.383
naive_24h               2.739          1.283               55.617
lightgbm                3.026          1.161               54.568
xgboost                 3.114          1.217               53.395
naive_weekly            4.131          1.445               49.321
naive_weekly_drift      4.238          1.445               49.321
linear                  6.320          1.137               59.691
```

## Classical branch (fixed-origin, cumulative horizons)

Scored differently from the table above: one forecast is issued at the cutoff and horizon h scores steps 1..h of that path. Because a cumulative bucket averages lead times 1..h, these numbers flatter the classical models relative to a constant-lead-time score at h. The h=1 column is a single step per fold-series and is correspondingly noisy.

The gap at step 1 is the headline: Prophet assumes independent residuals, but hourly load has ACF(1) around 0.98. Harmonic regression with ARIMA errors uses that autocorrelation and Prophet does not. It wins at step 1 in all six series, by 3.4x to 15x depending on region (median 9.6x).

```
horizon           1      24     168     720
model                                      
harmonic_arima  1.170  6.466  7.298  12.113
prophet         8.436  7.125  7.418  14.526
```

By series (h=720):

```
model          harmonic_arima  prophet
series                                
national               10.585   17.489
northern               13.465   28.317
western                12.566   15.950
eastern                12.869    7.248
southern               11.236    8.083
north_eastern          11.955   10.072
```

### SARIMA on daily means

Daily resolution, so not comparable to any hourly figure above. Reported because it is the cheap classical baseline the plan calls for and it establishes how much of the problem is solvable from weekly seasonality alone.

```
                 mean    std
series                      
national        7.451  5.543
northern       10.371  6.509
western         4.640  3.122
eastern         3.954  3.634
southern        6.447  5.560
north_eastern   5.334  4.606
```

## Figures

- `fig08_model_by_horizon.png`
- `fig09_regional_best.png`
- `fig10_learning_curve.png`
- `fig11_forecast_trace.png`
- `fig12_feature_importance.png`

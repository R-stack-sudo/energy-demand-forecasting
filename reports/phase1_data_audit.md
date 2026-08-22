# Phase 1 - Data Audit

## Source: hourlyLoadDataIndia.xlsx

- shape: 46,728 rows x 6 series
- series: national, northern, western, eastern, southern, north_eastern

### Index integrity

```
span              : 2019-01-01 00:00:00  ->  2024-04-30 23:00:00
rows present      : 46,728
hours expected    : 46,728
duplicate stamps  : 0
missing hours     : 0 across 0 gap(s)
monotonic index   : True
DST artifacts     : False
```

No missing hours: the index is a complete hourly grid over its span.

### Value integrity

```
               n_nan  n_nonpositive       min        max           mean  longest_flat_run  n_flat_runs_ge_thresh
national         0.0            0.0  95336.56  237361.97  160487.065667               1.0                    0.0
northern         0.0            0.0  19217.76   80793.89   47914.796244               9.0                   10.0
western          0.0            0.0  28111.22   73015.18   50402.921233               4.0                    2.0
eastern          0.0            0.0   9259.82   28856.63   18572.519716              10.0                   14.0
southern         0.0            0.0  23188.92   68207.94   41589.467904              12.0                    9.0
north_eastern    0.0            0.0    567.00    3586.43    2007.360470               5.0                    1.0
```

### Regional coherence (national vs sum of regions)

```
mean abs residual   : 0.00 MW
max  abs residual   : 0.02 MW
mean rel discrepancy: 0.0000 %
max  rel discrepancy: 0.0000 %
```

### Cleaning

- cells reconstructed: 0
- cells still missing after both fill passes: 0
- clean shape: 46,728 x 6

## Source: monthly_temp.xlsx

- 36 monthly observations, 2019-01 -> 2021-12
- max_temp range: 24.99 - 35.81 degC

### Coverage against the load series

- load spans 2019-01 -> 2024-04 (64 months)
- temperature covers 36 of those months (56.3% of hourly rows)
- **28 months have no measured temperature**

### Leakage check on `Monthly_load`

- max abs difference vs our own monthly mean of national load: 0.000000 MW
- correlation: 1.0000000000

`Monthly_load` is the monthly mean of the target. It is dropped at ingestion and never reaches the feature builder.

After climatology backfill, 43.7% of hourly rows carry an imputed (climatological) temperature rather than a measured one.

### Outputs

- `data/interim/load_clean.parquet`
- `data/interim/imputed_mask.parquet`
# Phase 2 - Exploratory Data Analysis

Series: national, northern, western, eastern, southern, north_eastern  |  46,728 hourly observations, 2019-01-01 to 2024-04-30

## Figures

- `fig01_raw_series.png` - national series and regional rolling means
- `fig04_diurnal_by_season.png` - diurnal shape per region per IMD season
- `fig05_load_duration.png` - load duration curves
- `fig06_weekly_heatmap.png` - hour x weekday intensity
- `fig07_temperature_response.png` - load vs temperature, measured months only

## Seasonal strength (Wang-Smith-Hyndman F_s)

Share of variance each component explains; >0.6 means the component dominates. This is the numeric evidence for the multi-seasonality claim.

```
                daily  weekly  annual   trend
series                                       
national       0.9392  0.5063  0.3713  0.9755
northern       0.8657  0.2974  0.7433  0.9620
western        0.9111  0.3547  0.2685  0.9729
eastern        0.7923  0.1939  0.6452  0.9531
southern       0.9452  0.5838  0.6822  0.9746
north_eastern  0.9260  0.2507  0.7639  0.9209
```

## Autocorrelation at the candidate seasonal periods

```
               acf_lag1  pacf_lag1  acf_lag24  pacf_lag24  acf_lag168  pacf_lag168  acf_lag8766_via_daily365  acf_daily_lag7
national         0.9793     0.9793     0.9683     -0.3940      0.9162      -0.0777                    0.3483          0.9003
northern         0.9793     0.9793     0.9639     -0.3794      0.8779      -0.0372                    0.5482          0.8699
western          0.9847     0.9847     0.9704     -0.3143      0.8910      -0.0420                    0.3337          0.8773
eastern          0.9782     0.9782     0.9574     -0.2609      0.8671      -0.0141                    0.5075          0.8686
southern         0.9789     0.9789     0.9618     -0.2281      0.9028      -0.0664                    0.4452          0.8815
north_eastern    0.9444     0.9444     0.9521     -0.0738      0.8803      -0.0107                    0.5504          0.8191
```

## Regional comparison

Mean load by IMD season, normalised by each series own mean:

```
               Winter  Summer  Monsoon  Post-monsoon
national       0.9690  1.0162   1.0458        0.9327
northern       0.9041  0.9148   1.2067        0.8930
western        1.0345  1.0473   0.9359        0.9896
eastern        0.8758  1.0145   1.1194        0.9445
southern       1.0087  1.1008   0.9559        0.9015
north_eastern  0.9162  0.9199   1.1438        0.9896
```

Summer/Winter ratio (>1 = cooling-driven, <1 = heating/industrial-driven):

```
eastern          1.1584
southern         1.0913
national         1.0487
western          1.0123
northern         1.0118
north_eastern    1.0041
```

Peak and shape statistics:

```
                   mean_mw    peak_mw    min_mw  load_factor  peak_to_base  p95_to_p50      cv
national       160487.0657  237361.97  95336.56       0.6761        2.4897      1.2484  0.1440
northern        47914.7962   80793.89  19217.76       0.5930        4.2041      1.3964  0.2192
western         50402.9212   73015.18  28111.22       0.6903        2.5974      1.2843  0.1586
eastern         18572.5197   28856.63   9259.82       0.6436        3.1163      1.3234  0.1793
southern        41589.4679   68207.94  23188.92       0.6097        2.9414      1.3645  0.1795
north_eastern    2007.3605    3586.43    567.00       0.5597        6.3253      1.4119  0.2175
```

## Temperature sensitivity

Pearson r between monthly mean load and monthly max temperature, computed on the 36 months with measured temperature:

```
eastern          0.5937
northern         0.3869
national         0.3674
north_eastern    0.2308
southern         0.1153
western         -0.1088
```

# Phase 4 — Order Forecasting: Evidence Notes

Selected model: Simple Ridge
Ridge alpha: 1.0
Subscriber trend: 30 days
Selection WAPE: 13.28%
Later-period WAPE: 13.78%
Seasonal-naive later-period WAPE: 19.01%
Final forecast: 20,738.71 orders
Total predictions: 336

## Model comparison
                      model     MAE    RMSE  WAPE_pct     Bias  Fold4_WAPE_pct  Fold4_RMSE
               Simple Ridge  9.5634 13.5220   13.2796   0.1730         13.7809     12.0947
      Global XGBoost (Rate)  9.7276 13.8410   13.5076  -0.4468         13.9263     12.0769
     Global LightGBM (Rate)  9.7488 13.8266   13.5370  -0.2161         14.0929     12.3267
Global Random Forest (Rate)  9.8636 13.8904   13.6965  -0.8270         14.3063     12.5523
    Holt-Winters (Per-City) 10.3940 14.7771   14.4329   1.0717         16.4288     14.0159
      4-Wk Same-Weekday Avg 11.4241 16.1142   15.8633   1.7014         17.8240     15.4029
 Seasonal Naive (Last Week) 14.4345 20.9146   20.0435   0.1667         19.0101     16.5961
           Naive (Last Day) 24.6845 35.5973   34.2765 -11.5992         33.2059     29.8852

## Subscriber method comparison
subscriber_method     MAE    RMSE  WAPE_pct   Bias
               30  4.3657  6.1822    0.5575 1.4344
       last_known  8.2421 11.2234    1.0524 8.0516
               60  9.1730 11.7328    1.1713 3.3522
               90 11.3933 14.9391    1.4548 4.0864

## XGBoost sensitivity experiments
                                                experiment     MAE    RMSE  WAPE_pct    Bias
   Subscriber-Scaled XGBoost (Primary: no future holidays)  9.7276 13.8410   13.5076 -0.4468
                  Direct Order XGBoost (raw orders target) 10.6855 15.3603   14.8378 -0.5451
            Keep Chennai 0-Order Anomalies Raw in Training  9.7814 13.9328   13.5823 -0.4819
Holiday Sensitivity (if future calendar holidays supplied)  9.5899 13.6402   13.3164 -0.7036

## Error by city
               MAE     RMSE  WAPE_pct    Bias
city                                         
Lucknow     5.9531   7.9815   19.3989  1.1874
Kochi       5.2998   6.8655   18.3259  1.1584
Indore      5.9680   8.1375   16.3548 -0.4061
Kolkata     7.4472   9.5305   15.7673 -0.5921
Jaipur      5.8984   7.8307   15.0793 -0.0852
Chennai     9.1750  12.0003   14.4936 -1.1484
Hyderabad  11.2712  14.8852   14.2015  0.9489
Bengaluru  17.1444  21.6067   13.4654 -2.0019
Pune        7.7092  10.1120   12.7632 -0.2772
Delhi      13.8977  17.6933   11.7759  3.2680
Ahmedabad   6.2302   8.0991   11.5202 -0.5369
Mumbai     16.4781  21.0216   10.6458  1.5658

## Error by day type
                           MAE     RMSE  WAPE_pct     Bias  rows
day_type                                                        
Normal Day              8.7196  11.8978   12.5383   1.4343  1165
Public Holiday         10.6163  14.9072   22.0217   7.9905    48
Unannounced Promotion  14.7252  21.0191   17.9994 -13.0489   131

## Limitations
Historical validation folds were previously explored.
June actual orders are unavailable.
Future holiday and promotion flags are set to zero because their schedules are unavailable.
Subscriber trends may change.
Point forecasts do not express uncertainty.
Anomaly replacement relies on historical weekday patterns.

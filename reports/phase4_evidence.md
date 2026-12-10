# Phase 4 — Order Forecasting: Evidence Notes

Selected model: Equal Blend (Ridge + LGB + XGB)
Ridge alpha: 1.0; subscriber trend: 30 days.
Selection WAPE: 13.46%.
Later-period WAPE: 13.94%.
Seasonal-naive later-period WAPE: 19.01%.
Final 28-day forecast: 21,044.79 orders across 336 city-days.

## Model comparison
                          model     MAE    RMSE  WAPE_pct     Bias  Fold4_WAPE_pct  Fold4_RMSE
Equal Blend (Ridge + LGB + XGB)  9.6904 13.7328   13.4559  -0.3250         13.9448     12.1226
          Global XGBoost (Rate)  9.7276 13.8410   13.5076  -0.4468         13.9263     12.0769
        Subscriber-Scaled Ridge  9.7461 13.8315   13.5332  -0.3121         14.0520     12.1444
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

## Ablation experiments
                                                experiment     MAE    RMSE  WAPE_pct    Bias
   Subscriber-Scaled XGBoost (Primary: no future holidays)  9.7276 13.8410   13.5076 -0.4468
                  Direct Order XGBoost (raw orders target) 10.6855 15.3603   14.8378 -0.5451
            Keep Chennai 0-Order Anomalies Raw in Training  9.7814 13.9328   13.5823 -0.4819
Holiday Sensitivity (if future calendar holidays supplied)  9.5899 13.6402   13.3164 -0.7036

## Error by city
               MAE     RMSE  WAPE_pct    Bias
city                                         
Lucknow     5.9686   7.9185   19.4497  0.9800
Kochi       5.3133   6.8611   18.3726  0.8603
Indore      6.1383   8.1733   16.8215 -0.5393
Kolkata     7.4298   9.5055   15.7305 -0.2876
Jaipur      6.0355   7.7911   15.4296 -0.3266
Chennai     9.1733  11.9812   14.4910 -1.4871
Hyderabad  11.0787  14.3451   13.9590  0.3804
Bengaluru  17.5070  22.1862   13.7503 -2.3941
Pune        7.9632  10.4333   13.1838 -0.0947
Ahmedabad   6.4632   8.4309   11.9512 -0.5401
Delhi      13.9869  18.1688   11.8515  2.5916
Mumbai     16.8711  21.4230   10.8997  0.9957

## Error by day type
                           MAE     RMSE  WAPE_pct     Bias  rows
day_type                                                        
Normal Day              8.8096  11.9980   12.6678   1.1291  1165
Public Holiday         11.1377  16.0122   23.1032   8.3949    48
Unannounced Promotion  14.9788  21.3055   18.3094 -12.9987   131

## Limitations
Historical folds were previously explored. Hidden June actuals are unavailable.
No future promotion or holiday flags are assumed available in the primary model.
Subscriber trends may change; point forecasts do not express uncertainty.
Anomaly replacement is an assumption supported only by sensitivity testing.

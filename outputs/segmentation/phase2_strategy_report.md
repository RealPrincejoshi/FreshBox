# Phase 2 experiment notes
Selected: ('Reduced', 'KMeans', 5). Three-month window; trained on month 8.
Reason: K=3 separates groups better, but reduced K=5 identifies distinct support-heavy, high-spend and highly engaged groups, plus skippers and discount-focused customers. Resampling stability is high. The extra campaigns are hypotheses that need testing.
Validation comparison:
| features   | model   |   K |   silhouette |    DBI |   min_share | converged   |
|:-----------|:--------|----:|-------------:|-------:|------------:|:------------|
| Full       | KMeans  |   3 |       0.297  | 1.2176 |      0.1673 | True        |
| Reduced    | KMeans  |   3 |       0.2858 | 1.2366 |      0.1703 | True        |
| Full       | KMeans  |   4 |       0.2792 | 1.3276 |      0.1276 | True        |
| Reduced    | KMeans  |   4 |       0.2722 | 1.3379 |      0.1313 | True        |
| Full       | KMeans  |   5 |       0.2715 | 1.2526 |      0.1038 | True        |
| Reduced    | KMeans  |   5 |       0.2642 | 1.2686 |      0.1076 | True        |
| Full       | KMeans  |   2 |       0.2637 | 1.4142 |      0.3985 | True        |
| Full       | KMeans  |   7 |       0.2599 | 1.1418 |      0.0321 | True        |

Stability:
|                |   mean |    min |
|:---------------|-------:|-------:|
| ('Full', 3)    | 0.9933 | 0.9925 |
| ('Full', 5)    | 0.9727 | 0.9582 |
| ('Reduced', 5) | 0.9743 | 0.9724 |

Temporal ARI: 0.2901

# FreshBox | March personas

| Persona                    |   March size |   Spend/mo |   Discount % |   Skips/mo |   Sessions/mo |   Tickets/mo |   Feb churn % | Suggested action                       |
|:---------------------------|-------------:|-----------:|-------------:|-----------:|--------------:|-------------:|--------------:|:---------------------------------------|
| Disengaged skippers        |         2559 |    1734.03 |         1.04 |       2.15 |          3.53 |         0.14 |         11.77 | Test flexible delivery reminders       |
| Service-friction customers |          986 |    3293.92 |         1.73 |       1.07 |          7.76 |         0.95 |         15.19 | Proactive support and service recovery |
| Highly engaged customers   |         2345 |    3024.32 |         0.94 |       0.75 |         11.46 |         0.12 |          4.19 | Test loyalty or referral rewards       |
| Discount-focused customers |         1348 |    2156.91 |        11.74 |       1.38 |          8.1  |         0.2  |          9.22 | Test capped targeted discounts         |
| High-spend customers       |         1637 |    6310.88 |         1.41 |       0.98 |          7.27 |         0.18 |          8.55 | Recommend premium meal options         |

Churn: February members cancelling in March. April outcomes are hidden.

Limitations: fixed window, short customer histories, missing ratings,
no hidden April outcomes, and no causal evidence of marketing effectiveness.
Refresh personas and test actions with controlled campaigns.

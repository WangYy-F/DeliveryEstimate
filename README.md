# DeliveryEstimate

Website: https://delivery-estimate.replit.app/

The page shows estimates of online purchases delivered to household residents aged 16 or older
in 30 days, by census tract, for 52 metropolitan areas in 2019 and 2021 (version 3.0.0 of the
estimation code, run of 23 December 2026).

Files in `Result/`, four per area:

- `<area>_prediction.csv` (2019) and `<area>_prediction_2021.csv`: one row per profile, with the
  six attribute codes, the deliveries per resident in 30 days (`result`) and the number of
  residents with that profile in the area (`total`).
- `<area>_CTresult.csv` (2019) and `<area>_CTresult_2021.csv`: one column per census tract, with
  the lower bound and the upper bound of the 95% interval for deliveries in 30 days and the
  number of household residents aged 16 or older.

Estimates for 2019 use 2010 census tract boundaries; estimates for 2021 use 2020 boundaries.

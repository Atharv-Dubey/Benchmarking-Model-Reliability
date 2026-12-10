# Forecasting input data

Place the original CS771 Mini-Project 1 CSVs in this directory. Git ignores these files. The executed notebook and summary results can be read without the inputs.

| File | Contents |
| --- | --- |
| `kanpur_pm25_raw_jul_aug_2026.csv` | Raw 15-minute Kanpur records in UTC, with latitude, longitude, and PM2.5 columns for each sensor. |
| `bihar_pm25_hourly_jan_nov_2024.csv` | Hourly PM2.5 at 468 Bihar stations from January through November 2024. Timestamps use IST. Gaps were filled upstream. |
| `bihar_stations.csv` | Station IDs and coordinates. Read IDs as strings to match the wide hourly table. |
| `bihar_grid_005deg.csv` | Points on a 0.05° grid for interpolation. |
| `bihar_boundary.csv` | Bihar boundary coordinates for plotting. |

The Kanpur dataset is used for the sensor-cleaning study. The Bihar dataset is used for forecast training and evaluation.

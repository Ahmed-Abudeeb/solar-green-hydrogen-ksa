# Data

Nothing in this folder is committed. Recreate it with

```bash
python scripts/download_data.py
```

| What | Source | Licence |
|---|---|---|
| Hourly PV output (1 kWp, single-axis N-S tracker, 14 % losses), plane-of-array irradiance (beam/diffuse/reflected), sun elevation, 2-m temperature, 10-m wind, 2016-2023 | EU JRC **PVGIS v5.3** `seriescalc` API, radiation DB **PVGIS-SARAH3** (satellite), meteo DB ERA5 | free, attribution to EC JRC |

* Sites: Riyadh (24.71 N, 46.68 E) and NEOM / Oxagon (28.00 N, 35.20 E).
* PVGIS timestamps are UTC; they are converted to local time (Asia/Riyadh, UTC+3) so that
  scheduling "days" are local days. The first local day (2016-01-01) is incomplete and dropped.
* `raw/` holds the API JSON (~10 MB per site), `processed/` the parquet used by the code.
* NREL NSRDB would also work but needs an API key; PVGIS needs none.

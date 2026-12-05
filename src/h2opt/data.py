"""Download and pre-process hourly PV data from the EU JRC PVGIS API (free, no key).

PVGIS `seriescalc` returns hourly PV output for a 1 kWp system plus the
plane-of-array irradiance components and ERA5 2-m temperature / 10-m wind.
Radiation database for the Middle East: PVGIS-SARAH3 (satellite, 2005-2023).

API docs: https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis/getting-started-pvgis/api-non-interactive-service_en
"""
from __future__ import annotations

import json
import time

import pandas as pd
import requests

from .config import DATA_RAW, DATA_PROC, LOCAL_TZ, PVGIS_PARAMS, SITES, YEARS, Site

PVGIS_URL = "https://re.jrc.ec.europa.eu/api/v5_3/seriescalc"


def download_pvgis(site: Site, start: int = YEARS[0], end: int = YEARS[1],
                   force: bool = False, retries: int = 4) -> pd.DataFrame:
    """Fetch (or load cached) raw PVGIS hourly series for one site."""
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    out = DATA_RAW / f"pvgis_{site.key}_{start}_{end}.json"
    if out.exists() and not force:
        return _parse(json.loads(out.read_text()))
    params = dict(lat=site.lat, lon=site.lon, startyear=start, endyear=end,
                  outputformat="json", **PVGIS_PARAMS)
    last_err = None
    for attempt in range(retries):
        try:
            r = requests.get(PVGIS_URL, params=params, timeout=120)
            r.raise_for_status()
            payload = r.json()
            out.write_text(json.dumps(payload))
            return _parse(payload)
        except Exception as e:  # network / API rate-limit
            last_err = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"PVGIS download failed for {site.name}: {last_err}. "
                       "If you are behind a proxy, check that re.jrc.ec.europa.eu is allowed.")


def _parse(payload: dict) -> pd.DataFrame:
    df = pd.DataFrame(payload["outputs"]["hourly"])
    # PVGIS timestamps are UTC, labelled at the middle of the satellite scan
    # (e.g. '20230101:0108'). Floor to the hour, then convert to local time.
    t = pd.to_datetime(df["time"], format="%Y%m%d:%H%M", utc=True).dt.floor("h")
    df.index = t.dt.tz_convert(LOCAL_TZ)
    df.index.name = "time"
    df = df.drop(columns=["time"])
    df = df.rename(columns={"P": "p_W_per_kWp", "Gb(i)": "gb", "Gd(i)": "gd", "Gr(i)": "gr",
                            "H_sun": "sun_elev", "T2m": "t2m", "WS10m": "ws10", "Int": "reconstructed"})
    df["poa"] = df[["gb", "gd", "gr"]].sum(axis=1)       # plane-of-array irradiance, W/m2
    df["pv_pu"] = (df["p_W_per_kWp"] / 1000.0).clip(lower=0)   # kW per kWp == MW per MWp
    return df


def load_site(key: str) -> pd.DataFrame:
    """Processed hourly frame in local time, complete local days only."""
    DATA_PROC.mkdir(parents=True, exist_ok=True)
    f = DATA_PROC / f"{key}_hourly.parquet"
    if f.exists():
        return pd.read_parquet(f)
    df = download_pvgis(SITES[key])
    # UTC->UTC+3 shifts 3 h of the last year into the next; keep full local days.
    counts = df.groupby(df.index.date).size()
    full_days = set(counts[counts == 24].index)
    df = df[[d in full_days for d in df.index.date]]
    df.to_parquet(f)
    return df

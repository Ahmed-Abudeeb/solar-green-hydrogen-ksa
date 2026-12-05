"""Download hourly PV / irradiance data for all sites from PVGIS (no API key needed).

    python scripts/download_data.py            # cached if already present
    python scripts/download_data.py --force    # re-download

Raw JSON goes to data/raw/ and processed parquet to data/processed/ (both git-ignored).
"""
import argparse

from h2opt.config import SITES
from h2opt.data import download_pvgis, load_site

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for key, site in SITES.items():
        download_pvgis(site, force=args.force)
        df = load_site(key)
        yearly = df["pv_pu"].groupby(df.index.year).sum()
        print(f"{site.name:15s} {len(df):6d} h  {df.index[0]} -> {df.index[-1]}")
        print(f"  specific yield kWh/kWp-yr: {yearly.round(0).to_dict()}")
        print(f"  capacity factor (mean): {df['pv_pu'].mean():.3f}")

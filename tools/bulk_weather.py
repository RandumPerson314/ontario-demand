"""Historical weather from Open-Meteo's public bulk dataset (ERA5, hosted on AWS Open Data), as an alternative to its web API,
which has a daily request limit.   Needs: pip install omfiles fsspec s3fs
bulk_weather(years) returns the same table as features.fetch_archive, without the 'feels' column."""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from features import CITIES

ROOT = "openmeteo/data/copernicus_era5"
SOURCES = ["temperature_2m", "dew_point_2m", "wind_u_component_10m", "wind_v_component_10m", "cloud_cover",
           "shortwave_radiation", "precipitation", "snowfall_water_equivalent"]
CHUNK = 504                    # hours in one of the dataset's recent files; file n starts n*504 hours after 1970


def bulk_weather(years):
    import fsspec
    from omfiles import OmFileReader
    fs = fsspec.filesystem("s3", anon=True, default_block_size=65536, default_cache_type="none",
                           config_kwargs=dict(max_pool_connections=64))
    years = list(years)
    t0, t1 = pd.Timestamp(f"{years[0]}-01-01"), min(pd.Timestamp(f"{years[-1] + 1}-01-01"), pd.Timestamp.now())
    epoch = pd.Timestamp(0)
    want = []
    for v in SOURCES:
        have = {p.rsplit("/", 1)[-1][:-3] for p in fs.ls(f"{ROOT}/{v}", detail=False) if p.endswith(".om")}
        done = [y for y in years if f"year_{y}" in have]
        want += [(v, f"year_{y}") for y in done]
        for n in range(int((t0 - epoch) / pd.Timedelta(hours=CHUNK)), int((t1 - epoch) / pd.Timedelta(hours=CHUNK)) + 1):
            a = epoch + pd.Timedelta(hours=CHUNK * n)
            b = a + pd.Timedelta(hours=CHUNK - 1)
            if f"chunk_{n}" in have and not (a.year in done and b.year in done):
                want.append((v, f"chunk_{n}"))

    def read(item):
        v, name = item
        for k in range(4):
            try:
                r = OmFileReader.from_fsspec(fs, f"{ROOT}/{v}/{name}.om")
                d = {c: np.asarray(r[round((la + 90) / .25), round((lo + 180) / .25), :]) for c, (la, lo, _) in CITIES.items()}
                start = pd.Timestamp(name[5:] + "-01-01") if name[0] == "y" else epoch + pd.Timedelta(hours=CHUNK * int(name[6:]))
                return v, pd.DataFrame(d, index=pd.date_range(start, periods=r.shape[2], freq="h"))
            except Exception:
                if k == 3:
                    raise
                time.sleep(2 * (k + 1))

    with ThreadPoolExecutor(32) as pool:
        parts = list(pool.map(read, want))
    W = {v: pd.concat([d for n, d in parts if n == v]).groupby(level=0).first().sort_index() for v in SOURCES}
    T, Td = W["temperature_2m"], W["dew_point_2m"]
    sat = lambda t: np.exp(17.625 * t / (243.04 + t))
    cols = dict(temp=T, dew=Td, humidity=(100 * sat(Td) / sat(T)).clip(0, 100),
                wind=3.6 * np.hypot(W["wind_u_component_10m"], W["wind_v_component_10m"]), cloud=W["cloud_cover"],
                solar=W["shortwave_radiation"], precip=W["precipitation"], snow=0.7 * W["snowfall_water_equivalent"])
    wt = pd.Series({c: x[2] for c, x in CITIES.items()})
    w = pd.DataFrame({k: (d * wt).sum(axis=1, min_count=len(wt)) / wt.sum() for k, d in cols.items()})
    for c in CITIES:
        w[f"ct_{c}"] = T[c]
    w = w.loc[t0:t1].dropna()
    return w.reindex(pd.date_range(w.index[0], w.index[-1], freq="h"))

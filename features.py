"""Shared data loading + feature engineering (training and live updates use the same code)."""
import io
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from xml.etree import ElementTree

import holidays
import numpy as np
import pandas as pd
import requests

BASE_TEMP = 18.0
TORONTO = "America/Toronto"

CITIES = {  # name: (lat, lon, population weight)
    "toronto": (43.65, -79.38, 0.50), "ottawa": (45.42, -75.70, 0.15),
    "london": (42.98, -81.25, 0.10), "windsor": (42.31, -83.04, 0.08),
    "kitchener": (43.45, -80.49, 0.08), "sudbury": (46.49, -81.00, 0.05),
    "thunder_bay": (48.38, -89.25, 0.04)}
VARS = {"temperature_2m": "temp", "apparent_temperature": "feels",
        "relative_humidity_2m": "humidity", "dew_point_2m": "dew",
        "wind_speed_10m": "wind", "cloud_cover": "cloud",
        "shortwave_radiation": "solar", "precipitation": "precip", "snowfall": "snow"}

WEATHER = list(VARS.values())
CITY_COLS = [f"ct_{c}" for c in CITIES]                         # each city's own temperature (not population-weighted)
HOUR_ONEHOT = [f"hr_{h}" for h in range(24)]                    # one-hot calendar columns, used by the neural networks
MONTH_ONEHOT = [f"mo_{m}" for m in range(1, 13)]
TEMP_DERIVED = ["hdd", "cdd", "temp_lag1", "temp_lag3", "temp_lag24", "temp_roll24",
                "temp_roll72", "dtemp3"]
CALENDAR = ["hour", "dow", "month", "doy", "hol", "hol_before", "hol_after", "xmas", "nonwork"]

# ------------------------------------------------------------------ model registry
# Demand-aware models come in three variants, by how much recent demand they can know:
#   h1 = "this hour"  (knows demand through the previous hour)
#   h2 = "next hour"  (knows demand through the hour before that)
#   wk = "7-day"      (knows demand only from a week or more earlier)
# No-demand models have a single variant, "all".
DEMAND_COLS = {
    "h1": [f"dem_lag{k}" for k in (1, 2, 3, 24, 48, 168)] + ["dem_roll24_h1", "dem_trend_h1"],
    "h2": [f"dem_lag{k}" for k in (2, 3, 4, 24, 48, 168)] + ["dem_roll24_h2", "dem_trend_h2"],
    "wk": ["dtemp168", "dem_lag168", "dem_lag336", "dem_wk_mean"],
}
BASE_LAG = {"h1": "dem_lag1", "h2": "dem_lag2", "wk": "dem_lag168"}   # demand each variant adds its change to

FAMILIES = {
    "gbm":   dict(kind="gbm",  demand=True,  label="Gradient boosting + recent demand"),
    "gbm0":  dict(kind="gbm",  demand=False, label="Gradient boosting, no demand"),
    "poly":  dict(kind="poly", demand=True,  label="Polynomial + recent demand"),
    "poly0": dict(kind="poly", demand=False, label="Polynomial, no demand"),
    "nn":    dict(kind="nn",   demand=True,  label="Neural network + recent demand"),
    "nn0":   dict(kind="nn",   demand=False, label="Neural network, no demand"),
}

POLY_CORE = ["temp", "h_s1", "h_c1", "h_s2", "h_c2", "nonwork", "solar"]   # full polynomial terms
POLY_LINEAR = (["feels", "humidity", "dew", "wind", "cloud", "precip", "snow", "hdd", "cdd",
                "temp_lag1", "temp_lag3", "temp_lag24", "temp_roll24", "temp_roll72",
                "doy_s", "doy_c", "year_frac", "hol", "hol_before", "hol_after", "xmas"]
               + [f"dow{k}" for k in range(1, 7)])                           # linear terms
POLY_FEATURES = POLY_CORE + POLY_LINEAR
NN_BASE = (WEATHER + TEMP_DERIVED + ["h_s1", "h_c1", "h_s2", "h_c2", "doy_s", "doy_c", "year_frac",
                                     "hol", "hol_before", "hol_after", "xmas", "nonwork"]
           + [f"dow{k}" for k in range(1, 7)])
GBM0_FEATURES = WEATHER + TEMP_DERIVED + ["year_frac"] + CALENDAR


def variants(fid):
    return ["h1", "h2", "wk"] if FAMILIES[fid]["demand"] else ["all"]


def feature_list(fid, v, city=False):
    """Inputs for a model. city=True adds every city's own temperature as separate inputs."""
    fam = FAMILIES[fid]
    dem = DEMAND_COLS[v] if fam["demand"] else []
    if fam["kind"] == "gbm":
        base = WEATHER + TEMP_DERIVED + DEMAND_COLS[v] + CALENDAR if fam["demand"] else GBM0_FEATURES
    else:
        base = (POLY_FEATURES if fam["kind"] == "poly" else NN_BASE + HOUR_ONEHOT + MONTH_ONEHOT) + dem
    return base + (CITY_COLS if city else [])


def base_col(fid, v):
    return BASE_LAG[v] if FAMILIES[fid]["demand"] else None


_HOL = pd.to_datetime(list(holidays.Canada(subdiv="ON", years=range(2018, 2034)).keys()))


# ------------------------------------------------------------------ weather
def _get(url, params, tries=8, base_wait=60, timeout=60):
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 429:
                raise requests.exceptions.RetryError("429 rate limited")
            r.raise_for_status()
            return r.json()
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout,
                requests.exceptions.RetryError) as e:
            wait = base_wait * (i + 1)
            print(f"{type(e).__name__}: retrying in {wait}s ({i + 1}/{tries})")
            time.sleep(wait)
    raise RuntimeError("Open-Meteo kept failing; wait an hour and rerun (cached data is kept)")


def _hourly(d, wt):
    h = pd.DataFrame(d["hourly"])
    h["time"] = pd.to_datetime(h["time"])
    return h.set_index("time")[list(VARS)].interpolate(limit=3) * wt


def _finish(acc):
    return (acc / sum(c[2] for c in CITIES.values())).rename(columns=VARS)


def fetch_archive(years, cache="cache"):
    """Historical weather (UTC index), cached per city-year. Complete years only are cached."""
    os.makedirs(cache, exist_ok=True)
    now, acc, ct = pd.Timestamp.now(), None, {}
    for name, (la, lo, wt) in CITIES.items():
        parts = []
        for y in years:
            p = f"{cache}/{name}_{y}.csv"
            if os.path.exists(p):
                parts.append(pd.read_csv(p, parse_dates=["time"]))
                continue
            end = min(pd.Timestamp(f"{y}-12-31"), now - pd.DateOffset(days=6))
            d = _get("https://archive-api.open-meteo.com/v1/archive", {
                "latitude": la, "longitude": lo, "start_date": f"{y}-01-01",
                "end_date": end.strftime("%Y-%m-%d"), "hourly": ",".join(VARS),
                "timezone": "GMT"})
            df = pd.DataFrame(d["hourly"])
            if y < now.year:
                df.to_csv(p, index=False)
            parts.append(df.assign(time=pd.to_datetime(df["time"])))
            print("fetched", name, y)
            time.sleep(10)
        h = pd.concat(parts).drop_duplicates("time").set_index("time")
        h = h[list(VARS)].interpolate(limit=3) * wt
        ct[f"ct_{name}"] = h["temperature_2m"] / wt
        acc = h if acc is None else acc.add(h)
    return pd.concat([_finish(acc), pd.DataFrame(ct)], axis=1)


LIVE_CACHE = "data/weather_live.csv"
LIVE_STATUS = {"ok": True, "detail": "fresh"}


def fetch_live(forecast_days=9):
    """Last 14 days of weather + forecast (UTC index). Falls back to the last good copy if
    Open-Meteo is unavailable, so one bad request doesn't stall the whole website."""
    C = list(CITIES.values())
    try:
        d = _get("https://api.open-meteo.com/v1/forecast", {
            "latitude": ",".join(str(c[0]) for c in C), "longitude": ",".join(str(c[1]) for c in C),
            "hourly": ",".join(VARS), "past_days": 14, "forecast_days": forecast_days,
            "timezone": "GMT"}, tries=2, base_wait=10, timeout=30)
        d = d if isinstance(d, list) else [d]
        acc, ct = None, {}
        for x, c, name in zip(d, C, CITIES):
            h = _hourly(x, c[2])
            ct[f"ct_{name}"] = h["temperature_2m"] / c[2]
            acc = h if acc is None else acc.add(h)
        w = pd.concat([_finish(acc), pd.DataFrame(ct)], axis=1)
        os.makedirs("data", exist_ok=True)
        w.to_csv(LIVE_CACHE)
        LIVE_STATUS.update(ok=True, detail="fresh")
        return w
    except Exception as e:
        if not os.path.exists(LIVE_CACHE):
            raise
        LIVE_STATUS.update(ok=False, detail=f"using an older saved copy ({str(e)[:80]})")
        return pd.read_csv(LIVE_CACHE, index_col=0, parse_dates=True)


# ------------------------------------------------------------------ IESO demand
def fetch_demand(years):
    """IESO hourly Ontario demand, indexed by naive UTC hour start.

    IESO reports are in Eastern *Standard* Time all year (no daylight saving),
    so EST = UTC - 5 always. NOTE: IESO updates these yearly files only about once a day,
    so they lag by up to ~30 hours; recent hours come from fetch_recent_hours()."""
    out = []
    for y in years:
        try:
            r = requests.get(f"https://reports-public.ieso.ca/public/Demand/PUB_Demand_{y}.csv", timeout=30)   # (pandas' own URL reader has no time limit)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text), skiprows=3).dropna(subset=["Ontario Demand"])
        except Exception as e:
            print(f"IESO {y}: {e}")
            continue
        est = pd.to_datetime(df["Date"].astype(str)) + pd.to_timedelta(df["Hour"].astype(int) - 1, unit="h")
        out.append(pd.Series(df["Ontario Demand"].astype(float).values,
                             index=pd.DatetimeIndex(est + pd.DateOffset(hours=5))))
    if not out:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    return pd.concat(out).groupby(level=0).last().sort_index()


def fetch_live_demand():
    """Ontario 5-minute demand for the current IESO hour (timestamps are naive EST).
    Returns the newest reading plus all readings of the hour in 'rows'."""
    r = requests.get("https://reports-public.ieso.ca/public/RealtimeTotals/PUB_RealtimeTotals.xml",
                     timeout=25)
    r.raise_for_status()
    root = ElementTree.fromstring(r.content)
    tag = lambda e: e.tag.split("}")[-1]

    def first(name):
        return next(e.text for e in root.iter() if tag(e) == name)

    base = pd.Timestamp(first("DeliveryDate")) + pd.DateOffset(hours=int(first("DeliveryHour")) - 1)
    rows = []
    for ie in root.iter():
        if tag(ie) != "IntervalEnergy":
            continue
        interval = next((int(c.text) for c in ie.iter() if tag(c) == "Interval"), None)
        mw = None
        for mq in ie.iter():
            if tag(mq) == "MQ":
                kids = {tag(k): k.text for k in mq}
                if kids.get("MarketQuantity") == "ONTARIO DEMAND":
                    mw = float(kids["EnergyMW"])
        if interval is not None and mw is not None:
            rows.append({"timestamp": base + pd.DateOffset(minutes=(interval - 1) * 5), "demand": mw})
    if not rows:
        raise RuntimeError("No Ontario demand intervals found in IESO report")
    return {**rows[-1], "rows": rows, "hour_start": base}


RT_HOURLY = "https://reports-public.ieso.ca/public/RealtimeTotals/PUB_RealtimeTotals_{}.xml"
RECENT_FILE = "data/recent_hours.json"


def _rt_hour(u, need=12):
    """Average Ontario demand of one completed hour (naive UTC start) from IESO's dated 5-minute report
    for that hour (named by EST date + hour ending). None unless at least `need` of its 12 readings are there."""
    est = u - pd.DateOffset(hours=5)
    r = requests.get(RT_HOURLY.format(est.strftime("%Y%m%d") + f"{est.hour + 1:02d}"), timeout=20)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    tag = lambda e: e.tag.split("}")[-1]
    vals = [float(k["EnergyMW"]) for mq in ElementTree.fromstring(r.content).iter() if tag(mq) == "MQ"
            for k in [{tag(c): c.text for c in mq}] if k.get("MarketQuantity") == "ONTARIO DEMAND"]
    return round(sum(vals) / len(vals), 1) if len(vals) >= need else None


def fetch_recent_hours(csv, now, max_hours=72):
    """Completed hours newer than the official yearly file (which IESO updates only about once a day),
    from IESO's per-hour 5-minute reports; their hourly averages match the yearly file to within 1 MW.
    Hours already read are cached in RECENT_FILE, so each one is downloaded once.
    Returns (Series by naive UTC hour start, note)."""
    start = max(csv.index.max() + pd.DateOffset(hours=1) if len(csv) else now, now - pd.DateOffset(hours=max_hours))
    want = list(pd.date_range(start, now - pd.DateOffset(hours=1), freq="h"))
    cache = json.load(open(RECENT_FILE)) if os.path.exists(RECENT_FILE) else {}
    key = lambda u: u.strftime("%Y-%m-%dT%H:00")
    todo = [u for u in want if key(u) not in cache]
    errors = []

    def get(u):
        try:
            # the newest hour may still be filling in; the IESO sometimes leaves a reading out of an older one for good
            return u, _rt_hour(u, 12 if u >= now - pd.DateOffset(hours=1) else 9)
        except Exception as e:
            errors.append(f"{key(u)}: {str(e)[:60]}")
            return u, None
    with ThreadPoolExecutor(8) as pool:
        for u, v in pool.map(get, todo):
            if v is not None:
                cache[key(u)] = v
    oldest = key(now - pd.DateOffset(hours=max_hours + 24))
    cache = {k: v for k, v in sorted(cache.items()) if k >= oldest}
    os.makedirs("data", exist_ok=True)
    json.dump(cache, open(RECENT_FILE, "w"), indent=0)
    s = pd.Series({u: cache[key(u)] for u in want if key(u) in cache}, dtype=float)
    s.index = pd.DatetimeIndex(s.index)
    note = (f"{len(s)}/{len(want)} hours after the yearly file" +
            (f", newest {s.index.max().tz_localize('UTC').tz_convert(TORONTO).strftime('%m-%d %H:00')} Toronto time" if len(s) else "") +
            (f" (first problem: {errors[0]})" if errors else ""))
    if want and not len(s):
        raise RuntimeError("no completed hours found" + (f": {errors[0]}" if errors else ""))
    return s, note


ADEQUACY_BASE = "https://reports-public.ieso.ca/public/Adequacy3/"
OUTLINE_FILE = "docs/adequacy_outline.txt"
VERSIONS_FILE = "data/adequacy_versions.json"
ADEQ_SRC = {}      # naive UTC hour -> name of the IESO file its forecast came from (filled by fetch_adequacy)
ADEQ_PUB = {}      # naive UTC hour -> when that file was published (its Last-Modified time, naive UTC)
_listing = None


def _created_at(content):
    m = re.search(rb"<CreatedAt>([^<]+)</CreatedAt>", content[:3000])
    return m.group(1).decode() if m else None


def _versioned_name(day, created):
    """The permanent, versioned copy (PUB_Adequacy3_YYYYMMDD_vN.xml) of the dated report just read.
    IESO overwrites the plain dated file with each new version but keeps every _vN file, so the versioned
    name lets anyone check later exactly what the site saw. The directory listing is large, so it is read
    only when a day's report has changed since the last run (about twice a day)."""
    global _listing
    cache = json.load(open(VERSIONS_FILE)) if os.path.exists(VERSIONS_FILE) else {}
    if created and cache.get(day, {}).get("created") == created:
        return cache[day]["file"]
    if _listing is None:
        _listing = requests.get(ADEQUACY_BASE, timeout=30).text
    nums = [int(n) for n in re.findall(rf"PUB_Adequacy3_{day}_v(\d+)\.xml", _listing)]
    if not nums or not created:
        return None
    name = f"PUB_Adequacy3_{day}_v{max(nums)}.xml"
    if _created_at(requests.get(ADEQUACY_BASE + name, timeout=20).content) != created:
        return None                                   # a newer version appeared in between: don't guess
    cache = {d: v for d, v in cache.items() if d >= (pd.Timestamp(day) - pd.DateOffset(days=3)).strftime("%Y%m%d")}
    cache[day] = {"created": created, "file": name}
    os.makedirs("data", exist_ok=True)
    json.dump(cache, open(VERSIONS_FILE, "w"), indent=0)
    return name


def _adequacy_groups(content, outline=False):
    """Every hourly series in one Adequacy report, grouped by where it sits in the document.
    (The report is one delivery day per file and also lists imports/exports by neighbouring region.)"""
    root = ElementTree.fromstring(content)
    tag = lambda e: e.tag.split("}")[-1]
    parent = {c: p for p in root.iter() for c in p}

    def path(el, depth=5):
        names, e = [], el
        while e is not None and len(names) < depth:
            names.append(tag(e))
            e = parent.get(e)
        return "/".join(reversed(names))

    is_date = lambda t: bool(t) and len(t.strip()) >= 10 and t.strip()[:4].isdigit() and t.strip()[4] == "-"
    date, groups = None, {}
    for el in root.iter():
        n = tag(el)
        if el.get("DeliveryDate") and is_date(el.get("DeliveryDate")):
            date = el.get("DeliveryDate")[:10]
        if n in ("DeliveryDate", "ForecastDate", "DeliveryDay") and is_date(el.text):
            date = el.text.strip()[:10]
            continue
        kids = {tag(k): (k.text or "").strip() for k in el}
        h = el.get("DeliveryHour") or el.get("Hour") or kids.get("DeliveryHour") or kids.get("Hour")
        mw = next((kids[k] for k in ("EnergyMW", "MW", "Value", "Energy", "Quantity") if kids.get(k)), None)
        if mw is None and (el.get("DeliveryHour") or el.get("Hour")) and (el.text or "").strip():
            mw = el.text.strip()
        if h and mw and date:
            try:
                groups.setdefault(path(el), []).append((date, int(h), float(mw)))
            except ValueError:
                pass
    if outline:
        lines = ["path | hourly values | median | first date-hour"]
        for p, v in groups.items():
            vals = sorted(x[2] for x in v)
            lines.append(f"{p} | {len(v)} | {vals[len(vals) // 2]:.0f} | {v[0][0]} h{v[0][1]}")
        os.makedirs("docs", exist_ok=True)
        with open(OUTLINE_FILE, "w") as fh:
            fh.write("\n".join(lines[:150]) + "\n")
    return groups


def _series_of(rows):
    vals = {}
    for d, h, mw in rows:
        ts = pd.Timestamp(d) + pd.DateOffset(hours=h - 1 + 5)                   # hour-ending EST -> hour start UTC
        vals[ts] = min(vals.get(ts, mw), mw)                                    # peak and average in one place: keep the lower
    return pd.Series(vals).sort_index()


def _choose(groups, actual):
    """Pick the hourly series that is Ontario's demand forecast. Names can't be trusted, so each
    plausible series is compared with the demand that actually happened in the hours the report covers."""
    cands = []
    for p, rows in groups.items():
        s = _series_of(rows)
        if len(s) >= 24 and 5000 <= float(s.median()) <= 40000:
            score = None
            if actual is not None and len(actual):
                common = s.index.intersection(actual.index)
                if len(common) >= 6:
                    score = float((s.loc[common] - actual.loc[common]).abs().mean())
            cands.append((score, p, s, float(s.median())))
    scored = [c for c in cands if c[0] is not None]
    if scored:
        best = min(scored, key=lambda c: c[0])
        if best[0] <= 1000:
            return best
        near = "; ".join(f"{c[1].split('/')[-1]} (off by {c[0]:.0f} MW)" for c in sorted(scored, key=lambda c: c[0])[:4])
        raise RuntimeError(f"no series in the report is close to actual demand; closest: {near}")
    named = [c for c in cands if "demand" in c[1].lower()]
    if named:
        top = max(c[3] for c in named)
        return min((c for c in named if c[3] >= 0.85 * top), key=lambda c: c[3])
    seen = "; ".join(f"{p.split('/')[-1]}({len(v)}, ~{sorted(x[2] for x in v)[len(v) // 2]:.0f})" for p, v in list(groups.items())[:12])
    raise RuntimeError(f"no candidate demand series; groups: {seen or 'none'}. See docs/adequacy_outline.txt")


def adequacy_versions_before(name, back=8):
    """Earlier versions of a versioned Adequacy file (PUB_Adequacy3_YYYYMMDD_vN.xml), newest first:
    [(file name, published UTC, {hour ending: demand forecast MW})]. Used to find when a number first appeared."""
    m = re.match(r"PUB_Adequacy3_(\d{8})_v(\d+)\.xml$", name or "")
    if not m:
        return []
    out = []
    for n in range(int(m.group(2)) - 1, max(int(m.group(2)) - 1 - back, 0), -1):
        f = f"PUB_Adequacy3_{m.group(1)}_v{n}.xml"
        try:
            rr = requests.get(ADEQUACY_BASE + f, timeout=20)
            rr.raise_for_status()
            rows = _adequacy_groups(rr.content).get("DocBody/ForecastDemand/OntarioDemand/ForecastOntDemand/Demand", [])
            pub = pd.Timestamp(parsedate_to_datetime(rr.headers["Last-Modified"])).tz_convert("UTC").tz_localize(None)
        except Exception:
            break
        out.append((f, pub, {h: float(mw) for d, h, mw in rows}))
    return out


def fetch_adequacy(actual=None, days=0, today=None):
    """IESO's Adequacy Report: its hourly demand forecast. The undated newest report is for the furthest delivery
    day published (weeks ahead), so pass days>0 to add the dated daily files from `today` on (days=2: today and
    tomorrow, EST). Returns (Series by naive UTC hour start, note)."""
    r = requests.get(ADEQUACY_BASE + "PUB_Adequacy3.xml", timeout=30)
    r.raise_for_status()
    score, path, s, med = _choose(_adequacy_groups(r.content, outline=True), actual)
    note = f"series '{path.split('/')[-1]}' ({len(s)} h" + (f", avg {score:.0f} MW from actual demand)" if score is not None else ", not checked against actual demand)")
    if days:
        ok, first_err, t_start = 0, None, time.monotonic()
        d0 = (pd.Timestamp(today) if today is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)) - pd.DateOffset(hours=5)
        d0 = d0.normalize()
        for k in range(days):
            if time.monotonic() - t_start > 90:                                  # never let this hold up the update
                first_err = first_err or "stopped after 90 s"
                break
            day = f"{(d0 + pd.DateOffset(days=k)):%Y%m%d}"
            name = f"PUB_Adequacy3_{day}.xml"
            try:
                rr = requests.get(ADEQUACY_BASE + name, timeout=20)
                rr.raise_for_status()
                g = _adequacy_groups(rr.content)
                if path in g:
                    part = _series_of(g[path])
                    s = s.combine_first(part)
                    ok += 1
                    if k < 3:                                  # where the next three days' numbers came from
                        try:
                            src = _versioned_name(day, _created_at(rr.content))
                        except Exception:
                            src = None
                        try:
                            pub = pd.Timestamp(parsedate_to_datetime(rr.headers["Last-Modified"])).tz_convert("UTC").tz_localize(None)
                        except Exception:
                            pub = None
                        for u in part.index:
                            ADEQ_SRC[u] = src or name
                            if pub is not None:
                                ADEQ_PUB[u] = pub
                else:
                    first_err = first_err or f"{name}: different layout"
            except Exception as e:
                first_err = first_err or f"{name}: {str(e)[:70]}"
        note += f"; dated daily files read {ok}/{days}" + (f" (first problem: {first_err})" if first_err else "")
    return s, note


def merge_demand(csv, extra, now):
    """Official hourly file where it exists, plus fresher completed hours from the 5-minute reports."""
    if extra is None or extra.empty:
        return csv
    e = extra[(extra.index < now) & ~extra.index.isin(csv.index)]
    return pd.concat([csv, e]).sort_index()


def bridge_gaps(dem, limit=3):
    """Demand for use as model input: gaps of up to `limit` hours between known hours are filled with a straight line, so
    one missing hour doesn't blank every 24-hour average for a day. Longer gaps, and hours after the newest one, stay empty."""
    if dem.empty:
        return dem
    d = dem.reindex(pd.date_range(dem.index.min(), dem.index.max(), freq="h"))
    gap = d.isna()
    size = gap.groupby((~gap).cumsum()).transform("sum")
    return d.where(~gap | (size > limit), d.interpolate()).dropna()


# ------------------------------------------------------------------ features
def make_features(w, dem):
    f = w.copy()
    f["hdd"] = (BASE_TEMP - f["temp"]).clip(lower=0)
    f["cdd"] = (f["temp"] - BASE_TEMP).clip(lower=0)
    for k in (1, 3, 24):
        f[f"temp_lag{k}"] = f["temp"].shift(k)
    f["temp_roll24"] = f["temp"].rolling(24).mean()
    f["temp_roll72"] = f["temp"].rolling(72).mean()
    f["dtemp3"] = f["temp"] - f["temp_lag3"]
    f["dtemp168"] = f["temp"] - f["temp"].shift(168)

    # Demand lags are computed on the full demand history (not just the weather window),
    # so 1- and 2-week lags exist for every forecast hour.
    d = dem.reindex(pd.date_range(min(dem.index.min(), f.index.min()), f.index.max(), freq="h"))
    for k in (1, 2, 3, 4, 24, 48, 168, 336):
        f[f"dem_lag{k}"] = d.shift(k).reindex(f.index)
    for h in (1, 2):
        f[f"dem_roll24_h{h}"] = d.shift(h).rolling(24).mean().reindex(f.index)
        f[f"dem_trend_h{h}"] = f[f"dem_lag{h}"] - f[f"dem_lag{h + 1}"]
    f["dem_wk_mean"] = d.shift(168).rolling(168).mean().reindex(f.index)
    f["demand"] = d.reindex(f.index)

    loc = f.index.tz_localize("UTC").tz_convert(TORONTO)
    f["hour"], f["dow"] = loc.hour, loc.dayofweek
    f["month"], f["doy"] = loc.month, loc.dayofyear
    day = pd.DatetimeIndex(loc.tz_localize(None).normalize())
    f["hol"] = day.isin(_HOL).astype(int)
    f["hol_before"] = (day + pd.DateOffset(days=1)).isin(_HOL).astype(int)
    f["hol_after"] = (day - pd.DateOffset(days=1)).isin(_HOL).astype(int)
    f["xmas"] = (((loc.month == 12) & (loc.day >= 24)) | ((loc.month == 1) & (loc.day <= 2))).astype(int)
    f["nonwork"] = ((loc.dayofweek >= 5) | (f["hol"].values == 1)).astype(int)

    a, b = 2 * np.pi * np.asarray(loc.hour) / 24, 2 * np.pi * np.asarray(loc.dayofyear) / 365.25
    f["h_s1"], f["h_c1"], f["h_s2"], f["h_c2"] = np.sin(a), np.cos(a), np.sin(2 * a), np.cos(2 * a)
    f["doy_s"], f["doy_c"] = np.sin(b), np.cos(b)
    f["year_frac"] = np.asarray(loc.year) + (np.asarray(loc.dayofyear) - 1) / 365.25
    for k in range(1, 7):
        f[f"dow{k}"] = (np.asarray(loc.dayofweek) == k).astype(int)
    for h in range(24):
        f[f"hr_{h}"] = (np.asarray(loc.hour) == h).astype(int)
    for m in range(1, 13):
        f[f"mo_{m}"] = (np.asarray(loc.month) == m).astype(int)
    return f


# ------------------------------------------------------------------ short-range network (the next 48 hours)
# The 7-day variant can't see any demand from the past week. This network can: it predicts hour u = t + h from
# everything known at the start of hour t (demand through t-1), for every h from 0 to SHORT_HOURS-1.
SHORT_HOURS = 48
SHORT_AT_U = (["temp", "dew", "humidity", "wind", "cloud", "solar", "precip", "snow", "hdd", "cdd", "temp_lag1",
               "temp_lag3", "temp_lag24", "temp_roll24", "temp_roll72", "dtemp3", "dtemp168",
               "dem_lag168", "dem_lag336", "dem_wk_mean", "h_s1", "h_c1", "h_s2", "h_c2", "doy_s", "doy_c",
               "hol", "hol_before", "hol_after", "xmas", "nonwork"]
              + [f"dow{k}" for k in range(1, 7)] + HOUR_ONEHOT)
SHORT_FEATURES = SHORT_AT_U + [
    # demand is given relative to its own recent average, so a slow rise in Ontario's demand from year to year
    # doesn't push the network outside what it was trained on
    "s_last", "s_last2", "s_last3",                                 # newest demand
    "s_dlast24", "s_dlast168", "s_dmean168",                        # ... compared with a day and a week earlier
    "s_same", "s_same2", "s_same_dtemp", "s_same_dsolar", "s_same_nonwork",   # newest known day at the same clock hour
    "s_temp_now", "s_dtemp_now168", "s_solar_now", "s_nonwork_now",           # conditions when the newest demand was measured
    "s_h", "s_near"]                                                # how far ahead
SHORT_BASE = "s_base"      # what the network's change is added to: the same hour last week, shifted by how much
                           # the last 24 hours differ from the same 24 hours a week earlier


def short_features(F, dem, t, h):
    """Inputs of the short-range network. F: make_features() output with an unbroken hourly index. t, h: equal-length
    arrays of run times (naive UTC) and hours ahead. Only demand from before each t is used."""
    t, h = pd.DatetimeIndex(t), np.asarray(h, dtype=int)
    if len(h) and h.max() >= SHORT_HOURS:
        raise ValueError(f"h must be below {SHORT_HOURS}")
    idx = F.index
    iu = idx.get_indexer(t) + h
    d = dem.reindex(pd.date_range(idx[0] - pd.DateOffset(hours=400), idx[-1], freq="h"))
    m24 = d.rolling(24).mean().values
    d, off = d.values, 400
    it = iu - h                                                     # position of t in F
    back = np.where(h < 24, 24, 48)                                 # newest day whose same clock hour is already known
    U = F[SHORT_AT_U].values[iu].astype(float)
    col = {c: F[c].values for c in ("temp", "solar", "nonwork")}
    past = lambda c, i: np.where(i >= 0, col[c][np.maximum(i, 0)], np.nan)
    last = d[off + it - 1]
    level = m24[off + it - 1]
    dlevel = level - m24[off + it - 169]
    j = {c: SHORT_AT_U.index(c) for c in ("dem_lag168", "dem_lag336", "dem_wk_mean")}
    base = U[:, j["dem_lag168"]] + dlevel
    U[:, j["dem_lag168"]] = base - level
    U[:, j["dem_lag336"]] -= U[:, j["dem_wk_mean"]]
    U[:, j["dem_wk_mean"]] -= level
    S = np.column_stack([
        last - level, d[off + it - 2] - level, d[off + it - 3] - level,
        last - d[off + it - 25], last - d[off + it - 169], dlevel,
        d[off + iu - back] - level, d[off + iu - back - 24] - level, col["temp"][iu] - past("temp", iu - back),
        col["solar"][iu] - past("solar", iu - back), past("nonwork", iu - back),
        past("temp", it - 1), past("temp", it - 1) - past("temp", it - 169), past("solar", it - 1), past("nonwork", it - 1),
        h / SHORT_HOURS, np.exp(-h / 4.0), base])
    return pd.DataFrame(np.column_stack([U, S]), columns=SHORT_FEATURES + [SHORT_BASE], index=idx[iu])

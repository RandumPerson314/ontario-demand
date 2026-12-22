"""Improves the neural network's 7-day forecast over its first 48 hours, using the newest demand.

The 7-day network is never shown demand from the past week, so it can't tell when it has been running high or low.
Two things fix that, and the site publishes their average:
  1. correct():  looks at how far off the 7-day network has been lately and removes the part that tends to persist.
                 Its weights are refitted on every hourly run from the network's own recent record (ERR_FILE).
  2. the short-range network (model/nn_short.joblib, trained by train_short.py), which sees the newest demand itself."""
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from features import SHORT_FEATURES, SHORT_HOURS, short_features

ERR_FILE = "data/nn_week_record.json"      # what the 7-day network said for each recent hour, just before it happened
KEEP_DAYS, FIT_DAYS, MIN_FIT = 75, 60, 240
ALPHA = 2e6                                # MW^2 units: strong enough to ignore patterns seen only a few times


def load_record(path=ERR_FILE):
    if not os.path.exists(path):
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    j = json.load(open(path))
    return pd.Series([np.nan if v is None else float(v) for v in j["mw"]],
                     index=pd.date_range(j["start"], periods=len(j["mw"]), freq="h"))


def save_record(rec, now, path=ERR_FILE):
    rec = rec[rec.index >= now - pd.DateOffset(days=KEEP_DAYS)].sort_index()
    if rec.empty:
        return rec
    rec = rec.reindex(pd.date_range(rec.index[0], rec.index[-1], freq="h"))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as fh:
        json.dump(dict(start=rec.index[0].strftime("%Y-%m-%dT%H:00"),
                       mw=[None if np.isnan(v) else int(round(v)) for v in rec]), fh, separators=(",", ":"))
    return rec


def _error_inputs(e, at, h):
    """Summaries of the errors before position(s) `at`, for a forecast h hours later."""
    n = np.concatenate([[0], np.cumsum(~np.isnan(e))])
    c = np.concatenate([[0.0], np.cumsum(np.nan_to_num(e))])

    def mean(k):
        lo = np.maximum(at - k, 0)
        return (c[at] - c[lo]) / np.maximum(n[at] - n[lo], 1)

    first = h // 24 + 1                                   # days back to the newest known error at the same clock hour
    pos = np.array([at + h - 24 * (first + j) for j in range(7)])
    same = np.where(pos >= 0, e[np.maximum(pos, 0)], np.nan)
    cnt = (~np.isnan(same)).sum(0)
    avg = np.nansum(same, axis=0) / np.maximum(cnt, 1)
    return np.column_stack([mean(1), mean(3), mean(24), mean(72), mean(168),
                            np.where(np.isnan(same[0]), avg, same[0]), avg])


def correct(week, rec, dem, now):
    """week: the 7-day network's forecast (Series from `now` on). rec: its record. dem: actual demand.
    Returns the first SHORT_HOURS of `week` with the predictable part of the error removed (None if the record is too short)."""
    if rec.empty:
        return None
    idx = pd.date_range(rec.index[0], now - pd.DateOffset(hours=1), freq="h")
    e = (dem.reindex(idx) - rec.reindex(idx)).values
    n = len(idx)
    out = week.iloc[:SHORT_HOURS].astype(float).copy()
    if n < 168 + MIN_FIT or np.isnan(e[-3:]).all():
        return None
    for u in out.index:
        h = int((u - now) / pd.Timedelta(hours=1))
        at = np.arange(max(168, n - 24 * FIT_DAYS), n - h)
        y = e[at + h]
        ok = ~np.isnan(y)
        if h >= SHORT_HOURS or ok.sum() < MIN_FIT:
            continue
        m = Ridge(alpha=ALPHA, fit_intercept=False).fit(_error_inputs(e, at, h)[ok], y[ok])
        out[u] += float(m.predict(_error_inputs(e, np.array([n]), h))[0])
    return out


def short_forecast(model, F, dem, now):
    """The short-range network's forecast from `now` on (Series). If the newest hour of demand isn't in yet, it runs as
    of an hour or two earlier instead, just looking a little further ahead."""
    for late in range(3):
        t = now - pd.DateOffset(hours=late)
        h = np.arange(late, SHORT_HOURS)
        X = short_features(F.loc[:now + pd.DateOffset(hours=SHORT_HOURS - 1)], dem[dem.index < t], [t] * len(h), h) \
            if F.index[-1] >= now + pd.DateOffset(hours=SHORT_HOURS - 1) else None
        if X is None:
            return None
        X = X.dropna(subset=SHORT_FEATURES)
        if len(X):
            return pd.Series(model.predict(X), index=X.index)
    return None


def improve(week, rec, F, dem, now, model=None):
    """week with its first 48 hours replaced by the average of whichever of the two improvements are available.
    Returns (forecast Series, note)."""
    fixed = correct(week, rec, dem, now)
    short = short_forecast(model, F, dem, now) if model is not None else None
    parts = [p for p in (fixed, short) if p is not None]
    out = week.astype(float).copy()
    if parts:
        best = pd.concat(parts, axis=1).mean(axis=1).reindex(out.index).dropna()
        out[best.index] = best
    names = [n for n, p in (("error correction", fixed), ("48-hour network", short)) if p is not None]
    return out, " + ".join(names) if names else "neither improvement available; using the plain 7-day network"

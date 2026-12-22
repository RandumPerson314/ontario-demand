"""Train the 48-hour neural network:  python train_short.py            (about 5 minutes on 4 cores; no GPU or PyTorch needed)

Weather comes from Open-Meteo's public bulk dataset (tools/bulk_weather.py); add --api to use its web API instead.
First a backtest: trained on the years before TEST_FROM, scored on the later ones. Then the final networks are trained on
everything and saved to model/nn_short.joblib, which update.py uses (see shortrange.py)."""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")       # one core per network; several networks train side by side
import joblib
import numpy as np
import pandas as pd

from features import (SHORT_BASE, SHORT_FEATURES, SHORT_HOURS, fetch_archive, fetch_demand, make_features,
                      short_features)
from models import NumpyMLP, Predictor, fit_mlp_numpy

YEARS = range(2019, pd.Timestamp.now().year + 1)
TEST_FROM = 2025
SEEDS = 5
SETTINGS = dict(hidden=(192, 96), epochs=12, dropout=0.2)
PER_HOUR = 8                       # forecasts made from each hour of history, at randomly chosen distances ahead


def training_rows(F, dem, seed=0):
    """(inputs, actual demand, run time, hours ahead)"""
    rng = np.random.default_rng(seed)
    t = np.repeat(F.index[400:-SHORT_HOURS].values, PER_HOUR)
    h = np.minimum((rng.random(len(t)) ** 1.4 * SHORT_HOURS).astype(int), SHORT_HOURS - 1)    # nearer hours a bit more often
    X = short_features(F, dem, t, h)
    y = dem.reindex(X.index).values
    ok = ~(X.isna().any(axis=1).values | np.isnan(y))
    return X[ok], y[ok], pd.DatetimeIndex(t[ok]), h[ok]


def _one(args):
    X, y, seed = args
    return fit_mlp_numpy(X, y, seed=seed, **SETTINGS)


def fit(X, y, seeds=SEEDS):
    A, d = X[SHORT_FEATURES].values.astype(np.float32), (y - X[SHORT_BASE].values).astype(np.float32)
    mu, sd, ym, ys = A.mean(0), A.std(0) + 1e-6, float(d.mean()), float(d.std())
    Z, d = (A - mu) / sd, (d - ym) / ys
    with ProcessPoolExecutor(min(seeds, os.cpu_count() or 1)) as pool:
        nets = list(pool.map(_one, [(Z, d, s) for s in range(seeds)]))
    nets = [[(W.astype(np.float32), b.astype(np.float32)) for W, b in n] for n in nets]
    return Predictor(NumpyMLP(nets, mu.astype(np.float64), sd.astype(np.float64), ym, ys), SHORT_FEATURES, SHORT_BASE)


if __name__ == "__main__":
    if "--api" in sys.argv:
        w = fetch_archive(YEARS)
    else:
        from tools.bulk_weather import bulk_weather
        w = bulk_weather(YEARS)
    dem = fetch_demand(range(YEARS[0] - 1, YEARS[-1] + 1))
    print(f"weather {w.index[0]} to {w.index[-1]}, demand to {dem.index[-1]}")
    F = make_features(w, dem)
    X, y, t, h = training_rows(F, dem)
    cut = pd.Timestamp(f"{TEST_FROM}-01-01")
    old, new = t + pd.DateOffset(hours=SHORT_HOURS) < cut, t >= cut
    e = np.abs(fit(X[old], y[old], seeds=3).predict(X[new]) - y[new])
    print(f"backtest {TEST_FROM} on ({new.sum()} forecasts, recorded weather): average error by hours ahead")
    for a, b in ((0, 1), (1, 3), (3, 6), (6, 12), (12, 24), (24, 48)):
        k = (h[new] >= a) & (h[new] < b)
        print(f"   {a:2d}-{b - 1:2d} h: {e[k].mean():.0f} MW")
    os.makedirs("model", exist_ok=True)
    joblib.dump(fit(X, y), "model/nn_short.joblib", compress=3)
    print("saved model/nn_short.joblib")

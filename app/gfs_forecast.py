"""Descarga el pronóstico GFS desde Open-Meteo (gratis, sin API key) en el MISMO formato
que el input X de la competencia: (horas, 17, 13, 4) con [RH %, T K, U m/s, V m/s],
fila 0 = norte, columna 0 = oeste, times 'YYYYMMDDHH' en UTC.

Compatible con la interfaz de la plantilla oficial (get_gfs_forecast, make_windows).
El GFS es la ENTRADA del modelo en el producto; nunca se usa para reentrenarlo.

Uso:
    X, times = get_gfs_forecast(forecast_hours=48)
    Xw, tw = make_windows(X, times)                 # (H, 3, 17, 13, 4)
    Xp, tp = get_gfs_forecast(start_date="2024-07-01", end_date="2024-07-03")
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import requests

API = "https://api.open-meteo.com/v1/forecast"
API_HIST = "https://historical-forecast-api.open-meteo.com/v1/forecast"
HOURLY = "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m"
VARS = ["RH", "T", "U", "V"]

LATS = np.round(np.arange(-7.25, -11.25 - 1e-9, -0.25), 2)  # 17, fila 0 = norte
LONS = np.round(np.arange(-79.0, -76.0 + 1e-9, 0.25), 2)    # 13, columna 0 = oeste
assert len(LATS) == 17 and len(LONS) == 13

CHUNK = 60  # puntos por request (URL corta y tolerante a fallos)


def _get(url: str, params: dict, retries: int = 4) -> list[dict]:
    for k in range(retries):
        try:
            r = requests.get(url, params=params, timeout=60)
            r.raise_for_status()
            js = r.json()
            return js if isinstance(js, list) else [js]
        except Exception:
            if k == retries - 1:
                raise
            time.sleep(2 ** k)
    return []


def get_gfs_forecast(forecast_hours: int = 48, past_hours: int = 2,
                     start_date: str | None = None, end_date: str | None = None):
    """Devuelve X (H, 17, 13, 4) y times (H,) 'YYYYMMDDHH' UTC."""
    LAT, LON = np.meshgrid(LATS, LONS, indexing="ij")
    lats, lons = LAT.ravel(), LON.ravel()
    base = {"hourly": HOURLY, "models": "gfs_global", "wind_speed_unit": "ms", "timezone": "GMT"}
    if start_date:
        url = API_HIST
        base.update(start_date=start_date, end_date=end_date or start_date)
    else:
        url = API
        base.update(forecast_hours=forecast_hours, past_hours=past_hours)

    series = []
    for s in range(0, len(lats), CHUNK):
        p = dict(base, latitude=",".join(map(str, lats[s:s + CHUNK])),
                 longitude=",".join(map(str, lons[s:s + CHUNK])))
        series.extend(_get(url, p))
    assert len(series) == lats.size, f"Open-Meteo devolvió {len(series)} de {lats.size} puntos"

    times = pd.to_datetime(series[0]["hourly"]["time"])
    H = len(times)
    X = np.full((H, lats.size, 4), np.nan, np.float32)
    for i, js in enumerate(series):
        h = js["hourly"]
        t = np.asarray(h["temperature_2m"], dtype=np.float32) + 273.15
        rh = np.asarray(h["relative_humidity_2m"], dtype=np.float32)
        ws = np.asarray(h["wind_speed_10m"], dtype=np.float32)
        wd = np.radians(np.asarray(h["wind_direction_10m"], dtype=np.float32))
        X[:, i] = np.stack([rh, t, -ws * np.sin(wd), -ws * np.cos(wd)], -1)
    X = X.reshape(H, 17, 13, 4)
    ok = ~np.isnan(X).any(axis=(1, 2, 3))  # descarta horas incompletas
    return X[ok], np.array(times[ok].strftime("%Y%m%d%H"))


def make_windows(X: np.ndarray, times, k: int = 3):
    """Ventanas [t-(k-1), ..., t] como en el starter: (H, k, 17, 13, 4).
    Si falta una hora previa se repite la más cercana disponible."""
    ts = pd.to_datetime(np.asarray(times).astype(str), format="%Y%m%d%H")
    pos = {t: i for i, t in enumerate(ts)}
    idx = np.zeros((len(ts), k), dtype=np.int64)
    for i, t in enumerate(ts):
        idx[i, k - 1] = i
        for lag in range(1, k):
            j = pos.get(t - pd.Timedelta(hours=lag))
            idx[i, k - 1 - lag] = j if j is not None else idx[i, k - lag]
    return X[idx], np.asarray(times)


if __name__ == "__main__":
    X, t = get_gfs_forecast(forecast_hours=24)
    print(X.shape, t[0], "->", t[-1])
    print("T media (°C):", float(X[..., 1].mean() - 273.15))

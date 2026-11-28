"""Data sintética con el MISMO formato que la oficial de Kaggle.

Sirve para probar todo el pipeline (tests, CI, demo sin internet) sin la data real.
No se usa para entrenar el modelo de la competencia.

    python -m climaandes.synthetic --out data_synth --n_train 400 --n_test 96
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from .features import DEFAULT_GFS_LATS, DEFAULT_GFS_LONS, gaussian_smooth

D = 0.027  # ~3 km en grados


def _dem(LAT, LON):
    # Relieve inspirado en Áncash: costa al oeste, Cordillera Negra, valle del Santa
    # (Callejón de Huaylas), Cordillera Blanca y Conchucos al este. Sólo para pruebas.
    ridge_lon = -77.60 - 0.525 * (LAT + 9.12)  # eje de la Cordillera Blanca
    d = LON - ridge_lon
    base = 3200 / (1 + np.exp(-(d + 0.45) / 0.08))
    blanca = 2300 * np.exp(-(d / 0.06) ** 2) * (0.85 + 0.15 * np.sin(LAT * 20))
    santa = -300 * np.exp(-((d + 0.15) / 0.05) ** 2)
    negra = 700 * np.exp(-((d + 0.3) / 0.08) ** 2)
    return np.clip(base + blanca + santa + negra + 20, 0, 6700)


def _fields(dem, LAT, LON, ts, rng, syn):
    hour_local = (ts.hour.values - 5) % 24
    di = np.cos(2 * np.pi * (hour_local - 14) / 24)[:, None, None]  # máximo 2 p. m.
    elev = dem[None] / 1000.0
    T = 299.0 - 6.5 * elev + di * (3 + 2.5 * elev) + syn[:, 0, None, None] * (1 + 0.3 * np.sin(LAT * 6))[None]
    RH = 75 - 18 * di + 6 * elev * np.sin(LON * 5)[None] + 8 * syn[:, 1, None, None]
    gy, gx = np.gradient(dem)
    U = syn[:, 2, None, None] * 3 - 0.004 * gx[None] * (1 + di) + 1.5 * di * np.sin(LAT * 4)[None]
    V = syn[:, 3, None, None] * 3 - 0.004 * gy[None] * (1 - di) + 1.0
    Y = np.stack([np.clip(RH, 3, 100), T, U, V], axis=-1).astype(np.float32)
    return Y


def make_synthetic(out: str, n_train: int = 400, n_test: int = 96, seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    # grilla fina que cubre todo el dominio GFS
    flats = np.arange(-11.4, -7.1, D)
    flons = np.arange(-79.15, -75.85, D)
    FLAT, FLON = np.meshgrid(flats, flons, indexing="ij")
    fdem = _dem(FLAT, FLON)
    # dominio WRF 70x35 (fila 0 = sur)
    i0 = np.searchsorted(flats, -10.25)
    j0 = np.searchsorted(flons, -78.12)
    wrf_lats, wrf_lons = flats[i0:i0 + 70], flons[j0:j0 + 35]
    dem = fdem[i0:i0 + 70, j0:j0 + 35]

    def gen(start, n):
        ts = pd.date_range(start, periods=int(n * 1.05), freq="h")
        keep = np.sort(rng.choice(len(ts), n, replace=False))  # huecos como la data real
        ts = ts[keep]
        syn = np.cumsum(rng.normal(0, 0.25, (len(ts), 4)), axis=0)
        syn = syn - syn.mean(0)
        Yf = _fields(fdem, FLAT, FLON, ts, rng, syn)
        # GFS = campo suavizado (~27 km) y sesgado, muestreado en la grilla 0.25°
        gi = np.array([np.argmin(abs(flats - la)) for la in DEFAULT_GFS_LATS])
        gj = np.array([np.argmin(abs(flons - lo)) for lo in DEFAULT_GFS_LONS])
        X = np.empty((len(ts), 17, 13, 4), np.float32)
        for k in range(4):
            for n_ in range(len(ts)):
                sm = gaussian_smooth(Yf[n_, ..., k], 4.5)
                X[n_, ..., k] = sm[np.ix_(gi, gj)]
        X[..., 1] += 0.8  # sesgo cálido del modelo global
        X += rng.normal(0, 0.2, X.shape).astype(np.float32)
        Y = Yf[:, i0:i0 + 70, j0:j0 + 35] + rng.normal(0, 0.15, (len(ts), 70, 35, 4)).astype(np.float32)
        Y[..., 0] = np.clip(Y[..., 0], 0, 100)
        return X, Y.astype(np.float32), np.array(ts.strftime("%Y%m%d%H"))

    os.makedirs(out, exist_ok=True)
    Xtr, Ytr, ttr = gen("2024-02-18 00:00", n_train)
    Xte, Yte, tte = gen("2024-07-02 00:00", n_test)
    np.savez_compressed(os.path.join(out, "train.npz"), X=Xtr, Y=Ytr, times=ttr)
    np.savez_compressed(os.path.join(out, "test.npz"), X=Xte, times=tte)
    np.savez_compressed(os.path.join(out, "test_truth.npz"), Y=Yte, times=tte)
    np.savez_compressed(os.path.join(out, "static.npz"), dem=dem.astype(np.float32),
                        gfs_lats=DEFAULT_GFS_LATS, gfs_lons=DEFAULT_GFS_LONS,
                        wrf_lats=wrf_lats, wrf_lons=wrf_lons)
    ids = [f"{t}_{r}_{c}" for t in tte for r in range(70) for c in range(35)]
    pd.DataFrame({"id": ids, "RH": 0.0, "T": 0.0, "U": 0.0, "V": 0.0}).to_csv(
        os.path.join(out, "sample_submission.csv"), index=False)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_synth")
    ap.add_argument("--n_train", type=int, default=400)
    ap.add_argument("--n_test", type=int, default=96)
    a = ap.parse_args()
    print(make_synthetic(a.out, a.n_train, a.n_test))

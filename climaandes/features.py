"""Geometría GFS -> WRF y features estáticas del relieve.

Todo lo que depende sólo de static.npz se calcula una vez y se reutiliza en
entrenamiento, submission y producto (misma función = mismo modelo).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import GFS_SMOOTH_SIGMA_PX, LAPSE_RATE, WRF_DX_M

# Grilla GFS de la plantilla oficial (gfs_forecast.py): fila 0 = norte, columna 0 = oeste.
DEFAULT_GFS_LATS = np.round(np.arange(-7.25, -11.25 - 1e-9, -0.25), 2)
DEFAULT_GFS_LONS = np.round(np.arange(-79.0, -76.0 + 1e-9, 0.25), 2)


def _gauss_kernel(sigma: float) -> np.ndarray:
    r = int(np.ceil(3 * sigma))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def gaussian_smooth(a: np.ndarray, sigma: float) -> np.ndarray:
    """Suavizado gaussiano separable con borde reflejado (sin scipy)."""
    k = _gauss_kernel(sigma)
    r = len(k) // 2
    p = np.pad(a.astype(np.float64), r, mode="reflect")
    p = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 0, p)
    p = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 1, p)
    return p


def _bilinear_index(src: np.ndarray, dst: np.ndarray):
    """Índices y pesos para interpolar de una grilla 1D regular `src` a puntos `dst`."""
    step = src[1] - src[0]
    f = np.clip((dst - src[0]) / step, 0, len(src) - 1)
    i0 = np.floor(f).astype(np.int64)
    i1 = np.minimum(i0 + 1, len(src) - 1)
    w1 = f - i0
    return i0, i1, 1.0 - w1, w1


@dataclass
class Geometry:
    gfs_lats: np.ndarray
    gfs_lons: np.ndarray
    wrf_lats: np.ndarray
    wrf_lons: np.ndarray
    dem: np.ndarray  # (70, 35), fila 0 = sur

    @classmethod
    def from_static(cls, static: dict) -> "Geometry":
        def get(*names, default=None):
            for n in names:
                if n in static:
                    return np.asarray(static[n], dtype=np.float64)
            if default is None:
                raise KeyError(f"static.npz no tiene ninguna de {names}")
            return default

        dem = get("dem", "DEM", "elevation")
        return cls(
            gfs_lats=get("gfs_lats", "lat_gfs", default=DEFAULT_GFS_LATS),
            gfs_lons=get("gfs_lons", "lon_gfs", default=DEFAULT_GFS_LONS),
            wrf_lats=get("wrf_lats", "lat_wrf", "lats"),
            wrf_lons=get("wrf_lons", "lon_wrf", "lons"),
            dem=dem,
        )

    # ------------------------------------------------------------------ interpolación
    def interp_indices(self):
        """(iy0, iy1, ix0, ix1, w00, w01, w10, w11) con forma (70, 35) cada uno."""
        LAT, LON = np.meshgrid(self.wrf_lats, self.wrf_lons, indexing="ij")
        iy0, iy1, wy0, wy1 = _bilinear_index(self.gfs_lats, LAT)
        ix0, ix1, wx0, wx1 = _bilinear_index(self.gfs_lons, LON)
        return (iy0, iy1, ix0, ix1,
                (wy0 * wx0).astype(np.float32), (wy0 * wx1).astype(np.float32),
                (wy1 * wx0).astype(np.float32), (wy1 * wx1).astype(np.float32))

    def upsample(self, X: np.ndarray) -> np.ndarray:
        """Bilineal GFS -> WRF sobre los dos ejes espaciales (-3, -2). Canal al final."""
        iy0, iy1, ix0, ix1, w00, w01, w10, w11 = self.interp_indices()
        w = lambda a: a[..., None]  # noqa: E731
        return (w(w00) * X[..., iy0, ix0, :] + w(w01) * X[..., iy0, ix1, :]
                + w(w10) * X[..., iy1, ix0, :] + w(w11) * X[..., iy1, ix1, :]).astype(np.float32)

    # ------------------------------------------------------------------ relieve
    def dem_smooth(self) -> np.ndarray:
        return gaussian_smooth(self.dem, GFS_SMOOTH_SIGMA_PX)

    def relief_anomaly(self) -> np.ndarray:
        """Altura del píxel de 3 km respecto al relieve suavizado que 've' el GFS (m)."""
        return self.dem - self.dem_smooth()

    def lapse_correction(self) -> np.ndarray:
        """Corrección de T (K) por diferencia de altura, (70, 35)."""
        return (LAPSE_RATE * self.relief_anomaly()).astype(np.float32)

    def static_channels(self) -> np.ndarray:
        """Canales estáticos normalizados (C, 70, 35)."""
        dem = self.dem
        anom = self.relief_anomaly()
        gy, gx = np.gradient(dem, WRF_DX_M)
        slope = np.degrees(np.arctan(np.hypot(gx, gy)))
        aspect = np.arctan2(-gx, -gy)  # 0 = mirando al norte (fila 0 = sur)
        LAT, LON = np.meshgrid(self.wrf_lats, self.wrf_lons, indexing="ij")
        norm = lambda a: (a - a.mean()) / (a.std() + 1e-6)  # noqa: E731
        ch = [
            dem / 2500.0 - 1.0,
            anom / 500.0,
            slope / 30.0,
            np.sin(aspect) * np.minimum(slope / 10.0, 1.0),
            np.cos(aspect) * np.minimum(slope / 10.0, 1.0),
            norm(LAT),
            norm(LON),
            (dem <= 5.0).astype(np.float64),  # mar / costa
        ]
        return np.stack(ch).astype(np.float32)

    def baseline(self, X_t: np.ndarray) -> np.ndarray:
        """Línea base física: GFS(t) interpolado + corrección de T por altura. (..., 70, 35, 4)."""
        b = self.upsample(X_t)
        b[..., 1] += self.lapse_correction()
        return b

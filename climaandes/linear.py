"""Regresión ridge por píxel (MOS clásico de meteorología): segundo miembro del ensamble.

Para cada píxel de 3 km aprende una corrección lineal propia a partir del GFS interpolado
(3 horas x 4 variables), la climatología de esa hora y armónicos de la hora del día.
Es rápido (forma cerrada), muy estable y complementa a la red neuronal.
"""
from __future__ import annotations

import numpy as np

from .config import N_VARS
from .features import Geometry


class PixelRidge:
    def __init__(self, geom: Geometry, clim: np.ndarray, gfs_mean, gfs_std, lam: float = 1.0):
        self.geom = geom
        self.clim = clim.astype(np.float32)
        self.gfs_mean = np.asarray(gfs_mean, np.float32)
        self.gfs_std = np.asarray(gfs_std, np.float32)
        self.lam = lam
        self.coef = None  # (P, F, 4)

    def _features(self, Xw: np.ndarray, hours: np.ndarray) -> np.ndarray:
        """(N, P, F) para un bloque de N horas."""
        N = Xw.shape[0]
        xn = (Xw - self.gfs_mean) / self.gfs_std
        up = self.geom.upsample(xn)  # (N, 3, 70, 35, 4)
        P = up.shape[2] * up.shape[3]
        up = up.transpose(0, 2, 3, 1, 4).reshape(N, P, -1)
        clim = self.clim[hours].reshape(N, P, N_VARS)
        a = 2 * np.pi * hours / 24.0
        tf = np.stack([np.sin(a), np.cos(a), np.sin(2 * a), np.cos(2 * a), np.ones_like(a)], -1)
        tf = np.broadcast_to(tf[:, None, :], (N, P, tf.shape[-1]))
        return np.concatenate([up, clim, tf], axis=-1).astype(np.float32)

    def fit(self, Xw: np.ndarray, Y: np.ndarray, hours: np.ndarray, chunk: int = 256) -> "PixelRidge":
        A = b = None
        for s in range(0, len(Xw), chunk):
            f = self._features(Xw[s:s + chunk], hours[s:s + chunk]).astype(np.float64)
            y = Y[s:s + chunk].reshape(len(f), -1, N_VARS).astype(np.float64)
            a_ = np.einsum("npf,npg->pfg", f, f)
            b_ = np.einsum("npf,npv->pfv", f, y)
            A = a_ if A is None else A + a_
            b = b_ if b is None else b + b_
        F_ = A.shape[-1]
        reg = self.lam * len(Xw) * 1e-3 * np.eye(F_)
        reg[-1, -1] = 0.0  # no regularizar el sesgo
        self.coef = np.linalg.solve(A + reg, b).astype(np.float32)
        return self

    def predict(self, Xw: np.ndarray, hours: np.ndarray, chunk: int = 256) -> np.ndarray:
        H, W = self.geom.dem.shape
        out = []
        for s in range(0, len(Xw), chunk):
            f = self._features(Xw[s:s + chunk], hours[s:s + chunk])
            out.append(np.einsum("npf,pfv->npv", f, self.coef).reshape(len(f), H, W, N_VARS))
        return np.concatenate(out).astype(np.float32)

    def save(self, path: str) -> None:
        np.savez_compressed(path, coef=self.coef, clim=self.clim, gfs_mean=self.gfs_mean,
                            gfs_std=self.gfs_std, lam=self.lam)

    @classmethod
    def load(cls, path: str, geom: Geometry) -> "PixelRidge":
        z = np.load(path)
        m = cls(geom, z["clim"], z["gfs_mean"], z["gfs_std"], float(z["lam"]))
        m.coef = z["coef"]
        return m

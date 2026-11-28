"""Inferencia: la MISMA función se usa para el submission de Kaggle y para el producto."""
from __future__ import annotations

import glob
import json
import os
import time

import numpy as np
import torch

from .data import hour_of_day
from .features import Geometry
from .linear import PixelRidge
from .model import AndesNet, load_checkpoint


class Downscaler:
    """Ensamble AndesNet (n semillas) + ridge por píxel, mezclado por variable."""

    def __init__(self, geom: Geometry, nets: list[AndesNet], ridge: PixelRidge | None,
                 w_net: np.ndarray, device: str = "cpu"):
        self.geom = geom
        self.nets = [n.to(device).eval() for n in nets]
        self.ridge = ridge
        self.w_net = np.asarray(w_net, np.float32)  # (4,) peso de la red por variable
        self.device = device

    @classmethod
    def load(cls, models_dir: str, static: dict, device: str | None = None) -> "Downscaler":
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        geom = Geometry.from_static(static)
        paths = sorted(glob.glob(os.path.join(models_dir, "andesnet_s*.pt")))
        if not paths and os.path.exists(os.path.join(models_dir, "modelo.pt")):
            paths = [os.path.join(models_dir, "modelo.pt")]
        nets = [load_checkpoint(p, geom, map_location=device) for p in paths]
        rpath = os.path.join(models_dir, "ridge.npz")
        ridge = PixelRidge.load(rpath, geom) if os.path.exists(rpath) else None
        if not nets and ridge is None:
            raise FileNotFoundError(f"No hay pesos en {models_dir}. Entrena con: python -m climaandes.train")
        w = np.ones(4, np.float32) if ridge is None else np.full(4, 0.5, np.float32)
        bpath = os.path.join(models_dir, "blend.json")
        if os.path.exists(bpath):
            with open(bpath) as f:
                w = np.asarray(json.load(f)["w_net"], np.float32)
        if not nets:
            w = np.zeros(4, np.float32)
        return cls(geom, nets, ridge, w, device)

    @torch.no_grad()
    def predict_net(self, Xw: np.ndarray, hours: np.ndarray, batch: int = 64) -> np.ndarray:
        out = []
        for s in range(0, len(Xw), batch):
            x = torch.as_tensor(Xw[s:s + batch], device=self.device)
            h = torch.as_tensor(hours[s:s + batch], device=self.device)
            out.append(torch.stack([n(x, h) for n in self.nets]).mean(0).cpu().numpy())
        return np.concatenate(out)

    def predict(self, Xw: np.ndarray, times) -> np.ndarray:
        """Xw: (N, 3, 17, 13, 4) GFS físico; times 'YYYYMMDDHH' UTC -> (N, 70, 35, 4)."""
        Xw = np.asarray(Xw, np.float32)
        hours = hour_of_day(times)
        if not self.nets:
            return self._clip(self.ridge.predict(Xw, hours))
        p = self.predict_net(Xw, hours)
        if self.ridge is not None and (self.w_net < 1).any():
            p = self.w_net * p + (1 - self.w_net) * self.ridge.predict(Xw, hours)
        return self._clip(p)

    @staticmethod
    def _clip(p: np.ndarray) -> np.ndarray:
        p[..., 0] = np.clip(p[..., 0], 0.0, 100.0)  # RH físico
        return p

    def benchmark(self, Xw: np.ndarray, times) -> float:
        t0 = time.perf_counter()
        self.predict(Xw, times)
        return time.perf_counter() - t0

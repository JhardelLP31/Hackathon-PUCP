"""AndesNet: U-Net residual condicionada para downscaling GFS (27 km) -> WRF (3 km).

El modelo es *autocontenido*: recibe las ventanas crudas del GFS en unidades físicas
(B, 3, 17, 13, 4) y la hora UTC, y devuelve el mapa de 3 km (B, 70, 35, 4) en unidades
físicas. La geometría, el relieve, la climatología y la normalización viajan como
buffers dentro del state_dict, así que Kaggle y el producto usan exactamente el mismo
objeto y no hay forma de desalinear el pre-procesamiento.

Ideas clave
- Línea base física: GFS interpolado + corrección de T por altura (gradiente térmico).
  La red sólo aprende el residuo, que es mucho más fácil.
- Relieve a 3 km (altura, anomalía respecto al GFS, pendiente, orientación, costa).
- Contexto sinóptico: un MLP ve toda la grilla GFS (3 horas) y modula cada bloque de
  la U-Net vía FiLM junto con la hora del día.
- Climatología por hora como canal extra (prior local, de la data oficial).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import N_VARS, WINDOW
from .features import Geometry


# --------------------------------------------------------------------------- bloques
class FiLMResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, emb: int, dropout: float = 0.0):
        super().__init__()
        self.n1 = nn.GroupNorm(min(8, cin), cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.film = nn.Linear(emb, 2 * cout)
        self.n2 = nn.GroupNorm(min(8, cout), cout)
        self.drop = nn.Dropout2d(dropout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.film(e)[:, :, None, None].chunk(2, dim=1)
        h = self.n2(h) * (1 + s) + b
        h = self.c2(self.drop(F.silu(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    def __init__(self, cin: int, cout: int, emb: int, widths=(48, 96, 144, 192), dropout=0.05):
        super().__init__()
        self.inc = nn.Conv2d(cin, widths[0], 3, padding=1)
        self.down_blocks = nn.ModuleList()
        self.downs = nn.ModuleList()
        for i, w in enumerate(widths):
            self.down_blocks.append(nn.ModuleList([
                FiLMResBlock(widths[i - 1] if i else widths[0], w, emb, dropout),
                FiLMResBlock(w, w, emb, dropout),
            ]))
            if i < len(widths) - 1:
                self.downs.append(nn.Conv2d(w, w, 3, stride=2, padding=1))
        self.mid = nn.ModuleList([FiLMResBlock(widths[-1], widths[-1], emb, dropout),
                                  FiLMResBlock(widths[-1], widths[-1], emb, dropout)])
        self.up_blocks = nn.ModuleList()
        self.ups = nn.ModuleList()
        for i in reversed(range(len(widths) - 1)):
            self.ups.append(nn.Conv2d(widths[i + 1], widths[i], 3, padding=1))
            self.up_blocks.append(nn.ModuleList([
                FiLMResBlock(2 * widths[i], widths[i], emb, dropout),
                FiLMResBlock(widths[i], widths[i], emb, dropout),
            ]))
        self.out_norm = nn.GroupNorm(8, widths[0])
        self.out = nn.Conv2d(widths[0], cout, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, e):
        h = self.inc(x)
        skips = []
        for i, blocks in enumerate(self.down_blocks):
            for b in blocks:
                h = b(h, e)
            if i < len(self.downs):
                skips.append(h)
                h = self.downs[i](h)
        for b in self.mid:
            h = b(h, e)
        for up, blocks in zip(self.ups, self.up_blocks):
            skip = skips.pop()
            h = up(F.interpolate(h, size=skip.shape[-2:], mode="nearest"))
            h = torch.cat([h, skip], dim=1)
            for b in blocks:
                h = b(h, e)
        return self.out(F.silu(self.out_norm(h)))


# --------------------------------------------------------------------------- modelo
class AndesNet(nn.Module):
    """Downscaler completo: GFS crudo + hora -> WRF 3 km en unidades físicas."""

    def __init__(self, geom: Geometry, stats: dict, base: str = "gfs",
                 widths=(48, 96, 144, 192), emb: int = 128, dropout: float = 0.05):
        super().__init__()
        assert base in ("gfs", "clim")
        self.base_mode = base
        self.config = dict(base=base, widths=list(widths), emb=emb, dropout=dropout)
        H, W = geom.dem.shape
        self.out_hw = (H, W)
        # padding a múltiplo de 2**(niveles-1)
        m = 2 ** (len(widths) - 1)
        self.pad_hw = (math.ceil(H / m) * m - H, math.ceil(W / m) * m - W)

        iy0, iy1, ix0, ix1, w00, w01, w10, w11 = geom.interp_indices()
        for n, a in dict(iy0=iy0, iy1=iy1, ix0=ix0, ix1=ix1).items():
            self.register_buffer(n, torch.as_tensor(a, dtype=torch.long))
        self.register_buffer("w_interp", torch.as_tensor(np.stack([w00, w01, w10, w11])))
        self.register_buffer("lapse", torch.as_tensor(geom.lapse_correction()))
        self.register_buffer("static", torch.as_tensor(geom.static_channels()))
        for k in ("gfs_mean", "gfs_std", "y_mean", "y_std", "res_std", "clim"):
            self.register_buffer(k, torch.as_tensor(np.asarray(stats[k], dtype=np.float32)))

        n_gfs = WINDOW * N_VARS
        cin = n_gfs + N_VARS + N_VARS + self.static.shape[0]  # ventana + base + clim + relieve
        gh, gw = geom.gfs_lats.size, geom.gfs_lons.size
        self.context = nn.Sequential(
            nn.Flatten(), nn.Linear(n_gfs * gh * gw + 4, 256), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(256, emb), nn.SiLU(),
        )
        self.unet = UNet(cin, N_VARS, emb, widths, dropout)

    # ----------------------------------------------------------------- helpers
    def interp(self, x):
        """x: (..., 17, 13, C) -> (..., 70, 35, C) bilineal con índices precomputados."""
        w = self.w_interp
        return (w[0, ..., None] * x[..., self.iy0, self.ix0, :] + w[1, ..., None] * x[..., self.iy0, self.ix1, :]
                + w[2, ..., None] * x[..., self.iy1, self.ix0, :] + w[3, ..., None] * x[..., self.iy1, self.ix1, :])

    def baseline(self, xw):
        b = self.interp(xw[:, -1])
        return torch.cat([b[..., :1], b[..., 1:2] + self.lapse[..., None], b[..., 2:]], dim=-1)

    @staticmethod
    def time_features(hour, doy=None):
        a = 2 * math.pi * hour.float() / 24.0
        feats = [torch.sin(a), torch.cos(a), torch.sin(2 * a), torch.cos(2 * a)]
        return torch.stack(feats, dim=-1)

    # ----------------------------------------------------------------- forward
    def forward(self, xw: torch.Tensor, hour: torch.Tensor) -> torch.Tensor:
        """xw: (B, 3, 17, 13, 4) físico; hour: (B,) entero UTC -> (B, 70, 35, 4) físico."""
        B = xw.shape[0]
        xn = (xw - self.gfs_mean) / self.gfs_std
        up = self.interp(xn)  # (B, 3, 70, 35, 4)
        up = up.permute(0, 1, 4, 2, 3).reshape(B, -1, *self.out_hw)
        base = self.baseline(xw)
        clim_h = self.clim[hour.long()]
        anchor = base if self.base_mode == "gfs" else clim_h
        to_ch = lambda y: ((y - self.y_mean) / self.y_std).permute(0, 3, 1, 2)  # noqa: E731
        x = torch.cat([up, to_ch(base), to_ch(clim_h), self.static.expand(B, -1, -1, -1)], dim=1)
        e = self.context(torch.cat([xn.flatten(1), self.time_features(hour)], dim=1))
        ph, pw = self.pad_hw
        x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        r = self.unet(x, e)[..., : self.out_hw[0], : self.out_hw[1]]
        return anchor + r.permute(0, 2, 3, 1) * self.res_std


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def compute_stats(X: np.ndarray, Y: np.ndarray, hours: np.ndarray, geom: Geometry,
                  clim: np.ndarray, base: str = "gfs") -> dict:
    """Estadísticos de normalización (sólo con el set de entrenamiento)."""
    gfs_mean = X.mean(axis=(0, 1, 2))
    gfs_std = X.std(axis=(0, 1, 2)) + 1e-3
    y_mean = Y.mean(axis=(0, 1, 2))
    y_std = Y.std(axis=(0, 1, 2)) + 1e-3
    if base == "gfs":
        anchor = geom.baseline(X)
    else:
        anchor = clim[hours]
    res_std = (Y - anchor).std(axis=(0, 1, 2)) + 1e-3
    return dict(gfs_mean=gfs_mean, gfs_std=gfs_std, y_mean=y_mean, y_std=y_std,
                res_std=res_std, clim=clim)


def save_checkpoint(model: AndesNet, path: str, extra: dict | None = None) -> None:
    """Guarda SOLO pesos + buffers + config (sin optimizador), como pide el reto."""
    torch.save({"state_dict": model.state_dict(), "config": model.config, "extra": extra or {}}, path)


def load_checkpoint(path: str, geom: Geometry, map_location="cpu") -> AndesNet:
    ck = torch.load(path, map_location=map_location, weights_only=False)
    sd = ck["state_dict"]
    stats = {k: sd[k].cpu().numpy() for k in ("gfs_mean", "gfs_std", "y_mean", "y_std", "res_std", "clim")}
    cfg = ck["config"]
    m = AndesNet(geom, stats, base=cfg["base"], widths=tuple(cfg["widths"]), emb=cfg["emb"],
                 dropout=cfg["dropout"])
    m.load_state_dict(sd)
    return m.eval()

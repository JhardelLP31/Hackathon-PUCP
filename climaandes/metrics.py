"""Métrica oficial del leaderboard.

score = 1 - mean_v( RMSE_v(pred) / RMSE_v(climatología) )
Mayor es mejor; 0 = climatología por hora, 1 = perfecto.
"""
from __future__ import annotations

import numpy as np

from .config import VARS
from .data import hour_of_day


def rmse_per_var(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    return np.sqrt(((pred.astype(np.float64) - true) ** 2).mean(axis=(0, 1, 2)))


def clim_rmse(clim: np.ndarray, Y: np.ndarray, times) -> np.ndarray:
    return rmse_per_var(clim[hour_of_day(times)], Y)


def score(pred: np.ndarray, true: np.ndarray, ref_rmse: np.ndarray) -> tuple[float, dict]:
    r = rmse_per_var(pred, true)
    s = 1.0 - float((r / ref_rmse).mean())
    return s, {v: round(float(x), 4) for v, x in zip(VARS, r)}

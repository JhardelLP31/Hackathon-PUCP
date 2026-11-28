"""Carga de la data oficial, ventanas temporales, climatología y split de validación."""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import N_VARS, WINDOW


def find_file(name: str, roots: tuple[str, ...] = ("data", "../data", "/kaggle/input")) -> str:
    """Busca un archivo de la competencia en las rutas habituales (local, Kaggle, Colab)."""
    for root in roots:
        direct = os.path.join(root, name)
        if os.path.exists(direct):
            return direct
        hits = glob.glob(os.path.join(root, "**", name), recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError(f"No encuentro {name} en {roots}. Descárgalo de Kaggle a data/.")


def as_time_strings(times) -> np.ndarray:
    """Normaliza times (bytes, int o str) a strings 'YYYYMMDDHH'."""
    out = []
    for t in np.asarray(times).ravel():
        if isinstance(t, bytes):
            t = t.decode()
        out.append(str(t)[:10])
    return np.array(out)


def to_datetime(times) -> pd.DatetimeIndex:
    return pd.to_datetime(as_time_strings(times), format="%Y%m%d%H")


def hour_of_day(times) -> np.ndarray:
    return to_datetime(times).hour.values.astype(np.int64)


@dataclass
class Split:
    X: np.ndarray
    times: np.ndarray
    Y: np.ndarray | None = None


@dataclass
class Dataset:
    train: Split
    test: Split
    static: dict


def load_dataset(data_dir: str | None = None) -> Dataset:
    if data_dir:
        tr = np.load(os.path.join(data_dir, "train.npz"), allow_pickle=True)
        te = np.load(os.path.join(data_dir, "test.npz"), allow_pickle=True)
        st = np.load(os.path.join(data_dir, "static.npz"), allow_pickle=True)
    else:
        tr = np.load(find_file("train.npz"), allow_pickle=True)
        te = np.load(find_file("test.npz"), allow_pickle=True)
        st = np.load(find_file("static.npz"), allow_pickle=True)
    train = Split(tr["X"].astype(np.float32), as_time_strings(tr["times"]), tr["Y"].astype(np.float32))
    test = Split(te["X"].astype(np.float32), as_time_strings(te["times"]))
    static = {k: st[k] for k in st.files}
    return Dataset(train, test, static)


def make_windows(X: np.ndarray, times, k: int = WINDOW) -> np.ndarray:
    """Ventanas [t-(k-1), ..., t] -> (N, k, 17, 13, 4).

    Igual que el starter: si falta una hora previa (hueco en la data), se repite la
    más cercana disponible (la siguiente hora hacia t).
    """
    ts = to_datetime(times)
    pos = {t: i for i, t in enumerate(ts)}
    idx = np.zeros((len(ts), k), dtype=np.int64)
    for i, t in enumerate(ts):
        idx[i, k - 1] = i
        for lag in range(1, k):
            j = pos.get(t - pd.Timedelta(hours=lag))
            idx[i, k - 1 - lag] = j if j is not None else idx[i, k - lag]
    return X[idx]


def climatology(Y: np.ndarray, times) -> np.ndarray:
    """Media por hora del día (UTC): (24, 70, 35, 4). Horas sin datos -> media global."""
    h = hour_of_day(times)
    glob_mean = Y.mean(axis=0)
    clim = np.empty((24,) + Y.shape[1:], dtype=np.float32)
    for hh in range(24):
        m = h == hh
        clim[hh] = Y[m].mean(axis=0) if m.any() else glob_mean
    return clim


def time_split(times, val_days: int = 14) -> tuple[np.ndarray, np.ndarray]:
    """Validación temporal: las últimas `val_days` días del train (nunca split aleatorio)."""
    ts = to_datetime(times)
    cut = ts.max() - pd.Timedelta(days=val_days)
    val = np.asarray(ts > cut)
    return np.where(~val)[0], np.where(val)[0]


def check_shapes(ds: Dataset) -> None:
    assert ds.train.X.ndim == 4 and ds.train.X.shape[-1] == N_VARS, ds.train.X.shape
    assert ds.train.Y is not None and ds.train.Y.shape[-1] == N_VARS, ds.train.Y.shape
    assert ds.test.X.shape[1:] == ds.train.X.shape[1:]

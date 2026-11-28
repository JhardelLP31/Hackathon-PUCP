"""Servicio de pronóstico: GFS -> AndesNet -> mapas de 3 km, con caché.

Escalabilidad: el modelo corre UNA vez por ciclo GFS (cada 1-6 h), no por usuario.
Todas las consultas (mapas, puntos, alertas, mensajes) se sirven desde la última corrida
en memoria/disco, así que el costo por usuario es O(1) y Open-Meteo recibe ~221 llamadas
por ciclo, sin importar cuántos usuarios haya.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from climaandes.data import make_windows  # noqa: E402
from climaandes.features import Geometry  # noqa: E402
from climaandes.inference import Downscaler  # noqa: E402

log = logging.getLogger("qasa")


@dataclass
class Settings:
    models_dir: str = os.getenv("QASA_MODELS_DIR", str(ROOT / "models"))
    data_dir: str = os.getenv("QASA_DATA_DIR", str(ROOT / "data"))
    source: str = os.getenv("QASA_SOURCE", "gfs")  # gfs (Open-Meteo en vivo) | replay (test.npz)
    hours: int = int(os.getenv("QASA_HOURS", "48"))
    ttl_hours: float = float(os.getenv("QASA_TTL_HOURS", "3"))
    cache_dir: str = os.getenv("QASA_CACHE_DIR", str(ROOT / ".cache"))
    replay_start: str = os.getenv("QASA_REPLAY_START", "0")  # índice o "coldest"
    allow_baseline: bool = os.getenv("QASA_ALLOW_BASELINE", "0") == "1"


@dataclass
class ForecastRun:
    times: np.ndarray           # (H,) 'YYYYMMDDHH' UTC
    pred: np.ndarray            # (H, 70, 35, 4) físico
    issued_utc: str
    source: str
    model: str
    inference_s: float
    meta: dict = field(default_factory=dict)


class _BaselineModel:
    """SOLO desarrollo: interpolación + gradiente térmico. No es el modelo de la competencia."""

    def __init__(self, geom: Geometry):
        self.geom = geom

    def predict(self, Xw, times):
        return self.geom.baseline(Xw[:, -1])


class ForecastService:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or Settings()
        static = dict(np.load(os.path.join(self.s.data_dir, "static.npz"), allow_pickle=True))
        self.geom = Geometry.from_static(static)
        try:
            self.model = Downscaler.load(self.s.models_dir, static)
            w = [round(float(x), 2) for x in self.model.w_net]
            self.model_name = f"AndesNet x{len(self.model.nets)} + ridge por píxel (peso red RH/T/U/V = {w})"
        except FileNotFoundError:
            if not self.s.allow_baseline:
                raise
            log.warning("Sin pesos: usando línea base física (NO válida para la competencia)")
            self.model = _BaselineModel(self.geom)
            self.model_name = "línea base física (sin pesos entrenados)"
        self._run: ForecastRun | None = None
        self._lock = threading.Lock()
        Path(self.s.cache_dir).mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------------------- fuentes
    def _fetch_gfs(self):
        from gfs_forecast import get_gfs_forecast
        X, times = get_gfs_forecast(forecast_hours=self.s.hours, past_hours=2)
        return X, times, 2

    def _fetch_replay(self):
        z = np.load(os.path.join(self.s.data_dir, "test.npz"), allow_pickle=True)
        X, times = z["X"].astype(np.float32), np.array([str(t)[:10] for t in z["times"]])
        n = min(self.s.hours + 2, len(X))
        if self.s.replay_start == "coldest":
            tmin = np.array([X[i:i + n, ..., 1].min() for i in range(0, max(1, len(X) - n), 6)])
            start = int(np.argmin(tmin)) * 6
        else:
            start = int(self.s.replay_start)
        return X[start:start + n], times[start:start + n], 2 if start + 2 < len(X) else 0

    # ----------------------------------------------------------------- ciclo
    def refresh(self) -> ForecastRun:
        with self._lock:
            src = self.s.source
            X, times, skip = self._fetch_replay() if src == "replay" else self._fetch_gfs()
            Xw = make_windows(X, times)
            t0 = time.perf_counter()
            pred = self.model.predict(Xw, times)
            dt = time.perf_counter() - t0
            run = ForecastRun(times=np.asarray(times)[skip:], pred=pred[skip:].astype(np.float32),
                              issued_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                              source="GFS Open-Meteo" if src == "gfs" else "replay test.npz (GFS oficial)",
                              model=self.model_name, inference_s=round(dt, 3))
            self._run = run
            self._save(run)
            log.info("Corrida lista: %d horas, inferencia %.2fs", len(run.times), dt)
            return run

    def get(self) -> ForecastRun:
        run = self._run or self._load()
        if run is None or self._age_h(run) > self.s.ttl_hours:
            try:
                return self.refresh()
            except Exception as e:  # sin internet: servir la última corrida conocida
                if run is None:
                    raise
                log.warning("Refresh falló (%s); sirviendo caché", e)
                run.meta["stale"] = True
        self._run = run
        return run

    def start_scheduler(self) -> None:
        def loop():
            while True:
                try:
                    self.refresh()
                except Exception as e:
                    log.warning("Refresh programado falló: %s", e)
                time.sleep(self.s.ttl_hours * 3600)
        threading.Thread(target=loop, daemon=True, name="qasa-refresh").start()

    # ----------------------------------------------------------------- caché
    def _cache_path(self) -> Path:
        return Path(self.s.cache_dir) / f"run_{self.s.source}.npz"

    def _save(self, run: ForecastRun) -> None:
        meta = dict(issued_utc=run.issued_utc, source=run.source, model=run.model, inference_s=run.inference_s)
        np.savez_compressed(self._cache_path(), times=run.times, pred=run.pred.astype(np.float16),
                            meta=json.dumps(meta))

    def _load(self) -> ForecastRun | None:
        p = self._cache_path()
        if not p.exists():
            return None
        z = np.load(p, allow_pickle=False)
        m = json.loads(str(z["meta"]))
        return ForecastRun(times=z["times"].astype(str), pred=z["pred"].astype(np.float32), **m)

    @staticmethod
    def _age_h(run: ForecastRun) -> float:
        t = datetime.strptime(run.issued_utc, "%Y-%m-%d %H:%M UTC").replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - t).total_seconds() / 3600

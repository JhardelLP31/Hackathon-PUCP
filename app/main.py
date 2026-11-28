"""Qasa · API + web app.

    uvicorn app.main:app --reload            # desde la raíz del repo
    QASA_SOURCE=replay uvicorn app.main:app  # demo sin internet con el GFS oficial de test.npz
"""
from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .alerts import Grid, climber_alert, derived, farmer_alert, local_times, municipal_report
from .messages import climber_message, farmer_message, llm_message
from .service import ForecastService

logging.basicConfig(level=logging.INFO)
HERE = Path(__file__).resolve().parent
app = FastAPI(title="Qasa · Heladas a 3 km", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"])

LAYERS = {"t_c": "Temperatura (°C)", "rh": "Humedad relativa (%)", "viento": "Viento (m/s)",
          "sensacion_c": "Sensación térmica (°C)", "rocio_c": "Punto de rocío (°C)"}


@lru_cache(maxsize=1)
def service() -> ForecastService:
    s = ForecastService()
    if os.getenv("QASA_SCHEDULER", "0") == "1":
        s.start_scheduler()
    return s


@lru_cache(maxsize=1)
def places() -> list[dict]:
    g = grid()
    out = []
    for p in json.loads((HERE / "places.json").read_text(encoding="utf-8"))["lugares"]:
        px = g.pixel(p["lat"], p["lon"])
        if px:
            out.append({**p, "fila": px[0], "col": px[1], "alt_3km": round(float(g.dem[px]), 0)})
    return out


def grid() -> Grid:
    geo = service().geom
    return Grid(geo.wrf_lats, geo.wrf_lons, geo.dem)


_ANALYSIS: dict = {}


def analysis():
    """Alertas de todos los lugares, recalculadas sólo cuando cambia la corrida."""
    run = service().get()
    if _ANALYSIS.get("key") != run.issued_utc + run.source:
        d = derived(run.pred)
        fa = {p["id"]: farmer_alert(d, p["fila"], p["col"], run.times) for p in places() if p["tipo"] != "ruta"}
        cl = {p["id"]: climber_alert(d, p["fila"], p["col"], run.times) for p in places() if p["tipo"] == "ruta"}
        _ANALYSIS.update(key=run.issued_utc + run.source, run=run, d=d, farmer=fa, climber=cl,
                         muni=municipal_report(d, grid(), fa, places()))
    return _ANALYSIS


def _place(pid: str) -> dict:
    for p in places():
        if p["id"] == pid:
            return p
    raise HTTPException(404, f"Lugar {pid} no está en el dominio")


# --------------------------------------------------------------------------- API
@app.get("/api/health")
def health():
    a = analysis()
    run = a["run"]
    return {"ok": True, "emitido": run.issued_utc, "fuente": run.source, "modelo": run.model,
            "inferencia_s": run.inference_s, "horas": len(run.times), "stale": run.meta.get("stale", False)}


@app.get("/api/meta")
def meta():
    a = analysis()
    g = grid()
    tl = local_times(a["run"].times)
    return {"lats": np.round(g.lats, 4).tolist(), "lons": np.round(g.lons, 4).tolist(),
            "dem": np.round(g.dem).astype(int).tolist(),
            "horas_utc": a["run"].times.tolist(), "horas_local": [t.strftime("%a %d %H:%M") for t in tl],
            "capas": LAYERS, "lugares": places(), "run": health()}


@app.get("/api/mapa")
def mapa(capa: str = "t_c", hora: int = 0, agregado: str | None = Query(None, pattern="^(min|max)$")):
    a = analysis()
    if capa not in LAYERS:
        raise HTTPException(400, f"capa debe ser una de {list(LAYERS)}")
    arr = a["d"][capa]
    if agregado == "min":
        f = arr.min(0)
    elif agregado == "max":
        f = arr.max(0)
    else:
        f = arr[int(np.clip(hora, 0, len(arr) - 1))]
    return {"capa": capa, "hora": hora, "valores": np.round(f, 1).tolist(),
            "min": round(float(f.min()), 1), "max": round(float(f.max()), 1)}


@app.get("/api/punto")
def punto(lat: float, lon: float):
    a = analysis()
    px = grid().pixel(lat, lon)
    if px is None:
        raise HTTPException(404, "Fuera del dominio de 3 km")
    r, c = px
    d = a["d"]
    return {"fila": r, "col": c, "alt_m": round(float(grid().dem[r, c])),
            "horas_local": [t.strftime("%a %d %H:%M") for t in local_times(a["run"].times)],
            **{k: np.round(d[k][:, r, c], 1).tolist() for k in LAYERS},
            "helada": farmer_alert(d, r, c, a["run"].times)}


@app.get("/api/alertas")
def alertas(perfil: str = Query("agricultor", pattern="^(agricultor|andinista|municipio)$")):
    a = analysis()
    if perfil == "municipio":
        return a["muni"]
    src = a["farmer"] if perfil == "agricultor" else a["climber"]
    out = [{**{k: p[k] for k in ("id", "nombre", "provincia", "lat", "lon", "alt_3km")}, **src[p["id"]]}
           for p in places() if p["id"] in src]
    rank = {"rojo": 0, "naranja": 1, "amarillo": 2, "vigilancia": 3, "verde": 4}
    return sorted(out, key=lambda x: rank[x["nivel"]])


@app.get("/api/mensaje/{pid}", response_class=PlainTextResponse)
def mensaje(pid: str, lang: str = Query("es", pattern="^(es|qu)$"), llm: bool = False):
    a = analysis()
    p = _place(pid)
    if p["tipo"] == "ruta":
        al = a["climber"][pid]
        base = climber_message(p["nombre"], al, lang)
    else:
        al = a["farmer"][pid]
        base = farmer_message(p["nombre"], al, lang)
    if llm:
        return llm_message(json.dumps({"lugar": p["nombre"], **al}, ensure_ascii=False), lang) or base
    return base


@app.post("/api/refresh")
def refresh():
    service().refresh()
    _ANALYSIS.clear()
    return health()


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")

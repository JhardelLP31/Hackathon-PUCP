"""Reglas de decisión sobre los mapas de 3 km.

Usuario principal: familias agricultoras de los valles de Áncash (Callejón de Huaylas y
Conchucos). Decisión: ¿protejo mi chacra y mis animales esta noche?
Usuarios secundarios: andinistas/guías (¿subo mañana y a qué hora?) y municipalidades
(¿qué provincias priorizo y cuánta área agrícola se expone?).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TZ_OFFSET_H = -5  # Perú, sin horario de verano
LEVELS = ["verde", "vigilancia", "amarillo", "naranja", "rojo"]
LEVEL_RANK = {k: i for i, k in enumerate(LEVELS)}


# --------------------------------------------------------------------------- física
def wind_speed(u, v):
    return np.hypot(u, v)


def dewpoint_c(t_c, rh):
    a, b = 17.62, 243.12
    g = np.log(np.clip(rh, 1, 100) / 100.0) + a * t_c / (b + t_c)
    return b * g / (a - g)


def wind_chill_c(t_c, ws_ms):
    """Sensación térmica (fórmula de Environment Canada); fuera de rango = T."""
    v = ws_ms * 3.6
    wc = 13.12 + 0.6215 * t_c - 11.37 * v ** 0.16 + 0.3965 * t_c * v ** 0.16
    return np.where((t_c <= 10) & (v > 4.8), wc, t_c)


def derived(pred: np.ndarray) -> dict:
    """pred (..., 4) [RH, T K, U, V] -> variables útiles para el usuario."""
    rh, t, u, v = (pred[..., i] for i in range(4))
    tc = t - 273.15
    ws = wind_speed(u, v)
    return {"t_c": tc, "rh": rh, "viento": ws, "rocio_c": dewpoint_c(tc, rh),
            "sensacion_c": wind_chill_c(tc, ws), "u": u, "v": v}


def local_times(times) -> pd.DatetimeIndex:
    return pd.to_datetime(np.asarray(times).astype(str), format="%Y%m%d%H") + pd.Timedelta(hours=TZ_OFFSET_H)


# --------------------------------------------------------------------------- niveles
def frost_level(tmin_c: float) -> str:
    if tmin_c <= -4:
        return "rojo"
    if tmin_c <= -2:
        return "naranja"
    if tmin_c <= 0:
        return "amarillo"
    if tmin_c <= 2:
        return "vigilancia"
    return "verde"


RECOMENDACIONES = {
    "rojo": ["Riega ligeramente la chacra en la tarde: el suelo húmedo guarda calor.",
             "Cubre almácigos y hortalizas con mantas, paja o plástico antes de las 6 p. m.",
             "Cosecha lo que ya esté maduro (papa, haba, maíz choclo).",
             "Guarda alpacas, ovejas y cuyes en cobertizo; abrígalos y dales agua tibia.",
             "Avisa a tus vecinos y a la junta de usuarios de riego."],
    "naranja": ["Riega ligeramente la chacra en la tarde.",
                "Cubre almácigos y cultivos sensibles antes del anochecer.",
                "Guarda a los animales jóvenes en cobertizo."],
    "amarillo": ["Revisa tus coberturas y ten listo el riego para la tarde.",
                 "Protege almácigos y plantas pequeñas."],
    "vigilancia": ["Noche fría: revisa el pronóstico otra vez en la tarde."],
    "verde": ["Sin riesgo de helada previsto."],
}


# --------------------------------------------------------------------------- geometría
@dataclass
class Grid:
    lats: np.ndarray  # (70,) fila 0 = sur
    lons: np.ndarray  # (35,)
    dem: np.ndarray   # (70, 35)

    def pixel(self, lat: float, lon: float):
        dlat = abs(self.lats[1] - self.lats[0])
        dlon = abs(self.lons[1] - self.lons[0])
        if not (self.lats.min() - dlat / 2 <= lat <= self.lats.max() + dlat / 2
                and self.lons.min() - dlon / 2 <= lon <= self.lons.max() + dlon / 2):
            return None
        return int(np.argmin(abs(self.lats - lat))), int(np.argmin(abs(self.lons - lon)))


def nights(times_local: pd.DatetimeIndex):
    """Agrupa horas en noches (18:00 -> 08:00). Devuelve lista (fecha_noche, índices)."""
    key = (times_local - pd.Timedelta(hours=12)).normalize()
    hours = times_local.hour
    is_night = (hours >= 18) | (hours <= 8)
    out = []
    for k in pd.unique(key[is_night]):
        idx = np.where((key == k) & is_night)[0]
        if len(idx) >= 4:
            out.append((pd.Timestamp(k), idx))
    return out


# --------------------------------------------------------------------------- perfiles
def farmer_alert(d: dict, r: int, c: int, times) -> dict:
    tl = local_times(times)
    t = d["t_c"][:, r, c]
    res = []
    for night, idx in nights(tl):
        i_min = idx[np.argmin(t[idx])]
        tmin = float(t[i_min])
        level = frost_level(tmin)
        radiativa = bool(d["viento"][i_min, r, c] < 2.0 and d["rocio_c"][i_min, r, c] < 0.0)
        if radiativa and level in ("vigilancia", "amarillo"):
            level = LEVELS[LEVEL_RANK[level] + 1]  # cielo despejado + calma: el suelo enfría más
        res.append({
            "noche": night.strftime("%Y-%m-%d"),
            "tmin_c": round(tmin, 1),
            "hora_min": tl[i_min].strftime("%a %d %H:%M"),
            "horas_bajo_cero": int((t[idx] <= 0).sum()),
            "helada_radiativa_probable": radiativa,
            "nivel": level,
        })
    worst = max(res, key=lambda x: LEVEL_RANK[x["nivel"]]) if res else None
    return {"noches": res, "peor": worst,
            "nivel": worst["nivel"] if worst else "verde",
            "recomendaciones": RECOMENDACIONES[worst["nivel"] if worst else "verde"]}


def climber_alert(d: dict, r: int, c: int, times, max_wind=10.0, min_chill=-15.0, min_hours=4) -> dict:
    """Ventana de ascenso: horas 00-12 locales con viento y sensación térmica aceptables."""
    tl = local_times(times)
    ws = d["viento"][:, r, c]
    ch = d["sensacion_c"][:, r, c]
    ok = (tl.hour <= 12) & (ws <= max_wind) & (ch >= min_chill)
    best, cur = None, []
    for i in range(len(tl)):
        contiguous = cur and (tl[i] - tl[cur[-1]]) == pd.Timedelta(hours=1)
        if ok[i] and (not cur or contiguous):
            cur.append(i)
        else:
            if cur and (best is None or len(cur) > len(best)):
                best = cur
            cur = [i] if ok[i] else []
    if cur and (best is None or len(cur) > len(best)):
        best = cur
    day = tl.hour <= 12
    wmax = float(ws[day].max()) if day.any() else float(ws.max())
    cmin = float(ch[day].min()) if day.any() else float(ch.min())
    level = "rojo" if (wmax > 15 or cmin < -25) else "naranja" if (wmax > 10 or cmin < -15) else \
        "amarillo" if (wmax > 7 or cmin < -8) else "verde"
    window = None
    if best and len(best) >= min_hours:
        window = {"desde": tl[best[0]].strftime("%a %d %H:%M"), "hasta": tl[best[-1]].strftime("%a %d %H:%M"),
                  "horas": len(best)}
    return {"nivel": level, "viento_max_ms": round(wmax, 1), "sensacion_min_c": round(cmin, 1),
            "ventana": window,
            "recomendacion": (f"Mejor ventana: {window['desde']} a {window['hasta']}." if window
                              else "No hay ventana segura de 4 horas o más; considera postergar.")}


def municipal_report(d: dict, grid: Grid, farmer_by_place: dict, places: list[dict],
                     band=(2000.0, 4200.0)) -> dict:
    """Resumen por provincia + área agrícola expuesta a helada (píxeles de 3x3 km)."""
    tmin_map = d["t_c"].min(axis=0)
    agro = (grid.dem >= band[0]) & (grid.dem <= band[1])
    area_px = 9.0
    exp = {lvl: float(((tmin_map <= thr) & agro).sum() * area_px)
           for lvl, thr in (("amarillo", 0), ("naranja", -2), ("rojo", -4))}
    prov: dict[str, dict] = {}
    for p in places:
        fa = farmer_by_place.get(p["id"])
        if not fa:
            continue
        e = prov.setdefault(p["provincia"], {"provincia": p["provincia"], "nivel": "verde", "lugares": [],
                                             "tmin_c": 99.0})
        e["lugares"].append(p["nombre"])
        if fa["peor"]:
            e["tmin_c"] = min(e["tmin_c"], fa["peor"]["tmin_c"])
        if LEVEL_RANK[fa["nivel"]] > LEVEL_RANK[e["nivel"]]:
            e["nivel"] = fa["nivel"]
    provs = sorted(prov.values(), key=lambda x: (-LEVEL_RANK[x["nivel"]], x["tmin_c"]))
    return {"area_agricola_km2": float(agro.sum() * area_px),
            "area_expuesta_km2": exp, "provincias": provs}

"""Constantes compartidas por el entrenamiento, la inferencia y el producto.

Convenciones de la data oficial (README del reto):
- Variables, en este orden: RH (%), T (K), U (m/s), V (m/s).
- GFS 17x13: fila 0 = norte. WRF y DEM 70x35: fila 0 = sur. Columna 0 = oeste en ambas.
- times: strings 'YYYYMMDDHH' en UTC.
"""
from __future__ import annotations

VARS = ["RH", "T", "U", "V"]
N_VARS = 4
GFS_SHAPE = (17, 13)
WRF_SHAPE = (70, 35)
WINDOW = 3  # horas [t-2, t-1, t]

# Resolución nominal de la grilla fina (m), para pendiente/aspecto del relieve.
WRF_DX_M = 3000.0
# Gradiente térmico estándar (K/m) para la corrección por altura de la línea base.
LAPSE_RATE = -0.0065
# Suavizado (en píxeles de 3 km) que aproxima la orografía "vista" por el GFS (~27 km).
GFS_SMOOTH_SIGMA_PX = 4.5

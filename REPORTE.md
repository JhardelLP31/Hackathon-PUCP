# Reporte técnico y de producto · Qasa / AndesNet

> Las celdas marcadas **(completar)** se llenan al entrenar con la data oficial; `models/metrics.json` las trae todas.

## 1. Modelo

| | |
|---|---|
| Arquitectura | AndesNet: U-Net residual de 4 niveles (48-96-144-192 canales) con bloques ResNet + GroupNorm + FiLM, sobre un ancla física (GFS interpolado + corrección por altura). Contexto sinóptico por MLP sobre toda la grilla GFS (3 h). Ensamble de N semillas + ridge por píxel, mezclados por variable |
| Entradas | Ventana GFS [t-2, t-1, t] (12 canales interpolados a 3 km), ancla física (4), climatología por hora (4), relieve (8: altura, anomalía vs GFS, pendiente, orientación sin/cos, lat, lon, costa), hora del día (armónicos) |
| Salida | RH, T, U, V a 3 km (70×35), unidades físicas |
| Parámetros / tamaño | 7.1 M por red (~28 MB en float32) + ridge 2,450 píxeles × 21 × 4 coeficientes |
| Pérdida | media por variable de RMSE / RMSE_climatología (la métrica del leaderboard) |
| Entrenamiento | AdamW, OneCycle (lr 2e-3), 60 épocas, batch 32, AMP, EMA 0.998, ruido 3 % en GFS, caída de horas previas 5 % |
| Validación | temporal: últimas 2 semanas del train (junio 2024) |
| Score en el leaderboard público | **(completar)** |
| Score en tu validación local | **(completar)** · ver `models/metrics.json` → `validation.scores` |
| Tiempo de inferencia (24 h de pronóstico) | **(completar con GPU/CPU final)**. Referencia medida: 0.35 s para 24 h con una red completa en una CPU de 4 núcleos (sin GPU) |

### Por qué este diseño

1. **Ancla física + residuo**: la mayor parte de la señal de 3 km en temperatura es el gradiente térmico con la altura. Dársela gratis a la red deja la capacidad para lo difícil (inversiones nocturnas, brisas de valle, canalización del viento).
2. **FiLM con contexto sinóptico**: la corrección de un valle depende del régimen (noche despejada vs nublada, viento del este vs del oeste). Un MLP que ve toda la grilla GFS selecciona la corrección adecuada.
3. **Ridge por píxel**: el MOS clásico es muy fuerte para sesgos locales estables y muy barato. La mezcla por variable aprovecha lo mejor de cada uno (típicamente la red gana en viento y humedad, el ridge aporta estabilidad).
4. **Pérdida = métrica** y **validación temporal**: evita optimizar algo distinto a lo que se califica y evita la validación optimista de horas consecutivas.

### Experimentos sugeridos para subir el score (en orden de impacto esperado)

| Experimento | Cómo |
|---|---|
| Más semillas en el ensamble | `--seeds 5` |
| Ancla en climatología vs GFS | `--base clim` y comparar en validación |
| Red más ancha | `--widths 64 128 192 256` |
| Más épocas con validación | `--epochs 100 --mode val` |
| Ajuste de mezcla | `blend.json` se elige solo; revisar por variable |
| Envío final | re-entrenar con 100 % del train (`--mode full`), elegir 2 submissions: mejor validación y ensamble más grande |

## 2. Producto

| | |
|---|---|
| Usuario | Familias agricultoras de los valles de Áncash (Callejón de Huaylas, Conchucos). Secundarios: andinistas/guías y municipalidades |
| Decisión | ¿Esta noche riego, cubro mis cultivos y guardo a mis animales? / ¿Subo mañana y a qué hora? / ¿Qué provincias priorizo? |
| Entrada del modelo | GFS de Open-Meteo (`gfs_global`), grilla 17×13 idéntica a la de Kaggle, 48 h + 2 h previas para la ventana |
| Uso del modelo | `Downscaler` (misma clase y pesos del submission) produce los mapas de 3 km; todas las alertas, mapas y mensajes salen de esos mapas |
| Valor agregado | Niveles de helada por noche y comunidad, detección de helada radiativa, mensajes en castellano y quechua listos para WhatsApp/radio, ventana de ascenso, km² agrícolas expuestos por provincia |
| Escalabilidad | 1 inferencia por ciclo GFS, caché, API sin estado, Docker; costo por usuario O(1) |
| Limitaciones | El WRF de entrenamiento es feb–jun 2024; julio–agosto (estación de heladas) es extrapolación estacional, mitigada por el ancla física. T a 2 m: la helada en el suelo puede ocurrir con 1-2 °C de aire (por eso existe el nivel "vigilancia"). Quechua a validar con hablantes |

## 3. Reproducibilidad

* `pip install -r requirements.txt` → `python -m climaandes.train --data data --out models` reproduce pesos y `submission.csv` (semillas fijas).
* `train/andesnet_notebook.ipynb` corre en Kaggle (GPU T4), Colab o local.
* `pytest -q` valida todo el pipeline con data sintética del mismo formato.

# Qasa ❄ · El clima de los Andes, valle por valle, con IA

**Hackathon IA PUCP 2026** · Reto: convertir el pronóstico global GFS (27 km) en mapas nítidos de 3 km
(como un WRF) en una fracción de segundo, y usarlo para que alguien tome una decisión real.

> *Qasa* = helada en quechua.

| Componente | Qué es | Dónde |
|---|---|---|
| **Modelo** | **AndesNet**: U-Net residual condicionada al relieve y al contexto sinóptico, ensamblada con una regresión ridge por píxel | `climaandes/`, `train/andesnet_notebook.ipynb` |
| **Producto** | **Qasa**: alertas de helada a 3 km para familias agricultoras de Áncash, con mensajes en castellano y quechua listos para WhatsApp; vistas para andinistas y municipalidades | `app/` |

![Qasa: mapa de 3 km, alertas por comunidad y mensaje listo para WhatsApp](docs/demo_qasa.png)
*Captura con data sintética del mismo formato (sólo para probar la app); con la data oficial y los pesos finales se ve el pronóstico real.*

El producto usa **exactamente el mismo modelo** (misma clase `Downscaler`, mismos pesos) que genera el submission de Kaggle, alimentado con el GFS actual de Open-Meteo.

---

## 1. El problema y nuestra respuesta

En los Andes la temperatura puede cambiar más de 30 °C entre un valle costero y un nevado a la misma hora.
El GFS da **una sola cifra cada 27 km** para un valle, una puna y un nevado; un modelo regional (WRF, 3 km) ve el relieve pero cuesta horas de cómputo.

**AndesNet** aprende la corrección de 27 → 3 km a partir de la data oficial y la aplica en **milisegundos** sobre CPU.

**Usuario concreto:** una familia agricultora del Callejón de Huaylas o de Conchucos (Áncash).
**Decisión real:** *¿esta noche riego, cubro mis cultivos y guardo a mis animales?*
Una helada de una noche puede quemar la papa, el haba o el maíz; prepararse en la tarde cuesta poco, si el aviso llega a tiempo y para **su** valle, no para la región.

---

## 2. Arquitectura

```text
                 ┌────────────────────── climaandes/ (un solo código para Kaggle y producto) ──────────────────────┐
GFS 17×13×4      │  ventanas [t-2,t-1,t]  ──►  interpolación bilineal a 70×35  ──►  U-Net residual (FiLM)  ──┐      │
(Kaggle u        │        │                         ▲      ▲                          ▲                      │      │
 Open-Meteo)  ──►│        └──► MLP contexto sinóptico (toda la grilla + hora) ───────┘                      ▼      │
                 │   relieve 3 km (altura, anomalía vs GFS, pendiente, orientación, costa)     ancla física + residuo│
                 │   climatología por hora (prior local)        ridge por píxel (MOS) ──► mezcla por variable ──► WRF 70×35×4
                 └─────────────────────────────────────────────────────────────────────────────────────────────────┘
                                                                                   │
app/ (Qasa)   Open-Meteo GFS ──► caché por ciclo (1-6 h) ──► AndesNet ──► mapas 3 km ──► reglas de helada / viento / frío
                                                                                     └──► API FastAPI ──► web + mensajes ES/QU (WhatsApp)
```

### El modelo (`climaandes/`)

* **Ancla física + residuo.** La red no parte de cero: parte del GFS interpolado con corrección de temperatura por altura
  (gradiente térmico −6.5 K/km respecto al relieve suavizado que "ve" el GFS) y sólo aprende el residuo, normalizado por variable.
* **Relieve a 3 km como entrada:** altura, anomalía de altura respecto al GFS, pendiente, orientación de ladera (sol de mañana vs. tarde), máscara de costa, lat/lon.
* **Contexto sinóptico:** un MLP mira toda la grilla GFS de las 3 horas y la hora del día, y modula cada bloque de la U-Net (FiLM). Así el mismo píxel se corrige distinto en una noche despejada que en una nublada.
* **Climatología por hora** de la data oficial como canal extra (prior local).
* **Pérdida alineada con la métrica:** media por variable de `RMSE / RMSE_climatología`, exactamente lo que mide el leaderboard.
* **Robustez para el producto:** ruido gaussiano en el GFS y caída aleatoria de horas previas durante el entrenamiento, para que el GFS de Open-Meteo (que puede diferir un poco del de Kaggle) y los huecos no rompan las predicciones.
* **EMA de pesos, OneCycle, AMP**, varias semillas.
* **Ensamble con ridge por píxel** (MOS clásico de meteorología: una corrección lineal propia para cada uno de los 2,450 píxeles). El peso red/ridge se elige **por variable** en la validación.
* **Validación temporal** (últimas 2 semanas de junio, nunca split aleatorio) con la métrica oficial.
* **Autocontenido:** geometría, relieve, climatología y normalización viajan como buffers dentro del `state_dict`. Es imposible desalinear el pre-procesamiento entre Kaggle y el producto.

### El producto (`app/`)

* **Agricultor** (usuario principal): para cada comunidad, mínima por noche, hora de la mínima, horas bajo cero y nivel
  (vigilancia ≤ 2 °C, amarilla ≤ 0 °C, naranja ≤ −2 °C, roja ≤ −4 °C). Sube un nivel si la noche es despejada y en calma
  (viento < 2 m/s y punto de rocío < 0 °C → helada por radiación). Recomendaciones concretas y **mensaje listo para WhatsApp/radio en castellano y quechua**.
* **Andinista / guía**: mejor ventana de ascenso (00-12 h) con viento ≤ 10 m/s y sensación térmica ≥ −15 °C en la ruta.
* **Municipalidad**: provincias ordenadas por riesgo y **km² de área agrícola (2000–4200 m) expuesta a helada**.
* **Mapa interactivo** de 3 km (temperatura, humedad, viento, sensación térmica, punto de rocío) hora a hora o mínima del período; clic en cualquier punto → serie de 48 h.
* **Opcional:** con `ANTHROPIC_API_KEY`, `?llm=1` pide a Claude una redacción más natural del aviso usando sólo los datos del modelo. Sin key, todo funciona con plantillas.

### Escalabilidad

* **El modelo corre una vez por ciclo GFS, no por usuario.** Cada corrida (~221 llamadas a Open-Meteo + < 1 s de inferencia en CPU) se guarda en caché (memoria + disco). Todas las consultas se sirven de ahí: costo O(1) por usuario, sin presión sobre el plan gratis de Open-Meteo.
* **API sin estado** + caché en disco → se replica horizontalmente detrás de un balanceador; el refresco puede moverse a un cron/worker separado (`QASA_SCHEDULER`).
* **Tolerante a cortes:** si Open-Meteo no responde, se sirve la última corrida y la web lo indica.
* **Nuevas regiones sin tocar código:** la geometría sale de `static.npz`; con otro dominio WRF + pesos, el mismo servicio funciona. Los lugares se agregan en `app/places.json`.
* **Docker** listo (`docker compose up`), Leaflet incluido en el repo (funciona sin CDN).
* Siguiente paso natural: envío push (WhatsApp Business / SMS) a suscriptores por comunidad, desde la misma caché.

---

## 3. Cómo correrlo

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # o la versión con CUDA
pip install -r requirements.txt
```

### 3.1 Entrenar y generar el submission

1. Descarga la data de Kaggle a `data/` (ver `data/README.md`).
2. Entrena (en Kaggle/Colab con GPU T4 tarda minutos):

```bash
python -m climaandes.train --data data --out models --epochs 60 --seeds 3
# -> models/andesnet_s*.pt, models/ridge.npz, models/blend.json, models/metrics.json, submission.csv
```

O abre `train/andesnet_notebook.ipynb` (reproducible, corre igual en Kaggle, Colab o local).

Opciones útiles: `--mode val` (sólo validar), `--mode full` (sólo modelo final, reutiliza `blend.json`), `--base clim` (ancla en la climatología en vez del GFS), `--widths 64 128 192 256` (red más grande).

### 3.2 Levantar el producto

```bash
uvicorn app.main:app --port 8000          # GFS en vivo desde Open-Meteo
# abre http://localhost:8000
```

Demo **sin internet** (usa el GFS oficial de `test.npz`; `coldest` elige la ventana más fría para mostrar alertas):

```bash
QASA_SOURCE=replay QASA_REPLAY_START=coldest uvicorn app.main:app --port 8000
```

Con Docker: `docker compose up --build` (monta `./data` con `static.npz`).

| Variable | Por defecto | Para qué |
|---|---|---|
| `QASA_SOURCE` | `gfs` | `gfs` (Open-Meteo en vivo) o `replay` (test.npz) |
| `QASA_HOURS` | `48` | horas de pronóstico |
| `QASA_TTL_HOURS` | `3` | cada cuánto se refresca la corrida |
| `QASA_SCHEDULER` | `0` | `1` = refresco automático en segundo plano |
| `QASA_MODELS_DIR` / `QASA_DATA_DIR` | `models` / `data` | rutas |
| `ANTHROPIC_API_KEY` | – | opcional, mensajes redactados por Claude |

### 3.3 API

| Endpoint | Devuelve |
|---|---|
| `GET /api/health` | corrida actual, fuente, modelo, tiempo de inferencia |
| `GET /api/meta` | grilla, relieve, horas, lugares |
| `GET /api/mapa?capa=t_c&hora=0` (o `&agregado=min`) | mapa 70×35 |
| `GET /api/punto?lat=-9.53&lon=-77.53` | serie horaria del píxel de 3 km + alerta |
| `GET /api/alertas?perfil=agricultor\|andinista\|municipio` | alertas ordenadas por riesgo |
| `GET /api/mensaje/{lugar}?lang=es\|qu[&llm=1]` | texto listo para WhatsApp |
| `POST /api/refresh` | fuerza una nueva corrida |

### 3.4 Tests

```bash
pytest -q     # data sintética con el formato oficial: ventanas, métrica, modelo, submission, API
```

---

## 4. Estructura

```text
climaandes/        modelo: data, features del relieve, AndesNet, ridge, métrica, entrenamiento, inferencia, data sintética
train/             notebook reproducible
models/            pesos finales (los mismos del submission y del producto)
app/               producto Qasa: gfs_forecast.py, servicio con caché, alertas, mensajes ES/QU, API y web
data/              data oficial de Kaggle (no se versiona)
tests/             pruebas de punta a punta
REPORTE.md         reporte técnico y de producto
```

## 5. Reglas del reto que cumplimos

* Entrenado **sólo** con la data oficial de Kaggle. En el producto el GFS de Open-Meteo es **entrada** del modelo, nunca data de entrenamiento.
* El producto no funciona sin el modelo: la inferencia es el centro de cada mapa, alerta y mensaje.
* Notebook reproducible, pesos, reporte y app ejecutable en local con este README.

## 6. Créditos

Datos: Hackathon IA PUCP 2026 (DSC PUCP × IA-PUCP), GFS vía [Open-Meteo](https://open-meteo.com). Mapa base © OpenStreetMap / OpenTopoMap. Leaflet (BSD-2).
Las plantillas en quechua son un borrador y deben validarse con hablantes de quechua ancashino antes de difundirse.

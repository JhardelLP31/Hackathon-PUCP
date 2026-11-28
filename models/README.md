# models/

Pesos del modelo final: **los mismos que generaron el submission de Kaggle y que carga el producto**.

| Archivo | Qué es |
|---|---|
| `andesnet_s{0..N}.pt` | AndesNet por semilla. Sólo `state_dict` + config (sin optimizador). Incluye como buffers la geometría, el relieve, la climatología y la normalización |
| `ridge.npz` | Ridge por píxel (coeficientes + climatología) |
| `blend.json` | Peso de la red por variable (RH, T, U, V), elegido en validación |
| `metrics.json` | Scores de validación, tiempo de inferencia, hiperparámetros |

Se generan con `python -m climaandes.train --out models` o con `train/andesnet_notebook.ipynb`.

Cada red pesa ~28 MB (7.1 M parámetros, float32). Si el total supera 100 MB (límite de GitHub), sube los `.pt` a Hugging Face o Google Drive con acceso público y pon el link aquí y en el README principal.

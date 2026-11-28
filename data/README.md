# data/

Descarga aquí la data oficial de la competencia de Kaggle (no se sube al repo):

```text
data/
├── train.npz              X (2935, 17, 13, 4) GFS · Y (2935, 70, 35, 4) WRF · times (18 feb – 30 jun 2024)
├── test.npz               X (792, 17, 13, 4) · times (2 jul – 4 ago 2024)
├── static.npz             dem (70, 35) + coordenadas de ambas grillas
└── sample_submission.csv
```

Convenciones: variables `RH` (%), `T` (K), `U` (m/s), `V` (m/s). GFS fila 0 = norte; WRF/DEM fila 0 = sur; columna 0 = oeste.

**Para el producto basta `static.npz`** (y los pesos en `models/`). `test.npz` sólo se usa en el modo demo sin internet (`QASA_SOURCE=replay`).

¿Sin la data a mano? `python -m climaandes.synthetic --out data_synth` genera una data sintética con el mismo formato para probar todo el pipeline (no sirve para competir).

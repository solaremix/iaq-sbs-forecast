# CLAUDE.md

Reglas para trabajar en este repo. Léelas antes de tocar datos, modelos o métricas.

## Proyecto

Pronóstico de CO2, TVOC, PM2.5 y PM10 y del riesgo de Síndrome del Edificio Enfermo con tres
expertos (SigKAN, GNN relacional, Chronos-2) y una compuerta contextual. Cada colaborador
corre sus modelos en su máquina; un modelo completo se corre con `scripts/run_model.sh`.

## Reglas anti-fuga (no negociables)

1. El orden de las filas del CSV es el orden temporal. **Nunca** ordenar, barajar ni eliminar
   duplicados (las 3 144 filas repetidas son lecturas estables del sensor).
2. Ninguna ventana (entrada ni objetivo) cruza un tramo ni un límite entre bloques
   train/val/test.
3. El escalador se ajusta solo con train (`data/processed/scaler.json`) y se reutiliza.
4. `Level` y `Risk` nunca son entradas ni objetivos: el riesgo se calcula de los pronósticos.
5. Ninguna decisión (early stopping, selección, tuning, pesos de fusión) usa el test.
   `iaq train` y `iaq fuse` escriben predicciones de test con el modelo ya cerrado.
   `iaq complement` y `iaq robustness` reportan el test sin elegir nada. `iaq evaluate`
   lee el test para las métricas.
6. Semillas fijas (`iaq.utils.set_seed`) y ejecución determinista.

Si algo de esto choca con los datos o con una librería, detente y pregunta antes de seguir.

## Protocolo de datos (`src/iaq/data.py`, `configs/data.yaml`)

- Dataset: `data/raw/dataset.csv` (hash en `configs/data.yaml`), 74 826 × 13, sin nulos.
  No se versiona (`data/` en `.gitignore`).
- Entradas (10, `iaq.columns.INPUTS`): CO2, TVOC, PM2.5, PM10, Temperature, Humidity, People
  density, Normal ventilation, Natural ventilation, Door open. `People` se descarta.
- Objetivos (4, `TARGETS`): CO2, TVOC, PM2.5, PM10 en t + h.
- Tramos: filas consecutivas con el mismo (People, People density, Normal ventilation,
  Natural ventilation, Door open). Son 85.
- Ventana `t`: entrada = filas [t − L + 1, t], objetivo = fila t + h. L = 30, h ∈ {1, 10, 30}.
- Split por tramo de `n` filas: `c1 = floor(0.70 n)`, `c2 = floor(0.85 n)`;
  train = [0, c1), val = [c1 + gap, c2), test = [c2 + gap, n). `gap` = horizonte máximo (30).
  Un tramo se divide solo si val y test tienen cada uno ≥ L + h_max filas; si no, va completo
  a train. Así todos los horizontes usan los mismos tramos: 25 divididos (88,8 % de las
  filas) y 60 solo-train.
- `iaq prepare` guarda en `data/processed/`: `rows.parquet` (segment_id y bloque por fila),
  `windows_h{h}.parquet` (sample_id, segment_id, split), `scaler.json` y `report.json`
  (incluye el *fingerprint* de la config; `load_prepared` falla si está desactualizado).
- Los modelos consumen datos vía `Prepared.window_set(h, split)` → `WindowSet` con
  `inputs()` (n, L, 10) escalado, `targets()` (n, 4) y `current_targets()` en escala original,
  y `context()`.
- Observación: CO2 y TVOC saltan mucho entre filas consecutivas (en CO2, mediana de |Δ| de
  10 ppm y p95 de 195 ppm); PM2.5 y PM10 casi nunca cambian entre filas consecutivas.

## Regla de riesgo (`src/iaq/risk.py`)

Nivel = máximo de las categorías de los contaminantes:

- CO2 (ppm): < 800 → 1; 800–999 → 2; ≥ 1000 → 3
- TVOC (ppb): < 65 → 1; 65–220 → 2; 221–660 → 3; ≥ 661 → 4
- PM2.5 (µg/m³): < 16 → 1; ≥ 16 → 2
- PM10 (µg/m³): < corte → 1; ≥ corte → 3. Corte = `risk.pm10_cutoff` (default 40; cualquier
  valor en [36, 48] reproduce `Level`; pendiente de confirmar con el equipo).

1 = Low, 2 = Moderate, 3 = High, 4 = Very High; «alto» = 3–4. Los umbrales son límites
inferiores (220.4 ppb de TVOC → 2); los pronósticos no se redondean. Reproduce el 100 % de
`Level` (test `tests/test_real_data.py`).

## Formato de predicciones (`src/iaq/results.py`)

`results/predictions/{model}/h{h}_s{seed}.parquet`, formato largo, columnas en este orden:
`sample_id, segment_id, split, target, horizon, seed, model, y_true, y_pred`. Validado con
pandera al escribir y al leer; clave única (sample_id, target, horizon, seed, model); un
archivo = un modelo, un horizonte, una semilla. Escala original. Metadatos de la corrida en
la clave `iaq` del Parquet. **Todo modelo, incluida la fusión, escribe en este formato**;
usar `ForecastModel._to_long` o `results.to_frame`.

## Métricas (`src/iaq/metrics.py`)

- Concentración por (model, split, target, horizon, seed): MAE, RMSE, R² (convención de
  sklearn), skill = 1 − MAE / MAE_persistencia sobre las mismas muestras, MAE de CO2 con
  `y_true > 400`.
- Riesgo: se unen los 4 objetivos por muestra, se aplica `risk.py` a reales y pronósticos;
  accuracy, macro-F1 (clases presentes, como sklearn), precision y recall de alto y matriz
  de confusión 4×4.
- Diebold-Mariano en test sobre errores absolutos, HAC con rezago h − 1 y corrección HLN
  (t de Student con n − 1 grados de libertad). Un modelo con una sola semilla se compara con
  cada semilla del otro.

## Convenciones de código

- Python 3.12, `uv`, layout `src/`, paquete `iaq`. CLI Typer `iaq` en `src/iaq/cli.py`.
- ruff (line-length 100) para lint y formato. Después de cada cambio:
  `uv run ruff check && uv run ruff format --check && uv run pytest`.
- Tests unitarios con datos sintéticos (`tests/conftest.py: make_raw`); los que usan el
  dataset real llevan `@pytest.mark.data`. El CI corre `pytest -m "not data"` sin el grupo
  `models`: **no importar torch/keras/chronos/lightgbm a nivel de módulo**, solo dentro de
  `fit`/`predict`.
- Configs con pydantic (`extra="forbid"`). Un `configs/{modelo}.yaml` por modelo.
- Conventional Commits, commits pequeños. `data/` y `.env` nunca se versionan.
- `results/` se versiona salvo `results/predictions/`: las predicciones incluyen `y_true`, que
  son valores del dataset (no público). Viven en un repo privado aparte, clonado en esa
  carpeta y manejado con `scripts/predictions.sh` (`IAQ_PREDICTIONS_REPO` en `.env`).
- Textos de usuario y docstrings en español; identificadores en inglés.
- Dependencias: `jax` está en `models` porque `keras_sig` (dependencia de `sigkan`) lo importa
  sin declararlo. LightGBM en macOS requiere `brew install libomp`.
- Trabaja solo dentro de este repositorio.
- El repo es apto para ser público: nada de nombres de personas, correos, rutas locales,
  tokens ni IDs de servicios externos en código, configs, tests ni docs. Lo personal va en
  `.env` (`IAQ_TRAINED_BY`, `IAQ_ALLOWED_MODELS`, `NOTION_*`); el esquema de Notion, en
  `configs/notion.yaml`. Archivos, ramas y scripts con nombres técnicos, nunca de personas.
- Comentarios solo cuando explican un porqué que el código no dice.

## Módulos

| Módulo | Diseño |
|---|---|
| `models/lightgbm.py` | rezagos + estadísticos; uno por objetivo; modo delta/level |
| `models/sigkan.py` | `SigKAN(unit, sig_level=2)` + Flatten + Dense(4), backend torch |
| `models/gnn.py` | GAT, grafo aprendido; se corre con `scripts/run_model.sh gnn` |
| `models/chronos.py` | `Chronos2Pipeline` zero-shot, mediana en t + h, semilla 0 |
| `fusion.py` + `iaq fuse` | media, mejor experto, pesos, ridge y compuertas KAN/MLP; grilla con corte temporal dentro del tramo de val |
| `complementarity.py` + `iaq complement` | correlaciones de error, tramo ganador y techo del oráculo; si falta un experto de los tres, marca las tablas como preliminares |
| `robustness.py` + `iaq robustness` | falla de un sensor en las últimas filas; solo test, sin reentrenar; `robustness/` no entra en evaluate |

## Tuning (`iaq tune`)

Entra en el protocolo. Optuna, TPE con semilla 0, objetivo = MAE estandarizado medio en val.
SigKAN y GNN: h = 10 y h = 30, 20 trials cada uno, `TPESampler(n_startup_trials=5)`,
`MedianPruner`, tope 40 épocas y paciencia 8. Los de h = 10 se reutilizan en h = 1.
LightGBM: 30 trials en cada horizonte (1, 10 y 30) y una sola semilla: sin submuestreo
el ajuste es determinista. Chronos: 2 trials (estandarizar o no).
El CSV va a `results/tuning/{modelo}_h{h}.csv`; la base SQLite no se versiona. Los
hiperparámetros ganadores se congelan en el YAML y se commitean antes de las semillas 1–4.
El test no entra en el objetivo. Si un modelo proyecta más de unas 2 horas, se baja el
presupuesto en vez de dejarlo correr. Las redes reportadas corren en CPU, con los hilos
de `torch_threads`. El resultado también depende de la máquina: una corrida publicada se
reproduce bit a bit solo en la máquina que la generó.

`target_mode: delta` (default) predice Δ estandarizado y reconstruye ŷ = inversa(z(t) + Δ̂).
`level` predice z(t + h). Se elige con val. Chronos-2 queda en `level` porque es zero-shot.

Fuera de alcance hasta nuevo aviso: redacción del artículo.

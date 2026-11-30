# iaq-sbs-forecast

Pronóstico de contaminantes de aire interior (CO2, TVOC, PM2.5 y PM10) y del riesgo de
**Síndrome del Edificio Enfermo (SBS)** con una mezcla de expertos: **SigKAN**, una **GNN
relacional** y **Chronos-2**, combinados por una **compuerta contextual** que aprende cuánto
pesa cada experto según la ocupación, la ventilación y la puerta. **Persistencia** y
**LightGBM** sirven de referencia.

Todo el flujo (preparar datos, tunear, entrenar, evaluar) se maneja con la CLI `iaq`, con un
protocolo de evaluación temporal sin fuga de información.

## Requisitos

- [uv](https://docs.astral.sh/uv/). Instala la versión de Python de `.python-version` si hace
  falta.
- `git` y, para abrir PRs desde los scripts, [`gh`](https://cli.github.com/).
- macOS, solo para LightGBM: `brew install libomp`.

## Instalación

```bash
git clone <URL del repositorio>
cd iaq-sbs-forecast
uv sync --all-groups          # base + dev + models (torch, PyG, Keras, sigkan, chronos…)
uv run pre-commit install
cp .env.example .env          # y completa IAQ_TRAINED_BY
```

`uv sync --group dev` instala todo menos los modelos; es lo que usa el CI.

### Variables de entorno (`.env`)

| Variable | Uso |
|---|---|
| `IAQ_TRAINED_BY` | Quién entrena. Queda en los metadatos de cada corrida. Obligatoria para `train` y `tune`. |
| `IAQ_ALLOWED_MODELS` | Opcional. Modelos permitidos en esta máquina, separados por comas. |
| `IAQ_PREDICTIONS_REPO` | Repo privado (`dueño/repo`) donde se guardan las predicciones. |
| `NOTION_TOKEN`, `NOTION_RUNS_DATABASE_ID` | Opcionales. Solo para `iaq evaluate --notion`. |

`.env` no se versiona. Las variables ya exportadas en la terminal tienen prioridad.

## Dataset

El dataset no se versiona. Copia el CSV en `data/raw/dataset.csv`. `iaq prepare` verifica su
SHA-256 contra `sha256` en `configs/data.yaml` y se detiene si no coincide.

## Uso

```bash
uv run iaq prepare                                 # tramos, split, ventanas y escalador → data/processed/
uv run iaq tune --model sigkan --all --freeze      # Optuna sobre validación; congela el YAML
uv run iaq train --model sigkan --all              # todas las semillas y horizontes
uv run iaq train --model lightgbm --horizon 10 --seed 0
bash scripts/predictions.sh pull                   # baja las predicciones de todos los modelos
uv run iaq fuse --all-methods --all --allow-missing   # sin GNN hace falta --allow-missing
uv run iaq complement                              # complementariedad; suma la GNN si ya está
uv run iaq robustness                             # falla de sensor en test; no reentrena
uv run iaq evaluate                                # tablas → results/tables/, figuras → results/figures/
uv run iaq evaluate --notion                       # además publica en Notion (requiere .env)
bash scripts/refresh_with_gnn.sh                   # cuando ya están las predicciones de la GNN
```

`scripts/refresh_with_gnn.sh` rehace, sin entrenar, la fusión (`iaq fuse --all-methods --all`,
sin `--allow-missing`), la complementariedad, la falla de sensor de la GNN y de las fusiones,
`results/tables/robustness.csv` y `iaq evaluate`. Exige las predicciones de la GNN para
todos los horizontes y semillas. La falla de sensor de la GNN necesita sus checkpoints, que
quedan en la máquina que la entrenó: allí se corre `uv run iaq robustness --only gnn` y
`bash scripts/predictions.sh push robustness`, y el script usa esos pronósticos. Las tablas dejan de decir PRELIMINAR solo cuando están SigKAN, la GNN y Chronos-2.

Modelos: `persistence`, `lightgbm`, `sigkan`, `gnn` y `chronos`. Cada uno tiene su
`configs/<modelo>.yaml`; el protocolo de datos está en `configs/data.yaml`. `iaq fuse`
combina SigKAN, la GNN y Chronos-2. Se ajusta solo con sus predicciones de validación,
que son algo optimistas porque esos modelos usaron validación para early stopping. Sin
la GNN hay que pasar `--allow-missing`.

### Correr un modelo completo en otra máquina

`scripts/run_model.sh` deja un modelo listo de punta a punta: verifica el entorno, prepara
los datos, tunea (si el modelo tiene espacio de búsqueda), entrena todas las semillas, corre
los tests, valida los Parquets, los sube al repo privado de predicciones y abre un PR con la
config y el tuning desde la rama `results/<modelo>`.

```bash
bash scripts/run_model.sh gnn
```

Es reanudable: si se corta, se vuelve a correr el mismo comando y sigue donde quedó.

### Notion (opcional)

`iaq evaluate --notion` crea o actualiza una página por corrida (modelo × contaminante ×
horizonte × semilla) en una base de Notion. Los nombres de las propiedades y las etiquetas
de los modelos están en `configs/notion.yaml`. La integración de Notion debe tener acceso a
la base. Antes de escribir se validan todas las filas: si un valor no existe entre las
opciones de un select (por ejemplo, el nombre en `IAQ_TRAINED_BY`), no se publica nada.

## Protocolo de datos

Los parámetros están en `configs/data.yaml` y el reporte de cada preparación queda en
`data/processed/report.json`.

- El orden de las filas del CSV es el orden temporal: nunca se ordena, baraja ni deduplica.
- **Entradas:** CO2, TVOC, PM2.5, PM10, Temperature, Humidity, People density, Normal
  ventilation, Natural ventilation y Door open. **Objetivos:** CO2, TVOC, PM2.5 y PM10 en
  t + h. `People` se descarta; `Level` y `Risk` nunca son entradas ni objetivos.
- **Tramos:** filas consecutivas con el mismo contexto (People, People density, Normal
  ventilation, Natural ventilation y Door open).
- **Ventanas:** entrada = filas [t − L + 1, t], objetivo = fila t + h.
- **Split** cronológico dentro de cada tramo (train / val / test por filas), con un hueco
  (`gap`) al inicio de val y de test. Ninguna ventana cruza un tramo ni un bloque. Los tramos
  que no admiten al menos una ventana en val y en test para el horizonte máximo van
  completos a train.
- El escalador se ajusta solo con train. El split de test solo se lee en `evaluate`.
- **Riesgo:** se calcula a partir de las 4 concentraciones (reales o pronosticadas) con
  `src/iaq/risk.py`, como el máximo de las categorías de cada contaminante.

## Resultados

Cada modelo escribe `results/predictions/<modelo>/h<h>_s<semilla>.parquet` en formato largo,
validado con pandera al escribir y al leer:

| Columna | Descripción |
|---|---|
| `sample_id` | índice de la fila t en el CSV original |
| `segment_id` | tramo de la fila t |
| `split` | `train`, `val` o `test` |
| `target` | `CO2`, `TVOC`, `PM2.5` o `PM10` |
| `horizon` | h |
| `seed` | semilla |
| `model` | nombre del modelo |
| `y_true` | valor real en t + h (escala original) |
| `y_pred` | pronóstico de t + h (escala original) |

Las predicciones incluyen `y_true`, es decir, valores del dataset, que no es público. Por eso
`results/predictions/` no se versiona en este repo: es un clon del repo privado indicado en
`IAQ_PREDICTIONS_REPO` y se sincroniza con `scripts/predictions.sh pull` y
`scripts/predictions.sh push <modelo>`. Sí se versionan el tuning, las tablas y las figuras,
que solo contienen métricas agregadas.

Los metadatos de cada corrida (quién entrenó, commit, fecha, dispositivo, tiempos,
parámetros) van dentro del Parquet. `iaq evaluate` escribe en `results/tables/` métricas de
concentración (MAE, RMSE, R², skill frente a persistencia y MAE de CO2 sobre el piso del
sensor), métricas de riesgo (macro-F1, precision y recall de riesgo alto, matriz de
confusión), pruebas de Diebold-Mariano y costo de cómputo, y en `results/figures/` las
figuras base. El tuning deja sus trials en `results/tuning/`.

## Estructura

```
configs/            data.yaml, notion.yaml y un YAML por modelo (validados con pydantic)
scripts/            run_model.sh (modelo completo) y predictions.sh (repo privado de predicciones)
src/iaq/
  columns.py        roles de las columnas
  config.py         configuración
  data.py           tramos, split, ventanas y escalador
  risk.py           regla de riesgo
  results.py        formato de predicciones
  metrics.py        métricas y Diebold-Mariano
  training.py       protocolo común de entrenamiento
  tune.py           tuning con Optuna
  models/           persistence, lightgbm, sigkan, gnn y chronos
  fusion.py         fusión de expertos (media, ridge y compuertas)
  train.py, evaluate.py, figures.py, notion.py, cli.py
tests/              unitarios con datos sintéticos e integración con el dataset (@pytest.mark.data)
results/            tuning, tablas y figuras (predictions/ es un clon privado, ignorado)
```

## Desarrollo

```bash
uv run ruff check
uv run ruff format --check
uv run pytest                 # los tests con el dataset se saltan si no está
uv run pytest -m "not data"   # lo que corre el CI
```

Commits con [Conventional Commits](https://www.conventionalcommits.org/es/).

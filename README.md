# iaq-sbs-forecast

Pronóstico de contaminantes de aire interior (CO2, TVOC, PM2.5, PM10) y del riesgo de
**Síndrome del Edificio Enfermo (SBS)** con una mezcla de expertos: **SigKAN**, una **GNN
relacional** y **Chronos-2**, combinados por una **compuerta contextual** que aprende cuánto
pesa cada experto según la ocupación, la ventilación y la puerta.

Tesis de titulación — Ingeniería de Sistemas, Universidad de Lima.
Autores: Rodrigo Linares y Franco Sotelo Gómez.

> **Estado: Fase 0.** Están listos la estructura, el pipeline de datos sin fuga, la regla de
> riesgo, las métricas, el formato de resultados y el baseline de persistencia de punta a
> punta. SigKAN, GNN, Chronos-2, LightGBM y la fusión tienen la interfaz definida y el diseño
> documentado, pero aún no están implementados.

## Requisitos

- [uv](https://docs.astral.sh/uv/) (instala Python 3.12 solo si hace falta).
- `git`.
- macOS, solo para LightGBM: `brew install libomp`.

## Instalación

```bash
git clone https://github.com/solaremix/iaq-sbs-forecast.git
cd iaq-sbs-forecast
uv sync --all-groups          # base + dev + models (torch, PyG, keras, sigkan, chronos…)
uv run pre-commit install     # hooks de ruff y de archivos grandes
```

`uv sync --group dev` instala todo menos los modelos; es lo que usa el CI.

## Dataset

El dataset **no se versiona**. Copia `dataset.csv` en:

```
data/raw/dataset.csv
```

Su SHA-256 debe ser `38e1c5b29278f368a856e34ff6a91e330e807694259dd9550f363f4a316a8f31`
(`shasum -a 256 data/raw/dataset.csv`). `iaq prepare` se detiene si no coincide.

## Comandos

```bash
uv run iaq prepare                                    # tramos, split, ventanas, escalador → data/processed/
uv run iaq train --model persistence --horizon 30 --seed 0
uv run iaq train --model persistence --all            # todos los horizontes y semillas del modelo
uv run iaq evaluate                                   # tablas → results/tables/, figuras → results/figures/
uv run iaq evaluate --notion                          # además publica cada corrida en Notion (requiere .env)
uv run iaq fuse                                       # pendiente (stub)
```

Modelos: `persistence` (listo), `lightgbm`, `sigkan`, `gnn`, `chronos` (stubs).
Cada uno tiene su `configs/{modelo}.yaml`; el protocolo de datos está en `configs/data.yaml`.

### Notion

Copia `.env.example` a `.env` y completa `NOTION_TOKEN` (integración de Notion con acceso a la
base de corridas). Sin `.env`, `--notion` se salta con un aviso. Cada corrida (modelo ×
contaminante × horizonte × semilla, métricas de test) se crea o actualiza por su título en la
columna «Corrida».

## Protocolo de datos (resumen)

- 74 826 filas en orden temporal. **Nunca** se ordena, baraja ni deduplica (las 3 144 filas
  repetidas son lecturas estables del sensor).
- **Entradas (10):** CO2, TVOC, PM2.5, PM10, Temperature, Humidity, People density, Normal
  ventilation, Natural ventilation, Door open. **Objetivos (4):** CO2, TVOC, PM2.5 y PM10 en
  t + h. `People` se descarta; `Level` y `Risk` nunca son entradas ni objetivos.
- **Tramos:** filas consecutivas con el mismo (People, People density, Normal ventilation,
  Natural ventilation, Door open). Son 85.
- **Ventanas:** entrada = filas [t − L + 1, t] (L = 30), objetivo = fila t + h, h ∈ {1, 10, 30}.
- **Split** cronológico dentro de cada tramo: 70/15/15 por filas, con `gap` = 30 filas
  descartadas al inicio de val y de test. Ninguna ventana cruza un tramo ni un bloque. Los
  tramos que no pueden dar al menos una ventana en val y en test con h = 30 van completos a
  train (25 tramos divididos, 88,8 % de las filas).
- El escalador se ajusta solo con train. El split de test solo se lee en `evaluate`.
- **Riesgo:** se calcula a partir de las 4 concentraciones (reales o pronosticadas) con
  `src/iaq/risk.py` y reproduce el 100 % de la columna `Level`.

El reporte completo queda en `data/processed/report.json`.

## Formato de resultados

Cada modelo escribe `results/predictions/{model}/h{h}_s{seed}.parquet` en formato largo,
validado con pandera al escribir y al leer:

| columna | descripción |
|---|---|
| `sample_id` | índice de la fila t en el CSV original |
| `segment_id` | tramo de la fila t |
| `split` | `val` o `test` (`train` admitido) |
| `target` | `CO2`, `TVOC`, `PM2.5`, `PM10` |
| `horizon` | h |
| `seed` | semilla |
| `model` | nombre del modelo |
| `y_true` | valor real en t + h (escala original) |
| `y_pred` | pronóstico de t + h (escala original) |

Los metadatos de la corrida (quién entrenó, commit, fecha, parámetros) van dentro del Parquet.
`iaq evaluate` escribe:

- `results/tables/metrics_concentration.csv`: MAE, RMSE, R², skill frente a persistencia y
  MAE de CO2 con `y_true > 400` (el 39 % de las lecturas está en el piso de 400 ppm).
- `results/tables/metrics_risk.csv`: accuracy, macro-F1, precision y recall de «alto»
  (niveles 3–4) y matriz de confusión.
- `results/tables/dm_tests.csv`: Diebold-Mariano entre pares de modelos (test, errores
  absolutos, HAC + corrección de Harvey, Leybourne y Newbold).
- `results/figures/`: MAE y R² por horizonte y matrices de confusión de riesgo.

`results/` **sí** se versiona.

## Estructura

```
configs/             data.yaml + un YAML por modelo (validados con pydantic)
src/iaq/
  columns.py         roles fijos de las columnas
  config.py          configuración
  data.py            tramos, split, ventanas, escalador (sin fuga)
  risk.py            regla de riesgo SBS
  results.py         formato de predicciones (pandera)
  metrics.py         métricas y Diebold-Mariano
  models/            base, persistence y stubs (lightgbm, sigkan, gnn, chronos)
  fusion.py          stubs de fusión
  train.py, evaluate.py, figures.py, notion.py, cli.py
tests/               unitarios (sintéticos) + integración con el dataset (@pytest.mark.data)
results/             predicciones, tablas y figuras versionadas
```

## Desarrollo

```bash
uv run ruff check
uv run ruff format --check
uv run pytest                 # todo (los tests de datos se saltan si falta el dataset)
uv run pytest -m "not data"   # lo que corre el CI
```

Commits con [Conventional Commits](https://www.conventionalcommits.org/es/).

## Para Franco

Pasos para entrenar en tu laptop (la GNN, cuando esté implementada):

```bash
# 1. Una sola vez
git clone https://github.com/solaremix/iaq-sbs-forecast.git
cd iaq-sbs-forecast
uv sync --all-groups
# copia dataset.csv en data/raw/dataset.csv y verifica:
shasum -a 256 data/raw/dataset.csv   # 38e1c5b2…4a316a8f31

# 2. Cada vez que haya cambios
git pull
uv sync --all-groups
uv run iaq prepare

# 3. Entrenar y evaluar
uv run iaq train --model gnn --all        # todos los horizontes y semillas 0–4
uv run iaq evaluate

# 4. Subir resultados
git add results/
git commit -m "chore(results): gnn predictions"
git push
```

- Tu nombre queda registrado como «Entrenó» (sale de `git config user.name`; puedes forzarlo
  con `IAQ_TRAINED_BY="Franco" uv run iaq train ...`).
- Para comprobar que todo está bien antes de entrenar: `uv run iaq train --model persistence --all`
  y `uv run pytest`.
- Si `iaq train` dice que los artefactos no corresponden a la config, corre `uv run iaq prepare`.

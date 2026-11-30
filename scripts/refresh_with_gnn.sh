#!/usr/bin/env bash
# Rehace fusión, complementariedad, robustez y evaluate cuando la GNN ya está subida.
# No entrena. La falla de sensor de la GNN necesita sus checkpoints: si no están en esta
# máquina, deben estar ya sus pronósticos en results/predictions/robustness/ (los corre
# quien entrenó la GNN). La robustez de la fusión va después: reajusta con validación
# limpia y aplica los pronósticos degradados de cada experto.
set -euo pipefail
cd "$(dirname "$0")/.."

bash scripts/predictions.sh pull

read -r -a horizons <<< "$(uv run python -c 'from iaq.config import load_data_config as c; print(*c().horizons)')"
read -r -a seeds <<< "$(uv run python -c 'from iaq.config import load_data_config as c; print(*c().seeds)')"
scenario_dirs=(results/predictions/robustness/*/)

missing=0
have_checkpoints=1
have_robustness=1
for h in "${horizons[@]}"; do
  for s in "${seeds[@]}"; do
    pred="results/predictions/gnn/h${h}_s${s}.parquet"
    if [[ ! -f "$pred" ]]; then
      echo "falta ${pred}" >&2
      missing=1
    fi
    [[ -f "checkpoints/gnn_h${h}_s${s}.pt" ]] || have_checkpoints=0
    for dir in "${scenario_dirs[@]}"; do
      [[ -f "${dir}gnn/h${h}_s${s}.parquet" ]] || have_robustness=0
    done
  done
done
if [[ "$have_checkpoints" -eq 0 && "$have_robustness" -eq 0 ]]; then
  echo "faltan los checkpoints de la GNN y sus pronósticos de falla de sensor:" >&2
  echo "quien la entrenó debe correr 'uv run iaq robustness --only gnn' y" >&2
  echo "'bash scripts/predictions.sh push robustness'" >&2
  missing=1
fi
if [[ "$missing" -ne 0 ]]; then
  exit 1
fi

uv run iaq fuse --all-methods --all
uv run iaq complement
if [[ "$have_robustness" -eq 0 ]]; then
  uv run iaq robustness --only gnn
fi
uv run iaq robustness --only fusion
uv run python - <<'PY'
from iaq.config import load_data_config
from iaq.data import load_prepared
from iaq.robustness import write_robustness_report

cfg = load_data_config()
for path in write_robustness_report(cfg, load_prepared(cfg)):
    print(path)
PY
uv run iaq evaluate

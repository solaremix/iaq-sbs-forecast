#!/usr/bin/env bash
# Rehace fusión, complementariedad, robustez y evaluate cuando la GNN ya está subida.
# No entrena. La robustez de la fusión va después de la de la GNN: reajusta con
# validación limpia y aplica los pronósticos degradados de cada experto.
set -euo pipefail
cd "$(dirname "$0")/.."

missing=0
for h in 1 10 30; do
  for s in 0 1 2 3 4; do
    pred="results/predictions/gnn/h${h}_s${s}.parquet"
    ckpt="checkpoints/gnn_h${h}_s${s}.pt"
    if [[ ! -f "$pred" ]]; then
      echo "falta ${pred}" >&2
      missing=1
    fi
    if [[ ! -f "$ckpt" ]]; then
      echo "falta ${ckpt}: la robustez no reentrena" >&2
      missing=1
    fi
  done
done
if [[ "$missing" -ne 0 ]]; then
  exit 1
fi

uv run iaq fuse --all-methods --all
uv run iaq complement
uv run iaq robustness --only gnn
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

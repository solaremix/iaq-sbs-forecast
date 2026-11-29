#!/usr/bin/env bash
# Tunea (si el modelo tiene espacio de búsqueda), entrena todas las semillas, sube las
# predicciones al repo privado y abre un PR con la config y el tuning.
# Uso: bash scripts/run_model.sh <modelo>. Es reanudable.
set -euo pipefail

cd "$(dirname "$0")/.."

model="${1:-}"
if [[ -z "$model" ]]; then
  echo "Uso: bash scripts/run_model.sh <modelo>   (por ejemplo: gnn)" >&2
  exit 2
fi

if [[ "$(uname)" == "Darwin" && -z "${IAQ_CAFFEINATED:-}" ]]; then
  export IAQ_CAFFEINATED=1
  exec caffeinate -i bash "$0" "$@"
fi

fail() {
  echo "Error: $*" >&2
  exit 1
}

started=$(date +%s)
branch_name="results/$model"

command -v uv >/dev/null 2>&1 || fail "falta uv: https://docs.astral.sh/uv/"
command -v gh >/dev/null 2>&1 || fail "falta gh: https://cli.github.com/"
gh auth status >/dev/null 2>&1 || fail "gh no tiene sesión; corre «gh auth login»."
[[ -f data/raw/dataset.csv ]] || fail "falta data/raw/dataset.csv (ver README, «Dataset»)."
[[ -f .env ]] && grep -qE '^IAQ_TRAINED_BY=.+' .env \
  || [[ -n "${IAQ_TRAINED_BY:-}" ]] \
  || fail "define IAQ_TRAINED_BY en .env (ver .env.example)."

branch=$(git branch --show-current)
if [[ "$branch" != "main" && "$branch" != "$branch_name" ]]; then
  fail "estás en la rama '$branch'; cambia a main con «git switch main»."
fi

allowed="^(configs/$model\.yaml|results/tuning/${model}_h[0-9]+\.csv)$"
dirty=$(git status --porcelain | awk '{print $NF}' | grep -vE "$allowed" || true)
[[ -z "$dirty" ]] || fail "hay cambios locales ajenos a $model:"$'\n'"$dirty"
if [[ "$branch" == "main" && -z "$(git status --porcelain)" ]]; then
  git pull --ff-only || fail "git pull falló."
fi

bash scripts/predictions.sh pull
uv sync --all-groups
uv run iaq prepare

if uv run python -c "import sys; from iaq.models import get_model_class; sys.exit(0 if hasattr(get_model_class('$model'), 'suggest') else 1)"; then
  uv run iaq tune --model "$model" --all --freeze
fi
uv run iaq train --model "$model" --all --skip-existing
uv run pytest -m "not data"

uv run python - "$model" <<'PY'
import sys
from pathlib import Path

from iaq.config import load_data_config, load_model_config
from iaq.results import list_prediction_files, read_metadata, read_predictions
from iaq.train import model_seeds

model = sys.argv[1]
data_cfg = load_data_config()
expected = len(data_cfg.horizons) * len(model_seeds(load_model_config(model), data_cfg))
files = list_prediction_files(Path("results/predictions"), model)
if len(files) != expected:
    raise SystemExit(f"se esperaban {expected} Parquets de {model} y hay {len(files)}")
for path in files:
    read_predictions(path)
    commit = str(read_metadata(path).get("commit"))
    if commit.endswith("-dirty") or commit == "unknown":
        raise SystemExit(f"{path.name}: commit no reproducible ({commit})")
print(f"{expected} Parquets de {model} válidos")
PY

if git show-ref --verify --quiet "refs/heads/$branch_name"; then
  git switch "$branch_name"
else
  git switch -c "$branch_name"
fi

bash scripts/predictions.sh push "$model"

git add "configs/$model.yaml"
git add results/tuning/"${model}"_h*.csv 2>/dev/null || true
if git diff --cached --quiet; then
  echo "No hay cambios nuevos que commitear."
else
  git commit -m "chore(results): $model tuning"
fi
git push -u origin HEAD

if pr_url=$(gh pr view --json url --jq .url 2>/dev/null); then
  echo "El PR ya existe: $pr_url"
else
  pr_url=$(gh pr create --base main --title "Resultados de $model" --body \
    "Config y tuning de \`$model\` generados con \`scripts/run_model.sh\`. Las predicciones están en el repo privado de predicciones.")
fi

elapsed=$(( $(date +%s) - started ))
echo "Listo en $((elapsed / 60)) min $((elapsed % 60)) s."
echo "PR: $pr_url"

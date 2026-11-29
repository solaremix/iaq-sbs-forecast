#!/usr/bin/env bash
# Tunea y entrena la GNN en la máquina de Franco. Se puede cortar y volver a correr.
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ -z "${IAQ_CAFFEINATED:-}" ]]; then
  export IAQ_CAFFEINATED=1
  exec caffeinate -i bash "$0" "$@"
fi

fail() {
  echo "Error: $*" >&2
  echo "Si no ves cómo seguir, mándale esta salida a Rodrigo." >&2
  exit 1
}

started=$(date +%s)
hash_ok="38e1c5b29278f368a856e34ff6a91e330e807694259dd9550f363f4a316a8f31"

command -v uv >/dev/null 2>&1 || fail "no está uv. Instálalo desde https://docs.astral.sh/uv/ y vuelve a correr este script."
command -v gh >/dev/null 2>&1 || fail "no está gh. Instálalo con «brew install gh» y vuelve a correr este script."
gh auth status >/dev/null 2>&1 || fail "gh no tiene sesión. Corre «gh auth login» y vuelve a correr este script."

if [[ ! -f data/raw/dataset.csv ]]; then
  fail "falta data/raw/dataset.csv. Bájalo de la carpeta Titulación en Drive y déjalo en esa ruta."
fi
got=$(shasum -a 256 data/raw/dataset.csv | awk '{print $1}')
if [[ "$got" != "$hash_ok" ]]; then
  fail "data/raw/dataset.csv no es el dataset del proyecto (el hash no coincide). Vuelve a bajarlo de la carpeta Titulación en Drive."
fi

if [[ ! -f .env ]] || ! grep -q '^IAQ_TRAINED_BY=Franco$' .env; then
  fail "tu .env tiene que contener la línea IAQ_TRAINED_BY=Franco. No hace falta NOTION_TOKEN."
fi

branch=$(git branch --show-current)
if [[ "$branch" != "main" && "$branch" != "gnn-franco" ]]; then
  fail "estás en la rama '$branch'. Cambia a main con «git switch main» y vuelve a correr este script."
fi

dirty=$(git status --porcelain)
if [[ -n "$dirty" ]]; then
  bad=$(printf '%s\n' "$dirty" | awk '{print $NF}' | grep -v -E '^(configs/gnn.yaml|results/tuning/gnn_h10.csv|results/predictions/gnn(/.*)?)$' || true)
  if [[ -n "$bad" ]]; then
    echo "Hay cambios locales que este script no usa:" >&2
    echo "$bad" >&2
    fail "guárdalos o descártalos y vuelve a correr el script."
  fi
  echo "Sigo donde quedó la corrida anterior."
elif [[ "$branch" == "main" ]]; then
  git pull --ff-only || fail "git pull falló. Revisa la red y que no tengas commits locales sin subir."
fi

uv sync --all-groups
uv run iaq prepare
uv run iaq tune --model gnn --horizon 10 --freeze
uv run iaq train --model gnn --all --skip-existing
uv run pytest -m "not data"

uv run python - <<'PY'
from pathlib import Path

from iaq.results import list_prediction_files, read_metadata, read_predictions

files = list_prediction_files(Path("results/predictions"), "gnn")
if len(files) != 15:
    raise SystemExit(f"se esperaban 15 Parquets de gnn y hay {len(files)}")
for path in files:
    read_predictions(path)
    meta = read_metadata(path)
    if meta.get("trained_by") != "Franco":
        raise SystemExit(f"{path.name}: Entrenó={meta.get('trained_by')!r}, tiene que ser Franco")
    if "dirty" in str(meta.get("commit")):
        raise SystemExit(f"{path.name}: el commit quedó sucio ({meta.get('commit')})")
print("15 Parquets de gnn válidos")
PY

if git show-ref --verify --quiet refs/heads/gnn-franco; then
  git switch gnn-franco
else
  git switch -c gnn-franco
fi

git add configs/gnn.yaml results/predictions/gnn results/tuning/gnn_h10.csv
if git diff --cached --quiet; then
  echo "No hay cambios nuevos que commitear."
else
  git commit -m "chore(results): gnn tuned and trained on the M4"
fi
git push -u origin HEAD

body=$(mktemp)
cat >"$body" <<'EOF'
## Summary
- Tuning de la GNN en h = 10 y los mismos hiperparámetros en h = 1 y h = 30.
- Semillas 0–4 en CPU, entrenadas por Franco.

## Test plan
- [ ] El CI está en verde
- [ ] Hay 15 Parquets válidos en results/predictions/gnn/
- [ ] Entrenó = Franco y el commit no dice -dirty
EOF
if pr_url=$(gh pr view --json url --jq .url 2>/dev/null); then
  echo "El PR ya existe: $pr_url"
else
  pr_url=$(gh pr create --base main --title "GNN de Franco" --body-file "$body")
fi
rm -f "$body"

best=$(uv run python -c 'import pandas as pd; df = pd.read_csv("results/tuning/gnn_h10.csv"); done = df[df.state == "COMPLETE"]; print(f"{done.value.min():.4f}")')
elapsed=$(( $(date +%s) - started ))
echo "Listo en $((elapsed / 60)) min $((elapsed % 60)) s. Mejor MAE de val en h=10: $best"
echo "PR: $pr_url"

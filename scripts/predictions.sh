#!/usr/bin/env bash
# Sincroniza results/predictions/ con el repo privado de predicciones (IAQ_PREDICTIONS_REPO).
# Las predicciones contienen valores del dataset y nunca van al repo de código.
#   bash scripts/predictions.sh pull           clona o actualiza las predicciones
#   bash scripts/predictions.sh push <modelo>  sube las de un modelo
set -euo pipefail

cd "$(dirname "$0")/.."
dir=results/predictions

fail() {
  echo "Error: $*" >&2
  exit 1
}

repo="${IAQ_PREDICTIONS_REPO:-}"
if [[ -z "$repo" && -f .env ]]; then
  repo=$(grep -E '^IAQ_PREDICTIONS_REPO=' .env | tail -1 | cut -d= -f2- | tr -d '"'"'"' ')
fi
[[ -n "$repo" ]] || fail "define IAQ_PREDICTIONS_REPO en .env (formato dueño/repo)."

ensure_clone() {
  if [[ -d "$dir/.git" ]]; then
    return
  fi
  if [[ -d "$dir" && -n "$(ls -A "$dir")" ]]; then
    fail "$dir tiene archivos pero no es un clon de $repo; muévelos a otra carpeta y reintenta."
  fi
  rm -rf "$dir"
  gh repo clone "$repo" "$dir" -- --quiet
  git -C "$dir" config user.email "$(git config user.email)"
  git -C "$dir" config user.name "$(git config user.name)"
}

case "${1:-}" in
  pull)
    ensure_clone
    if git -C "$dir" rev-parse --verify --quiet origin/HEAD >/dev/null \
      || git -C "$dir" ls-remote --exit-code --heads origin >/dev/null 2>&1; then
      git -C "$dir" pull --ff-only --quiet
    fi
    echo "Predicciones al día en $dir"
    ;;
  push)
    model="${2:-}"
    [[ -n "$model" ]] || fail "uso: bash scripts/predictions.sh push <modelo>"
    ensure_clone
    [[ -d "$dir/$model" ]] || fail "no hay predicciones en $dir/$model"
    git -C "$dir" add "$model"
    if git -C "$dir" diff --cached --quiet; then
      echo "Sin predicciones nuevas de $model."
    else
      git -C "$dir" commit --quiet -m "$model: predictions"
    fi
    if git -C "$dir" ls-remote --exit-code --heads origin >/dev/null 2>&1; then
      git -C "$dir" pull --rebase --quiet
    fi
    git -C "$dir" push --quiet -u origin HEAD
    echo "Predicciones de $model subidas a $repo"
    ;;
  *)
    fail "uso: bash scripts/predictions.sh pull | push <modelo>"
    ;;
esac

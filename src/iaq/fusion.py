"""Fusión de expertos ajustada solo con validación.

Los expertos salen de ``configs/fusion.yaml``. La fusión con semilla ``s`` usa la semilla
``s`` de SigKAN y de la GNN, y la semilla 0 de Chronos-2 y de LightGBM. ``fit`` solo recibe
filas de validación: las predicciones de test se leen después, ya con el modelo cerrado,
para escribir el formato fijo.

Los expertos usaron validación para early stopping, así que sus pronósticos de val son
algo optimistas y la fusión hereda ese sesgo. El contexto toma pocos valores distintos
y casi identifica al tramo, porque el tramo se define por el contexto. El test recorre
los mismos tramos que val, más adelante en el tiempo. Por eso la grilla no usa GroupKFold
por tramo: ese pliegue puntúa contextos que la fusión no verá en test y corta el
entrenamiento en las primeras épocas. El corte por defecto es temporal dentro de cada
tramo de val: el primer 70 % ajusta, se saltan 30 filas (el horizonte máximo) y el resto
elige la grilla, las épocas y el alpha de ridge. Un tramo demasiado corto para dejar cola
después del hueco se queda entero en el ajuste. Luego se reajusta con todo val.

Los pesos de ``fusion_weighted`` y el experto de ``fusion_best`` no tienen grilla: se
ajustan con todo val. ``cv: group`` deja disponible el GroupKFold anterior.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from iaq.columns import CONTEXT, TARGETS
from iaq.config import DataConfig, load_model_config
from iaq.data import Prepared
from iaq.results import (
    experts_complete,
    prediction_path,
    read_predictions,
    to_frame,
    write_predictions,
)
from iaq.utils import git_commit, now_iso, set_seed, trained_by

METHODS: tuple[str, ...] = ("mean", "best", "weighted", "ridge", "kan_gate", "mlp_gate")
_FIXED_SEED_EXPERTS = frozenset({"chronos", "lightgbm", "persistence"})
_VAL_LIMITATION = (
    "Los expertos usaron validación para early stopping; sus pronósticos de val son "
    "algo optimistas y la fusión se ajusta sobre ellos."
)


@dataclass
class ExpertPanel:
    """Muestras alineadas de varios expertos. ``fit`` solo acepta ``split == val``."""

    sample_id: np.ndarray
    segment_id: np.ndarray
    split: np.ndarray
    context: np.ndarray
    context_raw: np.ndarray
    y_true: np.ndarray
    preds: np.ndarray
    experts: list[str]
    horizon: int
    target_mean: np.ndarray
    target_scale: np.ndarray

    def require_val(self) -> None:
        found = set(np.unique(self.split))
        if found != {"val"}:
            raise ValueError(
                f"la fusión solo se ajusta con validación; el panel trae {sorted(found)}"
            )


@dataclass
class FusionResult:
    name: str
    weights_: np.ndarray | None = None
    context_weights_: list[dict[str, Any]] = field(default_factory=list)
    n_parameters: int = 0
    chosen_: dict[str, Any] = field(default_factory=dict)
    n_contexts: int = 0


def expert_seed(name: str, fusion_seed: int) -> int:
    """Chronos-2 y LightGBM no tienen semillas propias: siempre la 0."""
    return 0 if name in _FIXED_SEED_EXPERTS else fusion_seed


def resolve_experts(
    root: Path,
    requested: list[str],
    horizon: int,
    fusion_seed: int,
    *,
    allow_missing: bool,
) -> tuple[list[str], list[str]]:
    """Expertos con Parquet para ese horizonte y semilla. Falla si falta uno y no se permite."""
    present: list[str] = []
    missing: list[str] = []
    for name in requested:
        path = prediction_path(root, name, horizon, expert_seed(name, fusion_seed))
        (present if path.exists() else missing).append(name)
    if missing and not allow_missing:
        raise ValueError(
            f"faltan predicciones de {', '.join(missing)} en h={horizon} "
            f"(semilla de fusión {fusion_seed}). Pasa --allow-missing para continuar sin ellos."
        )
    if not present:
        raise ValueError(f"no hay expertos disponibles en h={horizon}, semilla {fusion_seed}")
    return present, missing


def open_uniform_knots(n_basis: int, degree: int, low: float, high: float) -> np.ndarray:
    """Vector de nudos abierto y uniforme. ``n_basis = len(knots) - degree - 1``."""
    n_internal = n_basis - degree - 1
    if n_internal < 0:
        raise ValueError(f"n_basis={n_basis} no alcanza para grado {degree}")
    internal = np.linspace(low, high, n_internal + 2)[1:-1] if n_internal else np.array([])
    return np.concatenate([np.full(degree + 1, low), internal, np.full(degree + 1, high)]).astype(
        np.float64
    )


def bspline_basis(x: np.ndarray, knots: np.ndarray, degree: int) -> np.ndarray:
    """Base B-spline. Fuera del rango se recorta al primer y último nudo útil."""
    from scipy.interpolate import BSpline

    x = np.clip(np.asarray(x, dtype=np.float64), knots[degree], knots[-degree - 1])
    return BSpline.design_matrix(x, knots, degree, extrapolate=False).toarray()


def iter_group_folds(groups: np.ndarray, n_splits: int):
    """Pliegues de GroupKFold. Train y validación no comparten ``segment_id``."""
    unique = np.unique(groups)
    splits = min(int(n_splits), len(unique))
    if splits < 2:
        return
    folder = GroupKFold(n_splits=splits)
    index = np.arange(len(groups))
    yield from folder.split(index, groups=groups)


def temporal_split(
    sample_id: np.ndarray,
    segment_id: np.ndarray,
    *,
    train_frac: float = 0.70,
    gap: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Corte temporal dentro de cada tramo, en el orden de ``sample_id``.

    Ajusta con el primer ``floor(train_frac · n)`` y elige con lo que queda tras
    ``gap`` filas. Si esa cola queda vacía, el tramo entero entra al ajuste: un hueco
    de 30 filas no cabe en los tramos cortos de val.
    """
    if not 0 < train_frac < 1:
        raise ValueError(f"train_frac debe estar en (0, 1), no {train_frac}")
    if gap < 0:
        raise ValueError(f"gap no puede ser negativo, no {gap}")
    sample_id = np.asarray(sample_id)
    segment_id = np.asarray(segment_id)
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    for segment in np.unique(segment_id):
        idx = np.flatnonzero(segment_id == segment)
        order = idx[np.argsort(sample_id[idx], kind="stable")]
        cut = int(np.floor(train_frac * len(order)))
        val_start = cut + int(gap)
        if cut <= 0 or val_start >= len(order):
            train_parts.append(order)
            continue
        train_parts.append(order[:cut])
        val_parts.append(order[val_start:])
    train_idx = np.concatenate(train_parts) if train_parts else np.array([], dtype=int)
    val_idx = np.concatenate(val_parts) if val_parts else np.array([], dtype=int)
    return train_idx, val_idx


def _cv_mode(params: dict[str, Any]) -> str:
    mode = str(params.get("cv", "temporal"))
    if mode not in {"temporal", "group"}:
        raise ValueError(f"cv debe ser 'temporal' o 'group', no {mode!r}")
    return mode


def iter_selection_folds(
    sample_id: np.ndarray, segment_id: np.ndarray, params: dict[str, Any]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Pliegues para elegir hiperparámetros. Vacío si no hay cola de selección."""
    if _cv_mode(params) == "group":
        return list(iter_group_folds(segment_id, int(params.get("n_splits", 5))))
    train_idx, val_idx = temporal_split(
        sample_id,
        segment_id,
        train_frac=float(params.get("train_frac", 0.70)),
        gap=int(params.get("gap", 30)),
    )
    if len(val_idx) == 0:
        return []
    return [(train_idx, val_idx)]


def _standardize(values: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (values - mean) / scale


def _target_stats(prepared: Prepared) -> tuple[np.ndarray, np.ndarray]:
    scaler = prepared.scaler
    idx = [scaler.columns.index(column) for column in TARGETS]
    mean = np.asarray(scaler.mean, dtype=np.float64)[idx]
    scale = np.asarray(scaler.scale, dtype=np.float64)[idx]
    return mean, scale


def _context_rows(prepared: Prepared, sample_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows = prepared.raw.iloc[sample_ids]
    scaled = prepared.scaler.transform(rows)
    idx = [prepared.scaler.columns.index(column) for column in CONTEXT]
    raw = rows[list(CONTEXT)].to_numpy(dtype=np.float64)
    return scaled[:, idx], raw


def load_expert_panel(
    prepared: Prepared,
    root: Path,
    experts: list[str],
    horizon: int,
    fusion_seed: int,
    split: str,
) -> ExpertPanel:
    """Arma un panel de un solo split. ``fit`` pide ``val``; ``predict``, cada split aparte."""
    wides: list[pd.DataFrame] = []
    trues: list[pd.DataFrame] = []
    segments: pd.Series | None = None
    for name in experts:
        frame = read_predictions(
            prediction_path(root, name, horizon, expert_seed(name, fusion_seed))
        )
        sub = frame[frame["split"] == split]
        pred = sub.pivot_table(
            index="sample_id", columns="target", values="y_pred", aggfunc="first"
        )
        true = sub.pivot_table(
            index="sample_id", columns="target", values="y_true", aggfunc="first"
        )
        wides.append(pred.reindex(columns=list(TARGETS)))
        trues.append(true.reindex(columns=list(TARGETS)))
        seg = sub.drop_duplicates("sample_id").set_index("sample_id")["segment_id"]
        segments = seg if segments is None else segments
    ids = wides[0].index
    for other in wides[1:]:
        if not other.index.equals(ids):
            raise ValueError(
                f"los expertos no cubren las mismas muestras de {split} en h={horizon}"
            )
    y_true = trues[0].to_numpy(dtype=np.float64)
    for other in trues[1:]:
        if not np.allclose(y_true, other.to_numpy(dtype=np.float64)):
            raise ValueError(f"y_true no coincide entre expertos en {split}, h={horizon}")
    order = np.argsort(ids.to_numpy(), kind="stable")
    ids_np = ids.to_numpy()[order]
    context, context_raw = _context_rows(prepared, ids_np)
    mean, scale = _target_stats(prepared)
    preds = np.stack([wide.to_numpy(dtype=np.float64)[order] for wide in wides], axis=1)
    assert segments is not None
    return ExpertPanel(
        sample_id=ids_np,
        segment_id=segments.loc[ids].to_numpy()[order],
        split=np.full(len(ids_np), split, dtype=object),
        context=context,
        context_raw=context_raw,
        y_true=y_true[order],
        preds=preds,
        experts=list(experts),
        horizon=horizon,
        target_mean=mean,
        target_scale=scale,
    )


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


class MeanFusion:
    """Promedio simple. No se ajusta."""

    name = "fusion_mean"

    def fit(self, panel: ExpertPanel) -> FusionResult:
        panel.require_val()
        k = panel.preds.shape[1]
        return FusionResult(self.name, weights_=np.full(k, 1.0 / k), n_parameters=0)

    def predict(self, panel: ExpertPanel, fitted: FusionResult) -> np.ndarray:
        return panel.preds.mean(axis=1)


class BestFusion:
    """El experto de menor MAE de validación, por objetivo."""

    name = "fusion_best"

    def fit(self, panel: ExpertPanel) -> FusionResult:
        panel.require_val()
        err = np.mean(np.abs(panel.y_true[:, None, :] - panel.preds), axis=0)
        choice = np.argmin(err, axis=0)
        return FusionResult(self.name, weights_=choice.astype(np.int64), n_parameters=0)

    def predict(self, panel: ExpertPanel, fitted: FusionResult) -> np.ndarray:
        choice = np.asarray(fitted.weights_)
        out = np.empty_like(panel.y_true)
        for j, expert_index in enumerate(choice):
            out[:, j] = panel.preds[:, int(expert_index), j]
        return out


class WeightedFusion:
    """Pesos del símplex por objetivo, minimizando el MAE de todo val.

    No hay grilla: el corte temporal no elige estos pesos.
    """

    name = "fusion_weighted"

    def fit(self, panel: ExpertPanel) -> FusionResult:
        from scipy.optimize import minimize

        panel.require_val()
        k = panel.preds.shape[1]
        weights = np.zeros((panel.y_true.shape[1], k), dtype=np.float64)
        for j in range(panel.y_true.shape[1]):
            features = panel.preds[:, :, j]
            target = panel.y_true[:, j]

            def objective(candidate: np.ndarray, features=features, target=target) -> float:
                return _mae(target, features @ candidate)

            result = minimize(
                objective,
                np.full(k, 1.0 / k),
                method="SLSQP",
                bounds=[(0.0, 1.0)] * k,
                constraints={"type": "eq", "fun": lambda candidate: np.sum(candidate) - 1.0},
            )
            found = result.x if result.success else np.full(k, 1.0 / k)
            found = np.clip(found, 0.0, None)
            weights[j] = found / found.sum()
        return FusionResult(self.name, weights_=weights, n_parameters=int(weights.size))

    def predict(self, panel: ExpertPanel, fitted: FusionResult) -> np.ndarray:
        weights = np.asarray(fitted.weights_)
        return np.einsum("nkj,jk->nj", panel.preds, weights)


class RidgeFusion:
    """Stacking ridge por objetivo. El alpha se elige con el corte de ``params['cv']``."""

    name = "fusion_ridge"

    def __init__(self, params: dict[str, Any]) -> None:
        self.params = params
        self.alphas = [float(alpha) for alpha in params.get("ridge_alphas", [1.0])]

    def fit(self, panel: ExpertPanel) -> FusionResult:
        panel.require_val()
        models: list[Ridge] = []
        chosen: list[float] = []
        for j in range(panel.y_true.shape[1]):
            features = panel.preds[:, :, j]
            target = panel.y_true[:, j]
            alpha = self._select_alpha(features, target, panel.sample_id, panel.segment_id)
            model = Ridge(alpha=alpha)
            model.fit(features, target)
            models.append(model)
            chosen.append(alpha)
        return FusionResult(
            self.name,
            n_parameters=sum(model.n_features_in_ + int(model.fit_intercept) for model in models),
            chosen_={"alphas": chosen, "models": models, "cv": _cv_mode(self.params)},
        )

    def predict(self, panel: ExpertPanel, fitted: FusionResult) -> np.ndarray:
        models = fitted.chosen_["models"]
        return np.column_stack(
            [model.predict(panel.preds[:, :, j]) for j, model in enumerate(models)]
        )

    def _select_alpha(
        self,
        features: np.ndarray,
        target: np.ndarray,
        sample_id: np.ndarray,
        groups: np.ndarray,
    ) -> float:
        folds = iter_selection_folds(sample_id, groups, self.params)
        if not folds:
            return self.alphas[0]
        scores = []
        for alpha in self.alphas:
            fold_mae = []
            for train_idx, val_idx in folds:
                model = Ridge(alpha=alpha)
                model.fit(features[train_idx], target[train_idx])
                fold_mae.append(_mae(target[val_idx], model.predict(features[val_idx])))
            scores.append(float(np.mean(fold_mae)))
        return self.alphas[int(np.argmin(scores))]


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _context_weight_rows(
    context_raw: np.ndarray,
    weights: np.ndarray,
    experts: list[str],
    *,
    method: str,
    horizon: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Un peso por combinación de contexto, experto y objetivo (media si el contexto se repite)."""
    keys = np.round(context_raw, 6)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    rows: list[dict[str, Any]] = []
    for index in range(int(inverse.max()) + 1):
        mask = inverse == index
        raw = context_raw[mask][0]
        mean_w = weights[mask].mean(axis=0)
        for j, target in enumerate(TARGETS):
            for e, expert in enumerate(experts):
                record = {
                    "method": method,
                    "horizon": horizon,
                    "seed": seed,
                    "expert": expert,
                    "target": target,
                    "weight": float(mean_w[e, j]),
                }
                for column, value in zip(CONTEXT, raw, strict=True):
                    record[column] = float(value)
                rows.append(record)
    return rows


class GateFusion:
    """Compuerta contextual: mini-KAN de B-splines, o una MLP de tamaño parecido."""

    def __init__(self, kind: str, params: dict[str, Any], seed: int, name: str) -> None:
        if kind not in {"kan", "mlp"}:
            raise ValueError(f"compuerta desconocida {kind!r}")
        self.kind = kind
        self.params = params
        self.seed = seed
        self.name = name

    def fit(self, panel: ExpertPanel) -> FusionResult:
        import torch

        panel.require_val()
        grid = self._grid()
        folds = iter_selection_folds(panel.sample_id, panel.segment_id, self.params)
        best_spec = grid[0]
        best_score = np.inf
        best_epochs = int(self.params.get("gate_epochs", 40))
        if folds:
            for spec in grid:
                fold_scores = []
                fold_epochs = []
                for train_idx, val_idx in folds:
                    state, score, epochs = self._train(
                        torch, panel, train_idx, val_idx, spec, early_stop=True
                    )
                    del state
                    fold_scores.append(score)
                    fold_epochs.append(epochs)
                score = float(np.mean(fold_scores))
                if score < best_score:
                    best_score = score
                    best_spec = spec
                    best_epochs = max(1, int(np.median(fold_epochs)))
        state, _, _ = self._train(
            torch,
            panel,
            np.arange(len(panel.sample_id)),
            None,
            best_spec,
            early_stop=False,
            epochs=best_epochs,
        )
        weights = self._weights(torch, state, panel.context, panel)
        n_params = int(sum(array.size for array in state.values()))
        n_contexts = len(np.unique(np.round(panel.context_raw, 6), axis=0))
        chosen: dict[str, Any] = {
            "state": state,
            "spec": best_spec,
            "epochs": best_epochs,
            "cv": _cv_mode(self.params),
        }
        if np.isfinite(best_score):
            chosen["cv_mae"] = float(best_score)
        return FusionResult(
            self.name,
            n_parameters=n_params,
            n_contexts=n_contexts,
            chosen_=chosen,
            context_weights_=_context_weight_rows(
                panel.context_raw,
                weights,
                panel.experts,
                method=self.name,
                horizon=panel.horizon,
                seed=self.seed,
            ),
        )

    def predict(self, panel: ExpertPanel, fitted: FusionResult) -> np.ndarray:
        import torch

        weights = self._weights(torch, fitted.chosen_["state"], panel.context, panel)
        return np.einsum("nkj,nkj->nj", weights, panel.preds)

    def _grid(self) -> list[dict[str, float]]:
        if self.kind == "kan":
            return [
                {"n_basis": int(basis), "l2": float(l2), "hidden": 0}
                for basis in self.params.get("kan_bases", [4, 8])
                for l2 in self.params.get("kan_l2", [0.01, 0.1])
            ]
        return [
            {"n_basis": 0, "l2": float(l2), "hidden": int(hidden)}
            for hidden in self.params.get("mlp_hidden", [8, 16])
            for l2 in self.params.get("mlp_l2", [0.01, 0.1])
        ]

    def _train(
        self,
        torch,
        panel: ExpertPanel,
        train_idx: np.ndarray,
        val_idx: np.ndarray | None,
        spec: dict[str, float],
        *,
        early_stop: bool,
        epochs: int | None = None,
    ):
        set_seed(self.seed)
        n_out = panel.preds.shape[1] * len(TARGETS)
        context = torch.tensor(panel.context, dtype=torch.float32)
        preds = torch.tensor(panel.preds, dtype=torch.float32)
        target = torch.tensor(panel.y_true, dtype=torch.float32)
        mean = torch.tensor(panel.target_mean, dtype=torch.float32)
        scale = torch.tensor(panel.target_scale, dtype=torch.float32)
        basis = None
        if self.kind == "kan":
            knots = open_uniform_knots(int(spec["n_basis"]), 3, -2.0, 2.0)
            columns = [
                bspline_basis(panel.context[:, i], knots, 3) for i in range(panel.context.shape[1])
            ]
            basis = torch.tensor(np.stack(columns, axis=1), dtype=torch.float32)
            coeff = torch.zeros(
                (n_out, panel.context.shape[1], int(spec["n_basis"])), dtype=torch.float32
            )
            bias = torch.zeros(n_out, dtype=torch.float32)
            params = [coeff.requires_grad_(), bias.requires_grad_()]
        else:
            hidden = int(spec["hidden"])
            layer1 = torch.nn.Linear(panel.context.shape[1], hidden)
            layer2 = torch.nn.Linear(hidden, n_out)
            torch.nn.init.zeros_(layer2.weight)
            torch.nn.init.zeros_(layer2.bias)
            params = list(layer1.parameters()) + list(layer2.parameters())
            coeff = bias = None
        optimizer = torch.optim.Adam(params, lr=float(self.params.get("gate_lr", 0.01)))
        limit = int(epochs if epochs is not None else self.params.get("gate_epochs", 40))
        patience = int(self.params.get("gate_patience", 8))
        batch = int(self.params.get("batch_size", 512))
        best_state = _clone_state(params)
        best_score = np.inf
        wait = 0
        best_epoch = 1
        train_ids = torch.tensor(train_idx, dtype=torch.long)
        for epoch in range(1, limit + 1):
            order = train_ids[torch.randperm(len(train_ids))]
            for start in range(0, len(order), batch):
                batch_ids = order[start : start + batch]
                loss = _gate_loss(
                    self.kind,
                    batch_ids,
                    context,
                    basis,
                    preds,
                    target,
                    mean,
                    scale,
                    params,
                    float(spec["l2"]),
                    coeff,
                    bias,
                    layer1 if self.kind == "mlp" else None,
                    layer2 if self.kind == "mlp" else None,
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if val_idx is None:
                best_state = _clone_state(params)
                best_epoch = epoch
                continue
            with torch.no_grad():
                val_ids = torch.tensor(val_idx, dtype=torch.long)
                score = float(
                    _gate_loss(
                        self.kind,
                        val_ids,
                        context,
                        basis,
                        preds,
                        target,
                        mean,
                        scale,
                        params,
                        0.0,
                        coeff,
                        bias,
                        layer1 if self.kind == "mlp" else None,
                        layer2 if self.kind == "mlp" else None,
                    )
                )
            if score < best_score - 1e-6:
                best_score = score
                best_epoch = epoch
                best_state = _clone_state(params)
                wait = 0
            else:
                wait += 1
                if early_stop and wait >= patience:
                    break
        return best_state, best_score, best_epoch

    def _weights(
        self, torch, state: dict[str, np.ndarray], context: np.ndarray, panel: ExpertPanel
    ):
        with torch.no_grad():
            ctx = torch.tensor(context, dtype=torch.float32)
            if self.kind == "kan":
                n_basis = state["coeff"].shape[-1]
                knots = open_uniform_knots(n_basis, 3, -2.0, 2.0)
                columns = [bspline_basis(context[:, i], knots, 3) for i in range(context.shape[1])]
                basis = torch.tensor(np.stack(columns, axis=1), dtype=torch.float32)
                coeff = torch.tensor(state["coeff"])
                bias = torch.tensor(state["bias"])
                logits = torch.einsum("nib,oib->no", basis, coeff) + bias
            else:
                layer1_w = torch.tensor(state["layer1.weight"])
                layer1_b = torch.tensor(state["layer1.bias"])
                layer2_w = torch.tensor(state["layer2.weight"])
                layer2_b = torch.tensor(state["layer2.bias"])
                hidden = torch.relu(ctx @ layer1_w.T + layer1_b)
                logits = hidden @ layer2_w.T + layer2_b
            shaped = logits.reshape(len(context), panel.preds.shape[1], len(TARGETS)).numpy()
        return _softmax(shaped)


def _clone_state(params: list[Any]) -> dict[str, np.ndarray]:
    names = ["coeff", "bias"] if len(params) == 2 and params[0].ndim == 3 else None
    if names is not None:
        cloned = {}
        for name, param in zip(names, params, strict=True):
            cloned[name] = param.detach().cpu().numpy().copy()
        return cloned
    keys = ["layer1.weight", "layer1.bias", "layer2.weight", "layer2.bias"]
    cloned = {}
    for key, param in zip(keys, params, strict=True):
        cloned[key] = param.detach().cpu().numpy().copy()
    return cloned


def _gate_loss(
    kind,
    ids,
    context,
    basis,
    preds,
    target,
    mean,
    scale,
    params,
    l2: float,
    coeff,
    bias,
    layer1,
    layer2,
):
    if kind == "kan":
        logits = torch_einsum_logits(basis, ids, coeff, bias)
        penalty = coeff.pow(2).mean() + bias.pow(2).mean()
    else:
        hidden = torch_relu(context[ids] @ layer1.weight.T + layer1.bias)
        logits = hidden @ layer2.weight.T + layer2.bias
        penalty = sum(param.pow(2).mean() for param in params) / len(params)
    k = preds.shape[1]
    n_targets = target.shape[1]
    shaped = logits.reshape(len(ids), k, n_targets)
    shifted = shaped - shaped.amax(dim=1, keepdim=True)
    weights = shifted.exp()
    weights = weights / weights.sum(dim=1, keepdim=True)
    z_pred = (preds[ids] - mean) / scale
    z_true = (target[ids] - mean) / scale
    mixed = (weights * z_pred).sum(dim=1)
    return (mixed - z_true).abs().mean() + l2 * penalty


def torch_einsum_logits(basis, ids, coeff, bias):
    return __import__("torch").einsum("nib,oib->no", basis[ids], coeff) + bias


def torch_relu(values):
    return __import__("torch").relu(values)


def _as_long(
    panel: ExpertPanel,
    y_pred: np.ndarray,
    *,
    name: str,
    seed: int,
) -> pd.DataFrame:
    parts = [
        to_frame(
            sample_id=panel.sample_id,
            segment_id=panel.segment_id,
            split=panel.split,
            target=[target] * len(panel.sample_id),
            horizon=panel.horizon,
            seed=seed,
            model=name,
            y_true=panel.y_true[:, j],
            y_pred=y_pred[:, j],
        )
        for j, target in enumerate(TARGETS)
    ]
    return pd.concat(parts, ignore_index=True)


def _fit_method(method: str, panel: ExpertPanel, params: dict[str, Any], seed: int, name: str):
    if method == "mean":
        return MeanFusion().fit(panel), MeanFusion()
    if method == "best":
        return BestFusion().fit(panel), BestFusion()
    if method == "weighted":
        return WeightedFusion().fit(panel), WeightedFusion()
    if method == "ridge":
        model = RidgeFusion(params)
        return model.fit(panel), model
    kind = "kan" if method == "kan_gate" else "mlp"
    model = GateFusion(kind, params, seed, name)
    return model.fit(panel), model


def run_fuse(
    data_cfg: DataConfig,
    prepared: Prepared,
    *,
    methods: list[str],
    horizons: list[int],
    seeds: list[int],
    allow_missing: bool,
    ablations: bool,
    configs_dir: Path = Path("configs"),
) -> list[Path]:
    """Ajusta cada método con val y escribe val+test. No elige nada con test."""
    unknown = [method for method in methods if method not in METHODS]
    if unknown:
        raise ValueError(f"método desconocido: {', '.join(unknown)}; válidos: {', '.join(METHODS)}")
    fusion_cfg = load_model_config("fusion", configs_dir)
    params = fusion_cfg.params
    requested = [str(name) for name in params["experts"]]
    root = data_cfg.path("predictions")
    who = trained_by()
    commit = git_commit()
    written: list[Path] = []
    for horizon in horizons:
        for seed in seeds:
            present, missing = resolve_experts(
                root, requested, horizon, seed, allow_missing=allow_missing
            )
            jobs = [(method, present, f"fusion_{method}") for method in methods]
            if ablations:
                jobs.extend(_ablation_jobs(root, methods, present, horizon, seed))
            for method, experts, name in jobs:
                written.append(
                    _run_job(
                        prepared,
                        root,
                        params,
                        method,
                        experts,
                        name,
                        horizon,
                        seed,
                        missing,
                        who,
                        commit,
                    )
                )
    return written


def _ablation_jobs(
    root: Path,
    methods: list[str],
    present: list[str],
    horizon: int,
    seed: int,
) -> list[tuple[str, list[str], str]]:
    jobs: list[tuple[str, list[str], str]] = []
    gates = [method for method in methods if method in {"kan_gate", "mlp_gate"}]
    for method in gates:
        for dropped in present:
            kept = [name for name in present if name != dropped]
            if kept:
                jobs.append((method, kept, f"fusion_{method}_wo_{dropped}"))
        extra = [*present, "lightgbm"]
        path = prediction_path(root, "lightgbm", horizon, 0)
        if "lightgbm" not in present and path.exists():
            jobs.append((method, extra, f"fusion_{method}_plus_lightgbm"))
    return jobs


def _run_job(
    prepared: Prepared,
    root: Path,
    params: dict[str, Any],
    method: str,
    experts: list[str],
    name: str,
    horizon: int,
    seed: int,
    missing: list[str],
    who: str,
    commit: str,
) -> Path:
    started = time.perf_counter()
    val_panel = load_expert_panel(prepared, root, experts, horizon, seed, "val")
    fitted, model = _fit_method(method, val_panel, params, seed, name)
    fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    parts = []
    for split in ("val", "test"):
        panel = load_expert_panel(prepared, root, experts, horizon, seed, split)
        y_hat = model.predict(panel, fitted)
        parts.append(_as_long(panel, y_hat, name=name, seed=seed))
    frame = pd.concat(parts, ignore_index=True)
    predict_seconds = time.perf_counter() - started
    metadata = {
        "model": name,
        "horizon": horizon,
        "seed": seed,
        "trained_by": who,
        "commit": commit,
        "created_at": now_iso(),
        "experts": experts,
        "missing_experts": missing,
        "val_limitation": _VAL_LIMITATION,
        "preliminary": not experts_complete(experts),
        "n_contexts": fitted.n_contexts
        or len(np.unique(np.round(val_panel.context_raw, 6), axis=0)),
        "n_parameters": fitted.n_parameters,
        "n_parameters_unit": "weights",
        "device": "cpu",
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "cv": _cv_mode(params),
        "target_mode": "level",
        "gate_weights": fitted.context_weights_,
        "chosen": {
            key: value for key, value in fitted.chosen_.items() if key not in {"models", "state"}
        },
    }
    if isinstance(model, RidgeFusion):
        metadata["chosen"] = {"alphas": fitted.chosen_["alphas"], "cv": fitted.chosen_["cv"]}
    return write_predictions(frame, root, metadata)

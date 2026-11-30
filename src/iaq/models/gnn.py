"""GNN relacional: 10 nodos (las variables) y aristas aprendidas o por correlación.

La feature de cada nodo es su serie de L pasos, ya escalada. El grafo principal sale
de embeddings de nodo: la adyacencia es σ(E Eᵀ) y entra a ``GATConv`` como atributo de
arista. La ablación ``graph: correlation`` fija las aristas con |corr| ≥ umbral,
calculada solo sobre filas de train. La lectura usa los 4 nodos objetivo y una cabeza
lineal. La pérdida es L1 estandarizada, con early stopping sobre el MAE de validación.

Espacio de tuning (el grafo se queda en ``learned``): ``target_mode`` {delta, level},
``hidden_dim`` {32, 64}, ``heads`` {2, 4}, ``num_layers`` {1, 2},
``learning_rate`` {0.001, 0.0003}.

La adyacencia aprendida (o la de correlación) queda en ``extra_metadata`` del Parquet.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from iaq.columns import INPUTS, TARGETS
from iaq.data import Prepared, WindowSet
from iaq.models.base import ForecastModel
from iaq.training import (
    EarlyStop,
    checkpoint_dir,
    epoch_indices,
    reconstruct,
    report_epoch,
    resolve_device,
    target_mode,
    training_targets,
)

N_NODES = len(INPUTS)


def train_correlation(prepared: Prepared) -> np.ndarray:
    """Correlación de Pearson (10, 10) usando solo filas cuyo bloque es train."""
    train_rows = prepared.rows.index[prepared.rows["block"].to_numpy() == "train"]
    values = prepared.scaler.transform(prepared.raw.loc[train_rows])
    return np.nan_to_num(np.corrcoef(values, rowvar=False), nan=0.0)


def _edges(
    graph: str, corr: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    if graph == "learned":
        nodes = np.arange(N_NODES)
        return np.repeat(nodes, N_NODES), np.tile(nodes, N_NODES), None
    if graph == "correlation":
        keep = (np.abs(corr) >= threshold) | np.eye(N_NODES, dtype=bool)
        src, dst = np.where(keep)
        return src, dst, np.abs(corr)[src, dst].astype(np.float32)
    raise ValueError(f"graph {graph!r} no es learned ni correlation")


def _make_net(
    length: int,
    hidden: int,
    heads: int,
    n_layers: int,
    dropout: float,
    graph: str,
    src: np.ndarray,
    dst: np.ndarray,
    fixed_attr: np.ndarray | None,
    corr: np.ndarray,
):
    """La misma red que entrena ``fit``. ``load_checkpoint`` la reconstruye y no reentrena."""
    import torch
    from torch import nn
    from torch_geometric.nn import GATConv

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(length, hidden)
            self.emb = nn.Parameter(torch.randn(N_NODES, hidden) * 0.1)
            index = torch.tensor(np.stack([src, dst]), dtype=torch.long)
            self.register_buffer("edge_index", index)
            self.convs = nn.ModuleList(
                [
                    GATConv(
                        hidden,
                        hidden // heads,
                        heads=heads,
                        dropout=dropout,
                        edge_dim=1,
                        add_self_loops=False,
                    )
                    for _ in range(n_layers)
                ]
            )
            self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(n_layers)])
            self.head = nn.Linear(len(TARGETS) * hidden, len(TARGETS))
            self.drop = nn.Dropout(dropout)
            if fixed_attr is not None:
                self.register_buffer("fixed_attr", torch.tensor(fixed_attr))

        def adjacency(self) -> torch.Tensor:
            if graph == "correlation":
                return torch.tensor(np.abs(corr), dtype=torch.float32, device=self.emb.device)
            return torch.sigmoid(self.emb @ self.emb.T)

        def edge_attr(self) -> torch.Tensor:
            if graph == "correlation":
                return self.fixed_attr.unsqueeze(-1)
            weight = torch.sigmoid(self.emb @ self.emb.T)
            return weight[self.edge_index[0], self.edge_index[1]].unsqueeze(-1)

        def forward(self, nodes: torch.Tensor) -> torch.Tensor:
            batch, _, _ = nodes.shape
            hidden_nodes = self.proj(nodes).reshape(batch * N_NODES, hidden)
            edges = self.edge_index.size(1)
            shift = torch.arange(batch, device=nodes.device) * N_NODES
            shift = shift.repeat_interleave(edges)
            edge_index = self.edge_index.repeat(1, batch) + shift.unsqueeze(0)
            attr = self.edge_attr().repeat(batch, 1)
            for conv, norm in zip(self.convs, self.norms, strict=True):
                updated = conv(hidden_nodes, edge_index, edge_attr=attr)
                hidden_nodes = self.drop(torch.relu(norm(updated)))
            hidden_nodes = hidden_nodes.view(batch, N_NODES, hidden)
            return self.head(hidden_nodes[:, : len(TARGETS), :].reshape(batch, -1))

    return Net()


class GNNModel(ForecastModel):
    name = "gnn"

    @staticmethod
    def suggest(trial, params: dict) -> dict:
        chosen = dict(params)
        chosen["graph"] = "learned"
        chosen["target_mode"] = trial.suggest_categorical("target_mode", ["delta", "level"])
        chosen["hidden_dim"] = trial.suggest_categorical("hidden_dim", [32, 64])
        chosen["heads"] = trial.suggest_categorical("heads", [2, 4])
        chosen["num_layers"] = trial.suggest_categorical("num_layers", [1, 2])
        chosen["learning_rate"] = trial.suggest_categorical("learning_rate", [0.001, 0.0003])
        return chosen

    def fit(self, train: WindowSet, val: WindowSet) -> None:
        import torch
        from torch import nn

        from iaq.utils import set_seed

        params = self.config.params
        mode = target_mode(params)
        device_name = resolve_device(str(params.get("device", "auto")))
        set_seed(self.seed)
        hidden = int(params.get("hidden_dim", 64))
        heads = int(params.get("heads", 4))
        if hidden % heads != 0:
            raise ValueError(f"hidden_dim {hidden} debe ser divisible por heads {heads}")
        graph = str(params.get("graph", "learned"))
        corr = train_correlation(train.prepared)
        src, dst, fixed_attr = _edges(graph, corr, float(params.get("correlation_threshold", 0.3)))
        length = int(train.inputs().shape[1])
        dropout = float(params.get("dropout", 0.1))
        n_layers = int(params.get("num_layers", 2))
        device = torch.device(device_name)
        net = _make_net(
            length, hidden, heads, n_layers, dropout, graph, src, dst, fixed_attr, corr
        ).to(device)
        optimizer = torch.optim.Adam(net.parameters(), lr=float(params.get("learning_rate", 1e-3)))
        loss_fn = nn.L1Loss()
        x_train = np.transpose(train.inputs(), (0, 2, 1))
        y_train = training_targets(train, mode)
        x_val = np.transpose(val.inputs(), (0, 2, 1))
        y_val = training_targets(val, mode)
        stopper = EarlyStop(int(params.get("patience", 10)))
        epochs = int(params.get("epochs", 100))
        batch_size = int(params.get("batch_size", 256))
        for epoch in range(epochs):
            net.train()
            order = epoch_indices(len(x_train), self.seed, epoch, shuffle=True)
            for start in range(0, len(order), batch_size):
                batch = order[start : start + batch_size]
                xb = torch.tensor(x_train[batch], dtype=torch.float32, device=device)
                yb = torch.tensor(y_train[batch], dtype=torch.float32, device=device)
                optimizer.zero_grad(set_to_none=True)
                loss_fn(net(xb), yb).backward()
                optimizer.step()
            score = _batch_mae(net, x_val, y_val, batch_size, device)
            state = {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}
            if epochs >= 20:
                print(f"gnn h={train.horizon} seed={self.seed} epoch={epoch} val_mae={score:.4f}")
            report_epoch(getattr(self, "optuna_trial", None), score, epoch)
            if stopper.update(score, state):
                break
        if stopper.state is None:
            raise RuntimeError("la GNN no completó ninguna época")
        net.load_state_dict(stopper.state)
        net.to(device)
        net.eval()
        torch.save(
            {"state_dict": stopper.state, "graph": graph},
            checkpoint_dir() / f"gnn_h{train.horizon}_s{self.seed}.pt",
        )
        self.net_ = net
        self.mode_ = mode
        self.device = device_name
        self.batch_size_ = batch_size
        self.n_parameters = int(sum(p.numel() for p in net.parameters() if p.requires_grad))
        self.n_parameters_unit = "weights"
        self.best_val_mae_ = float(stopper.best)
        self.library_versions = {"torch": torch.__version__}
        adjacency = np.round(net.adjacency().detach().cpu().numpy(), 6).tolist()
        self.extra_metadata = {"graph": graph, "adjacency": adjacency}
        if device_name == "mps":
            self.determinism_note = (
                "MPS no ofrece el mismo determinismo que CPU. "
                "El device real de cada semilla queda en el Parquet."
            )

    def load_checkpoint(self, horizon: int, windows: WindowSet) -> None:
        import torch

        from iaq.hparams import resolve_params

        path = checkpoint_dir() / f"gnn_h{horizon}_s{self.seed}.pt"
        saved = torch.load(path, map_location="cpu", weights_only=False)
        params = resolve_params(self.config.params, horizon)
        hidden = int(params.get("hidden_dim", 64))
        heads = int(params.get("heads", 4))
        if hidden % heads != 0:
            raise ValueError(f"hidden_dim {hidden} debe ser divisible por heads {heads}")
        graph = str(saved.get("graph", params.get("graph", "learned")))
        corr = train_correlation(windows.prepared)
        src, dst, fixed_attr = _edges(graph, corr, float(params.get("correlation_threshold", 0.3)))
        length = int(windows.inputs().shape[1])
        net = _make_net(
            length,
            hidden,
            heads,
            int(params.get("num_layers", 2)),
            float(params.get("dropout", 0.1)),
            graph,
            src,
            dst,
            fixed_attr,
            corr,
        )
        net.load_state_dict(saved["state_dict"])
        device_name = resolve_device(str(params.get("device", "auto")))
        net.to(torch.device(device_name))
        net.eval()
        self.net_ = net
        self.mode_ = target_mode(params)
        self.device = device_name
        self.batch_size_ = int(params.get("batch_size", 256))
        self.n_parameters = int(sum(p.numel() for p in net.parameters() if p.requires_grad))
        self.n_parameters_unit = "weights"
        self.library_versions = {"torch": torch.__version__}
        self.extra_metadata = {"graph": graph}

    def predict_array(self, windows: WindowSet) -> np.ndarray:
        import torch

        values = np.transpose(windows.inputs(), (0, 2, 1))
        device = torch.device(self.device)
        self.net_.eval()
        chunks = []
        with torch.no_grad():
            for start in range(0, len(values), self.batch_size_):
                xb = torch.tensor(
                    values[start : start + self.batch_size_], dtype=torch.float32, device=device
                )
                chunks.append(self.net_(xb).detach().cpu().numpy())
        return reconstruct(windows, np.concatenate(chunks, axis=0), self.mode_)

    def predict(self, windows: WindowSet) -> pd.DataFrame:
        return self._to_long(windows, self.predict_array(windows))


def _batch_mae(net, values: np.ndarray, target: np.ndarray, batch_size: int, device) -> float:
    import torch

    net.eval()
    total = 0.0
    with torch.no_grad():
        for start in range(0, len(values), batch_size):
            xb = torch.tensor(
                values[start : start + batch_size], dtype=torch.float32, device=device
            )
            yb = torch.tensor(
                target[start : start + batch_size], dtype=torch.float32, device=device
            )
            total += torch.abs(net(xb) - yb).sum().item()
    net.train()
    return total / target.size

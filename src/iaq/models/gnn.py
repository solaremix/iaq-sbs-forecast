"""GNN relacional entre variables (STUB).

Diseño previsto (Fase 1):

* PyTorch Geometric. Grafo de 10 nodos = las 10 variables de entrada.
* Feature de cada nodo = su serie escalada en la ventana (vector de longitud L).
* Aristas: grafo aprendido (matriz de adyacencia entrenable, p. ej. por embeddings de
  nodo) o grafo fijo por correlación calculada SOLO con filas de train
  (``params.graph``, ``params.correlation_threshold``).
* ``params.num_layers`` capas ``GATConv`` (``heads``, ``hidden_dim``, dropout), lectura de
  los nodos de los 4 objetivos y cabeza lineal → 4 concentraciones en t + h.
* Un modelo por horizonte, early stopping con val, ``torch.manual_seed(seed)`` y
  algoritmos deterministas. Franco lo entrena en su laptop con
  ``uv run iaq train --model gnn --all``.
"""

from iaq.models.base import StubModel


class GNNModel(StubModel):
    name = "gnn"

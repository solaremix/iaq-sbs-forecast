"""LightGBM con features tabulares de la ventana (STUB).

Diseño previsto (Fase 1):

* Features por ventana [t − L + 1, t], calculadas sobre las 10 entradas escaladas:
  rezagos ``x[t − k]`` para k en ``params.lags`` y estadísticos de la ventana
  (``params.window_stats``: media, desviación, mínimo, máximo, último − primero).
  El contexto (People density, ventilación, puerta) entra como su valor en t.
* Un `lightgbm.LGBMRegressor` por objetivo y horizonte (4 × |horizontes| modelos), con
  ``random_state = seed`` y ``deterministic=True``.
* Early stopping con val (``params.early_stopping_rounds``); test nunca se toca.
* Predicción en escala original (el objetivo se entrena en escala original o se desescala
  con el `Scaler` guardado).

Requiere el grupo ``models`` y, en macOS, ``brew install libomp``.
"""

from iaq.models.base import StubModel


class LightGBMModel(StubModel):
    name = "lightgbm"

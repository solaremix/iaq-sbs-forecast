"""Chronos-2 zero-shot con covariables (STUB).

Diseño previsto (Fase 1):

* ``chronos-forecasting >= 2.0`` con ``Chronos2Pipeline.from_pretrained(params.model_id)``.
* Zero-shot: ``fit`` no entrena nada (solo carga el modelo). Semilla única.
* Por ventana: contexto = las L filas de los 4 objetivos (multivariado) y como covariables
  pasadas las otras 6 entradas. Covariables futuras conocidas: el contexto (People
  density, ventilación, puerta) se mantiene constante dentro del tramo, así que puede
  pasarse para t + 1 … t + h sin fuga.
* Índice temporal sintético regular por tramo (frecuencia ``params.synthetic_freq``), ya
  que el CSV no trae marcas de tiempo.
* Se pide el horizonte h y se toma la mediana del pronóstico en t + h, en escala original.
"""

from iaq.models.base import StubModel


class ChronosModel(StubModel):
    name = "chronos"

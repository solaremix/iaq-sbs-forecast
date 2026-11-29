"""SigKAN: firma de camino + capas KAN (STUB).

Diseño previsto (Fase 1):

* Paquete oficial ``sigkan`` (Keras 3) con ``KERAS_BACKEND=torch`` fijado antes de
  importar keras. ``keras_sig`` importa jax, por eso jax está en el grupo ``models``.
* Entrada: ventana escalada (L, 10). Capa ``SigKAN(units, signature_level=2)`` que combina
  la firma de camino de nivel 2 con una red KAN; luego ``Flatten`` + ``Dense(4)``.
* Salida: las 4 concentraciones en t + h (escaladas; se desescalan con el `Scaler`).
* Un modelo por horizonte. Pérdida MAE o MSE, Adam, early stopping con val
  (``params.patience``). ``keras.utils.set_random_seed(seed)`` + `iaq.utils.set_seed`.
* Semillas 0–4 para medir varianza.
"""

from iaq.models.base import StubModel


class SigKANModel(StubModel):
    name = "sigkan"

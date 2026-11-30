"""SigKAN: firma de camino de nivel 2 y una capa densa de 4 salidas.

``KERAS_BACKEND=torch`` se fija antes de importar Keras. La red es
``(L, 10) → SigKAN(units, sig_level=2) → Flatten → Dense(4)``. La pérdida es L1
sobre los objetivos estandarizados y el early stopping mira el MAE de validación.
``keras.utils.set_random_seed(seed)`` más `iaq.utils.set_seed`.

En esta instalación (sigkan 0.2.0) el constructor es ``SigKAN(unit, sig_level, dropout)``,
no ``units`` / ``signature_level``. La salida de la capa conserva el eje temporal
``(lote, L, units)``; Flatten lo aplana.

Espacio de tuning: ``target_mode`` {delta, level}, ``units`` {8, 16},
``learning_rate`` {0.001, 0.0003}, ``dropout`` {0.0, 0.1}, ``batch_size`` {128, 256}.

Device: se respeta ``params.device``. Las corridas reportadas van en CPU. Keras, si no
se le indica el device antes de importarlo, prefiere MPS.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from iaq.columns import INPUTS, TARGETS
from iaq.data import WindowSet
from iaq.models.base import ForecastModel
from iaq.training import (
    checkpoint_dir,
    reconstruct,
    report_epoch,
    resolve_device,
    target_mode,
    training_targets,
)

_KERAS_DEVICE = {"cpu": "cpu", "cuda": "cuda", "mps": "mps"}


class SigKANModel(ForecastModel):
    name = "sigkan"

    @staticmethod
    def suggest(trial, params: dict) -> dict:
        chosen = dict(params)
        chosen["target_mode"] = trial.suggest_categorical("target_mode", ["delta", "level"])
        chosen["units"] = trial.suggest_categorical("units", [8, 16])
        chosen["learning_rate"] = trial.suggest_categorical("learning_rate", [0.001, 0.0003])
        chosen["dropout"] = trial.suggest_categorical("dropout", [0.0, 0.1])
        chosen["batch_size"] = trial.suggest_categorical("batch_size", [128, 256])
        return chosen

    def fit(self, train: WindowSet, val: WindowSet) -> None:
        params = self.config.params
        mode = target_mode(params)
        device = resolve_device(str(params.get("device", "auto")))
        keras = _import_keras(str(params.get("keras_backend", "torch")), device)
        import torch
        from sigkan import SigKAN

        from iaq.utils import set_seed

        set_seed(self.seed, int(params.get("torch_threads", 6)))
        keras.utils.set_random_seed(self.seed)
        length = train.inputs().shape[1]
        units = int(params.get("units", 16))
        inputs = keras.Input(shape=(length, len(train.prepared.scaler.columns)))
        hidden = SigKAN(
            units,
            int(params.get("signature_level", 2)),
            dropout=float(params.get("dropout", 0.0)),
        )(inputs)
        outputs = keras.layers.Dense(4)(keras.layers.Flatten()(hidden))
        model = keras.Model(inputs, outputs)
        model.compile(
            optimizer=keras.optimizers.Adam(float(params.get("learning_rate", 1e-3))),
            loss="mae",
        )
        epochs = int(params.get("epochs", 100))

        class _OptunaReport(keras.callbacks.Callback):
            def __init__(self, trial) -> None:
                super().__init__()
                self.trial = trial

            def on_epoch_end(self, epoch, logs=None):
                report_epoch(self.trial, float((logs or {})["val_loss"]), epoch)

        history = model.fit(
            train.inputs().astype(np.float32),
            training_targets(train, mode).astype(np.float32),
            validation_data=(
                val.inputs().astype(np.float32),
                training_targets(val, mode).astype(np.float32),
            ),
            epochs=epochs,
            batch_size=int(params.get("batch_size", 256)),
            verbose=2 if epochs >= 20 else 0,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=int(params.get("patience", 10)),
                    restore_best_weights=True,
                ),
                keras.callbacks.ModelCheckpoint(
                    str(checkpoint_dir() / f"sigkan_h{train.horizon}_s{self.seed}.weights.h5"),
                    monitor="val_loss",
                    save_best_only=True,
                    save_weights_only=True,
                ),
                _OptunaReport(getattr(self, "optuna_trial", None)),
            ],
        )
        self.model_ = model
        self.mode_ = mode
        self.device = device
        self.n_parameters = int(model.count_params())
        self.n_parameters_unit = "weights"
        self.best_val_mae_ = float(min(history.history["val_loss"]))
        self.library_versions = {"keras": keras.__version__, "torch": torch.__version__}
        if device == "mps":
            self.determinism_note = (
                "MPS no ofrece el mismo determinismo que CPU. "
                "torch.use_deterministic_algorithms queda en warn_only."
            )

    def load_checkpoint(self, horizon: int, length: int) -> None:
        """Carga los pesos de una corrida ya hecha. No vuelve a entrenar."""
        from iaq.hparams import resolve_params

        params = resolve_params(self.config.params, horizon)
        self.config = self.config.model_copy(update={"params": params})
        device = resolve_device(str(params.get("device", "cpu")))
        keras = _import_keras(str(params.get("keras_backend", "torch")), device)
        from sigkan import SigKAN

        from iaq.utils import set_seed

        set_seed(self.seed, int(params.get("torch_threads", 6)))
        keras.utils.set_random_seed(self.seed)
        path = checkpoint_dir() / f"sigkan_h{horizon}_s{self.seed}.weights.h5"
        if not path.exists():
            raise FileNotFoundError(f"no hay checkpoint {path.name}; no se reentrena")
        inputs = keras.Input(shape=(length, len(INPUTS)))
        hidden = SigKAN(
            int(params.get("units", 16)),
            int(params.get("signature_level", 2)),
            dropout=float(params.get("dropout", 0.0)),
        )(inputs)
        outputs = keras.layers.Dense(len(TARGETS))(keras.layers.Flatten()(hidden))
        model = keras.Model(inputs, outputs)
        model.load_weights(path)
        self.model_ = model
        self.mode_ = target_mode(params)
        self.device = device

    def predict_array(self, windows: WindowSet) -> np.ndarray:
        raw = self.model_.predict(
            windows.inputs().astype(np.float32),
            batch_size=int(self.config.params.get("batch_size", 256)),
            verbose=0,
        )
        return reconstruct(windows, raw, self.mode_)

    def predict(self, windows: WindowSet) -> pd.DataFrame:
        return self._to_long(windows, self.predict_array(windows))


def _import_keras(backend: str, device: str):
    """Importa Keras en el device pedido. Hay que fijarlo antes del primer import."""
    import sys

    os.environ["KERAS_BACKEND"] = backend
    wanted = _KERAS_DEVICE[device]
    if "keras" not in sys.modules:
        os.environ["KERAS_TORCH_DEVICE"] = wanted
    import keras
    from keras.src.backend.torch.core import get_device

    if keras.backend.backend() != "torch":
        raise RuntimeError(
            "SigKAN necesita KERAS_BACKEND=torch antes de importar Keras "
            f"(backend actual: {keras.backend.backend()})"
        )
    actual = str(get_device())
    if not actual.startswith(wanted):
        raise RuntimeError(
            f"Keras ya está en {actual} y este modelo pide {wanted}. "
            f"Exporta KERAS_TORCH_DEVICE={wanted} antes de iniciar el proceso."
        )
    return keras

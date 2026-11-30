"""Configuración validada con pydantic (`configs/data.yaml` y `configs/{modelo}.yaml`)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DEFAULT_DATA_CONFIG = Path("configs/data.yaml")
DEFAULT_NOTION_CONFIG = Path("configs/notion.yaml")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsConfig(_Strict):
    raw: Path = Path("data/raw/dataset.csv")
    processed: Path = Path("data/processed")
    predictions: Path = Path("results/predictions")
    tables: Path = Path("results/tables")
    figures: Path = Path("results/figures")
    tuning: Path = Path("results/tuning")


class SplitConfig(_Strict):
    train: float = Field(0.70, gt=0, lt=1)
    val: float = Field(0.15, gt=0, lt=1)
    test: float = Field(0.15, gt=0, lt=1)

    @model_validator(mode="after")
    def _sum_to_one(self) -> SplitConfig:
        if abs(self.train + self.val + self.test - 1.0) > 1e-9:
            raise ValueError("las proporciones train/val/test deben sumar 1")
        return self


class RiskConfig(_Strict):
    #: Corte de PM10 (µg/m³). Cualquier valor en [36, 48] reproduce `Level`.
    pm10_cutoff: float = Field(40.0, gt=0)


class DataConfig(_Strict):
    paths: PathsConfig = PathsConfig()
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    window_length: int = Field(30, ge=1)
    horizons: tuple[int, ...] = (1, 10, 30)
    split: SplitConfig = SplitConfig()
    #: Filas descartadas entre bloques train/val/test. `None` = horizonte máximo.
    gap: int | None = Field(None, ge=0)
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    risk: RiskConfig = RiskConfig()
    #: Directorio base para resolver rutas relativas (no va en el YAML).
    root: Path = Field(Path("."), exclude=True)

    @field_validator("horizons", "seeds")
    @classmethod
    def _unique_sorted(cls, v: tuple[int, ...]) -> tuple[int, ...]:
        if not v:
            raise ValueError("no puede estar vacío")
        if len(set(v)) != len(v):
            raise ValueError("valores repetidos")
        if min(v) < 0:
            raise ValueError("valores negativos")
        return tuple(sorted(v))

    @field_validator("horizons")
    @classmethod
    def _positive(cls, v: tuple[int, ...]) -> tuple[int, ...]:
        if min(v) < 1:
            raise ValueError("los horizontes deben ser >= 1")
        return v

    @property
    def max_horizon(self) -> int:
        return max(self.horizons)

    @property
    def effective_gap(self) -> int:
        return self.max_horizon if self.gap is None else self.gap

    def path(self, name: str) -> Path:
        """Ruta absoluta de `paths.<name>` resuelta contra `root`."""
        p = getattr(self.paths, name)
        return p if p.is_absolute() else (self.root / p).resolve()

    def fingerprint(self) -> str:
        """Hash de los parámetros que determinan los artefactos de `prepare`."""
        payload = {
            "sha256": self.sha256,
            "window_length": self.window_length,
            "horizons": list(self.horizons),
            "split": self.split.model_dump(),
            "gap": self.effective_gap,
        }
        blob = json.dumps(payload, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


class ModelConfig(_Strict):
    name: str
    #: Semillas a entrenar con `--all`. `None` = las de `data.yaml`.
    seeds: tuple[int, ...] | None = None
    #: `False` en los stubs: el diseño está documentado pero no implementado.
    implemented: bool = True
    params: dict[str, Any] = Field(default_factory=dict)


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} debe contener un mapeo YAML")
    return data


def _project_root(config_path: Path) -> Path:
    """La raíz del proyecto es el padre de `configs/`."""
    return config_path.resolve().parent.parent


def load_data_config(path: Path = DEFAULT_DATA_CONFIG) -> DataConfig:
    return DataConfig(**_read_yaml(path), root=_project_root(path))


def load_model_config(name: str, configs_dir: Path = Path("configs")) -> ModelConfig:
    path = configs_dir / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no existe {path}")
    cfg = ModelConfig(**_read_yaml(path))
    if cfg.name != name:
        raise ValueError(f"{path}: name={cfg.name!r} no coincide con el archivo")
    return cfg


NOTION_FIELDS = (
    "model",
    "target",
    "horizon",
    "seed",
    "mae",
    "rmse",
    "r2",
    "skill",
    "macro_f1",
    "high_recall",
    "trained_by",
    "commit",
    "created_at",
)


class NotionConfig(_Strict):
    """Nombres de propiedades y etiquetas de la base de corridas en Notion."""

    title: str
    split: str = "test"
    properties: dict[str, str]
    model_labels: dict[str, str]
    fusion_label: str

    @field_validator("properties")
    @classmethod
    def _all_fields(cls, v: dict[str, str]) -> dict[str, str]:
        missing = sorted(set(NOTION_FIELDS) - set(v))
        extra = sorted(set(v) - set(NOTION_FIELDS))
        if missing or extra:
            raise ValueError(f"properties: faltan {missing}, sobran {extra}")
        return v


def load_notion_config(path: Path = DEFAULT_NOTION_CONFIG) -> NotionConfig:
    return NotionConfig(**_read_yaml(path))

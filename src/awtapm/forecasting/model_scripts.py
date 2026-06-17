from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path
from types import ModuleType

from awtapm.forecasting.base import ModelSpec
from awtapm.forecasting.deep_common import DeepModelConfig

MODEL_SCRIPT_ROOT = Path(__file__).resolve().parents[3] / "models"
CATEGORY_ORDER: dict[str, list[str]] = {
    "classical": [
        "naive_last",
        "moving_average_3",
        "moving_average_6",
        "drift",
        "simple_exponential_smoothing",
        "holt",
        "holt_winters_add",
        "holt_winters_mul",
        "autoregression",
        "theta",
        "best_arima",
        "best_sarima",
        "unobserved_components",
    ],
    "ml": [
        "linear_regression_lags",
        "ridge_lags",
        "lasso_lags",
        "elastic_net_lags",
        "random_forest_lags",
        "extra_trees_lags",
        "gradient_boosting_lags",
        "mlp_lags",
    ],
    "deep": [
        "lstm",
        "bilstm",
    ],
}


def load_model_specs(
    category: str,
    *,
    deep_config: DeepModelConfig | None = None,
    random_state: int = 42,
) -> list[ModelSpec]:
    directory = _category_directory(category)
    if not directory.exists():
        raise FileNotFoundError(f"Model script directory does not exist: {directory}")

    discovered: dict[str, ModelSpec] = {}
    for path in sorted(directory.glob("*.py")):
        if path.name.startswith("_"):
            continue
        spec = _load_model_spec(path, deep_config=deep_config, random_state=random_state)
        discovered[spec.name] = spec

    ordered_names = CATEGORY_ORDER.get(category, sorted(discovered))
    missing = [name for name in ordered_names if name not in discovered]
    if missing:
        raise FileNotFoundError(f"Missing model script(s) for category '{category}': {missing}")

    ordered_specs = [discovered[name] for name in ordered_names if name in discovered]
    extras = [spec for name, spec in sorted(discovered.items()) if name not in ordered_names]
    return [*ordered_specs, *extras]


def load_default_model_specs(
    *,
    include_deep: bool = False,
    deep_config: DeepModelConfig | None = None,
    random_state: int = 42,
) -> list[ModelSpec]:
    specs = [
        *load_model_specs("classical", deep_config=deep_config, random_state=random_state),
        *load_model_specs("ml", deep_config=deep_config, random_state=random_state),
    ]
    if include_deep:
        specs.extend(load_model_specs("deep", deep_config=deep_config, random_state=random_state))
    return specs


def _category_directory(category: str) -> Path:
    return MODEL_SCRIPT_ROOT / category


def _load_model_spec(
    path: Path,
    *,
    deep_config: DeepModelConfig | None,
    random_state: int,
) -> ModelSpec:
    module = _import_module_from_path(path)
    builder = getattr(module, "build_model_spec", None)
    if builder is None:
        raise AttributeError(f"Model script '{path}' does not define build_model_spec().")

    kwargs: dict[str, object] = {}
    signature = inspect.signature(builder)
    if "deep_config" in signature.parameters:
        kwargs["deep_config"] = deep_config
    if "random_state" in signature.parameters:
        kwargs["random_state"] = random_state

    spec = builder(**kwargs)
    if not isinstance(spec, ModelSpec):
        raise TypeError(f"Model script '{path}' returned {type(spec).__name__}, expected ModelSpec.")
    return spec


def _import_module_from_path(path: Path) -> ModuleType:
    module_name = f"awtapm_model_{path.parent.name}_{path.stem}"
    module_spec = importlib.util.spec_from_file_location(module_name, path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"Unable to import model script: {path}")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module

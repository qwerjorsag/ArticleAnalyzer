from __future__ import annotations

from awtapm.forecasting.base import ModelSpec
from awtapm.forecasting.bilstm import BiLSTMForecaster
from awtapm.forecasting.deep_common import DeepModelConfig
from awtapm.forecasting.lstm import LSTMForecaster


TorchSequenceForecaster = LSTMForecaster


def build_deep_model_specs(config: DeepModelConfig | None = None) -> list[ModelSpec]:
    from awtapm.forecasting.model_scripts import load_model_specs

    return load_model_specs("deep", deep_config=config or DeepModelConfig())

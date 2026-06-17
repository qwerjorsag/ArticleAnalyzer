from awtapm.forecasting.base import ModelSpec
from awtapm.forecasting.bilstm import BiLSTMForecaster
from awtapm.forecasting.deep_common import DeepModelConfig


def build_model_spec(*, deep_config: DeepModelConfig | None = None, random_state: int = 42) -> ModelSpec:
    resolved_config = deep_config or DeepModelConfig()
    return ModelSpec(name="bilstm", factory=lambda: BiLSTMForecaster(config=resolved_config))

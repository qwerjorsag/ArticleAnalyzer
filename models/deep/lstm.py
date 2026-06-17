from awtapm.forecasting.base import ModelSpec
from awtapm.forecasting.deep_common import DeepModelConfig
from awtapm.forecasting.lstm import LSTMForecaster


def build_model_spec(*, deep_config: DeepModelConfig | None = None, random_state: int = 42) -> ModelSpec:
    resolved_config = deep_config or DeepModelConfig()
    return ModelSpec(name="lstm", factory=lambda: LSTMForecaster(config=resolved_config))

from awtapm.forecasting.base import ModelSpec
from awtapm.forecasting.classical import HoltForecaster


def build_model_spec(*, deep_config=None, random_state: int = 42) -> ModelSpec:
    return ModelSpec(name="holt", factory=HoltForecaster)

from awtapm.forecasting.base import ModelSpec
from awtapm.forecasting.classical import MovingAverageForecaster


def build_model_spec(*, deep_config=None, random_state: int = 42) -> ModelSpec:
    return ModelSpec(name="moving_average_3", factory=lambda: MovingAverageForecaster(window=3))

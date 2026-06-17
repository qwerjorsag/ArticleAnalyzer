from awtapm.forecasting.base import ModelSpec
from awtapm.forecasting.classical import BestArimaForecaster


def build_model_spec(*, deep_config=None, random_state: int = 42) -> ModelSpec:
    return ModelSpec(name="best_arima", factory=BestArimaForecaster)

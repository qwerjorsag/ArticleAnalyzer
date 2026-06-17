from awtapm.forecasting.base import ModelSpec
from awtapm.forecasting.classical import HoltWintersForecaster


def build_model_spec(*, deep_config=None, random_state: int = 42) -> ModelSpec:
    return ModelSpec(name="holt_winters_add", factory=lambda: HoltWintersForecaster(seasonal="add", trend="add"))

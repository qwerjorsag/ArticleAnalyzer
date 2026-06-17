from awtapm.forecasting.base import ModelSpec
from awtapm.forecasting.classical import BestSarimaForecaster


def build_model_spec(*, deep_config=None, random_state: int = 42) -> ModelSpec:
    return ModelSpec(name="best_sarima", factory=BestSarimaForecaster, is_slow=True)

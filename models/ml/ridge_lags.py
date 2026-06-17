from awtapm.forecasting.base import ModelSpec
from awtapm.forecasting.ml import LagRegressorForecaster
from sklearn.linear_model import Ridge


def build_model_spec(*, deep_config=None, random_state: int = 42) -> ModelSpec:
    return ModelSpec(name="ridge_lags", factory=lambda: LagRegressorForecaster(estimator=Ridge(alpha=1.0), name="ridge_lags", scaled=True))

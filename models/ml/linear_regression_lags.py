from awtapm.forecasting.base import ModelSpec
from awtapm.forecasting.ml import LagRegressorForecaster
from sklearn.linear_model import LinearRegression


def build_model_spec(*, deep_config=None, random_state: int = 42) -> ModelSpec:
    return ModelSpec(
        name="linear_regression_lags",
        factory=lambda: LagRegressorForecaster(estimator=LinearRegression(), name="linear_regression_lags", scaled=True),
    )

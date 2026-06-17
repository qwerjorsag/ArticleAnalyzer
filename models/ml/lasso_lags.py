from awtapm.forecasting.base import ModelSpec
from awtapm.forecasting.ml import LagRegressorForecaster
from sklearn.linear_model import Lasso


def build_model_spec(*, deep_config=None, random_state: int = 42) -> ModelSpec:
    return ModelSpec(
        name="lasso_lags",
        factory=lambda: LagRegressorForecaster(estimator=Lasso(alpha=0.01, max_iter=5000), name="lasso_lags", scaled=True),
    )

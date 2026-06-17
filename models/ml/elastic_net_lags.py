from awtapm.forecasting.base import ModelSpec
from awtapm.forecasting.ml import LagRegressorForecaster
from sklearn.linear_model import ElasticNet


def build_model_spec(*, deep_config=None, random_state: int = 42) -> ModelSpec:
    return ModelSpec(
        name="elastic_net_lags",
        factory=lambda: LagRegressorForecaster(
            estimator=ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000),
            name="elastic_net_lags",
            scaled=True,
        ),
    )

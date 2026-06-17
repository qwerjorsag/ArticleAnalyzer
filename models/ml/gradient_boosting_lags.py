from awtapm.forecasting.base import ModelSpec
from awtapm.forecasting.ml import LagRegressorForecaster
from sklearn.ensemble import GradientBoostingRegressor


def build_model_spec(*, deep_config=None, random_state: int = 42) -> ModelSpec:
    return ModelSpec(
        name="gradient_boosting_lags",
        factory=lambda: LagRegressorForecaster(
            estimator=GradientBoostingRegressor(
                random_state=random_state,
                n_estimators=500,
                validation_fraction=0.2,
                n_iter_no_change=15,
                tol=1e-4,
            ),
            name="gradient_boosting_lags",
            scaled=False,
        ),
    )

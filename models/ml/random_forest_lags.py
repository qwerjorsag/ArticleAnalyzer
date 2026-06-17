from awtapm.forecasting.base import ModelSpec
from awtapm.forecasting.ml import LagRegressorForecaster
from sklearn.ensemble import RandomForestRegressor


def build_model_spec(*, deep_config=None, random_state: int = 42) -> ModelSpec:
    return ModelSpec(
        name="random_forest_lags",
        factory=lambda: LagRegressorForecaster(
            estimator=RandomForestRegressor(
                n_estimators=250,
                random_state=random_state,
                min_samples_leaf=2,
                n_jobs=-1,
            ),
            name="random_forest_lags",
            scaled=False,
        ),
    )

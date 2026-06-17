from awtapm.forecasting.base import ModelSpec
from awtapm.forecasting.ml import LagRegressorForecaster
from sklearn.ensemble import ExtraTreesRegressor


def build_model_spec(*, deep_config=None, random_state: int = 42) -> ModelSpec:
    return ModelSpec(
        name="extra_trees_lags",
        factory=lambda: LagRegressorForecaster(
            estimator=ExtraTreesRegressor(
                n_estimators=300,
                random_state=random_state,
                min_samples_leaf=2,
                n_jobs=-1,
            ),
            name="extra_trees_lags",
            scaled=False,
        ),
    )

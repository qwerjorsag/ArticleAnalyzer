from awtapm.forecasting.base import ModelSpec
from awtapm.forecasting.ml import LagRegressorForecaster
from sklearn.neural_network import MLPRegressor


def build_model_spec(*, deep_config=None, random_state: int = 42) -> ModelSpec:
    return ModelSpec(
        name="mlp_lags",
        factory=lambda: LagRegressorForecaster(
            estimator=MLPRegressor(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                learning_rate_init=0.001,
                max_iter=1000,
                early_stopping=True,
                n_iter_no_change=20,
                random_state=random_state,
            ),
            name="mlp_lags",
            scaled=True,
        ),
    )

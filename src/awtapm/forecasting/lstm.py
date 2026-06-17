from __future__ import annotations

from awtapm.forecasting.deep_common import DeepModelConfig, TorchSequenceForecasterBase


class LSTMForecaster(TorchSequenceForecasterBase):
    def __init__(self, config: DeepModelConfig | None = None, random_state: int = 42) -> None:
        super().__init__(name="lstm", bidirectional=False, random_state=random_state, config=config)

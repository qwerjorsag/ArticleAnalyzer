from __future__ import annotations

from awtapm.forecasting.deep_common import DeepModelConfig, TorchSequenceForecasterBase


class BiLSTMForecaster(TorchSequenceForecasterBase):
    def __init__(self, config: DeepModelConfig | None = None, random_state: int = 42) -> None:
        super().__init__(name="bilstm", bidirectional=True, random_state=random_state, config=config)

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

try:
    import torch
except ImportError:  # pragma: no cover - handled by runtime environment
    torch = None

from awtapm.forecasting.bilstm import BiLSTMForecaster
from awtapm.forecasting.deep import DeepModelConfig
from awtapm.forecasting.lstm import LSTMForecaster
from awtapm.forecasting.frequency import infer_frequency_info


class DeepForecasterTests(unittest.TestCase):
    def test_lstm_and_bilstm_use_cuda_when_available(self) -> None:
        if torch is None:
            self.skipTest("torch is not installed")

        index = pd.date_range("2020-01-01", periods=48, freq="MS")
        values = 50 + np.linspace(0, 4, len(index)) + np.sin(np.arange(len(index)) / 3.0)
        series = pd.Series(values, index=index, name="brent_crude")
        frequency = infer_frequency_info(series.index)

        config = DeepModelConfig(hidden_size=8, dense_units=4, epochs=2, patience=1, batch_size=8)
        expected_device = "cuda" if torch.cuda.is_available() else "cpu"

        for model_cls in (LSTMForecaster, BiLSTMForecaster):
            fitted = model_cls(config=config).fit(series, frequency)
            self.assertEqual(fitted.device.type, expected_device)
            self.assertEqual(len(fitted.predict(6)), 6)
            self.assertIsInstance(fitted.early_stopped, bool)
            self.assertIn(fitted.stop_reason, {"no_validation_improvement", "completed_max_epochs"})


if __name__ == "__main__":
    unittest.main()

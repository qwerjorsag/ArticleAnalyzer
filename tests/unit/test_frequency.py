from __future__ import annotations

import unittest

import pandas as pd

from awtapm.forecasting.frequency import default_rolling_step, infer_frequency_info, one_year_horizon


class FrequencyInferenceTests(unittest.TestCase):
    def test_monthly_frequency_is_detected(self) -> None:
        index = pd.date_range("2020-01-01", periods=24, freq="MS")
        info = infer_frequency_info(index)
        self.assertEqual(info.label, "monthly")
        self.assertEqual(one_year_horizon(info), 12)
        self.assertEqual(default_rolling_step(info), 1)


if __name__ == "__main__":
    unittest.main()

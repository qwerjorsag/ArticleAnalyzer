from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import pandas as pd


SCRIPT_PATH = (
    Path(__file__).resolve().parents[2]
    / "onlyOne"
    / "bilstmandtextpredictioncombination"
    / "core.py"
)
SPEC = importlib.util.spec_from_file_location("bilstm_text_combination_core", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class BiLSTMTextPredictionCombinationTests(unittest.TestCase):
    def test_keyword_gate_detects_direct_and_contextual_relevance(self) -> None:
        self.assertTrue(MODULE.passes_keyword_gate("OPEC weighs deeper oil output cuts", ""))
        self.assertTrue(
            MODULE.passes_keyword_gate(
                "Shipping fears rise after attacks in Red Sea",
                "Sanctions and supply disruption could hit exports",
            )
        )
        self.assertFalse(MODULE.passes_keyword_gate("Tennis champion wins another grand slam", ""))

    def test_aggregate_scores_by_target_month_builds_expected_features(self) -> None:
        target_months = [pd.Timestamp("2024-04-01"), pd.Timestamp("2024-05-01")]
        records = [
            {
                "llm_scored": True,
                "relevance_to_oil": 3,
                "confidence": 0.9,
                "expected_1m_direction_for_brent": 1,
                "supply_risk": 2,
                "demand_risk": 0,
                "geopolitical_tension": 2,
                "opec_signal": 1,
                "shipping_disruption": 1,
                "sanctions_signal": 1,
                "usd_macro_pressure": 0,
                "target_month": "2024-04-01",
                "headline": "OPEC signals cuts",
            },
            {
                "llm_scored": True,
                "relevance_to_oil": 2,
                "confidence": 0.5,
                "expected_1m_direction_for_brent": -1,
                "supply_risk": -1,
                "demand_risk": -2,
                "geopolitical_tension": 0,
                "opec_signal": 0,
                "shipping_disruption": 0,
                "sanctions_signal": 0,
                "usd_macro_pressure": -1,
                "target_month": "2024-04-01",
                "headline": "Weak demand worries grow",
            },
            {
                "llm_scored": False,
                "relevance_to_oil": None,
                "target_month": "2024-05-01",
                "headline": "Skipped article",
            },
        ]

        frame = MODULE.aggregate_scores_by_target_month(records, target_months, minimum_relevance=1)

        self.assertEqual(frame.shape[0], 2)
        april = frame.iloc[0]
        may = frame.iloc[1]
        self.assertEqual(april["relevant_article_count"], 2)
        self.assertGreater(april["weighted_relevance"], 0.0)
        self.assertEqual(april["bullish_article_count"], 1)
        self.assertEqual(april["bearish_article_count"], 1)
        self.assertIn("OPEC signals cuts", april["top_headlines"])
        self.assertEqual(may["relevant_article_count"], 0)
        self.assertEqual(may["weighted_relevance"], 0.0)

    def test_validate_attribute_payload_normalizes_types(self) -> None:
        payload = MODULE.validate_attribute_payload(
            {
                "relevance_to_oil": "2",
                "supply_risk": "1",
                "demand_risk": 0,
                "geopolitical_tension": 1,
                "opec_signal": -1,
                "shipping_disruption": 0,
                "sanctions_signal": 1,
                "usd_macro_pressure": -2,
                "expected_1m_direction_for_brent": "1",
                "confidence": "0.75",
            }
        )
        self.assertEqual(payload["relevance_to_oil"], 2)
        self.assertEqual(payload["expected_1m_direction_for_brent"], 1)
        self.assertAlmostEqual(payload["confidence"], 0.75)


if __name__ == "__main__":
    unittest.main()

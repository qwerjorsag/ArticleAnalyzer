from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[2] / "onlyOne" / "processedarticles" / "analyze_processed_articles.py"
SPEC = importlib.util.spec_from_file_location("analyze_processed_articles", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class AnalyzeProcessedArticlesTests(unittest.TestCase):
    def test_cleanup_removes_nonessential_processed_reports(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            removable_names = [
                "publication_month_counts.csv",
                "publication_weekday_counts.csv",
                "publication_hour_counts.csv",
                "byline_counts_top_20.csv",
                "section_counts_top_20.csv",
                "pillar_counts_top_20.csv",
                "type_counts_top_20.csv",
            ]
            for name in removable_names:
                (output_dir / name).write_text("placeholder", encoding="utf-8")

            MODULE.cleanup_processed_analysis_outputs(output_dir=output_dir, top_n=20)

            for name in removable_names:
                self.assertFalse((output_dir / name).exists(), msg=f"{name} should be deleted")

    def test_analyze_processed_articles_maps_processed_body_field(self) -> None:
        records = [
            {
                "headline": "oil price rises",
                "trail_text": "market reacts fast",
                "byline": "Author One",
                "wordcount": 120,
                "web_publication_date": "2025-01-10T10:00:00Z",
                "last_modified": "2025-01-10T12:00:00Z",
                "body_text_processed": "oil market price rise supply demand",
            },
            {
                "headline": "energy outlook",
                "trail_text": "",
                "byline": "",
                "wordcount": 80,
                "web_publication_date": "2025-02-11T11:00:00Z",
                "last_modified": "2025-02-11T12:00:00Z",
                "body_text_processed": "demand forecast cuts output",
            },
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "processed.jsonl"
            input_path.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")

            analysis = MODULE.analyze_processed_articles_jsonl(input_path=input_path, top_n=20, length_bins=5)

        self.assertEqual(analysis["summary"]["article_count"], 2)
        self.assertEqual(analysis["summary"]["processed_body_text_field"], "body_text_processed")
        self.assertIn("analysis_basis", analysis["summary"])
        self.assertNotIn("unique_id_count", analysis["summary"])
        self.assertNotIn("duplicate_url_count", analysis["summary"])
        self.assertEqual(analysis["section_counts_top"], [])
        self.assertEqual(analysis["pillar_counts_top"], [])
        self.assertEqual(analysis["type_counts_top"], [])
        self.assertGreater(analysis["summary"]["body_word_length"]["mean"], 0)


if __name__ == "__main__":
    unittest.main()

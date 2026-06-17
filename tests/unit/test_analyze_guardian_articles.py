from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[2] / "onlyOne" / "analyze_guardian_articles.py"
SPEC = importlib.util.spec_from_file_location("analyze_guardian_articles", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class AnalyzeGuardianArticlesTests(unittest.TestCase):
    def test_analyze_articles_jsonl_returns_expected_summary(self) -> None:
        records = [
            {
                "id": "a",
                "web_url": "https://example.com/a",
                "body_text": "alpha beta gamma",
                "headline": "First headline",
                "byline": "Author One",
                "section_name": "World news",
                "pillar_name": "News",
                "type": "article",
                "wordcount": 3,
                "web_publication_date": "2024-01-10T10:00:00Z",
            },
            {
                "id": "b",
                "web_url": "https://example.com/b",
                "body_text": "delta epsilon",
                "headline": "Second headline",
                "byline": "",
                "section_name": "World news",
                "pillar_name": "News",
                "type": "article",
                "wordcount": 2,
                "web_publication_date": "2025-02-11T11:00:00Z",
            },
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "articles.jsonl"
            input_path.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")

            analysis = MODULE.analyze_articles_jsonl(input_path=input_path, top_n=10, length_bins=5)

        self.assertEqual(analysis["summary"]["article_count"], 2)
        self.assertEqual(analysis["summary"]["missing_byline_count"], 1)
        self.assertEqual(analysis["summary"]["body_word_length"]["max"], 3)
        self.assertEqual(len(analysis["body_char_bins"]), 5)
        self.assertEqual(analysis["year_counts"], [(2024, 1), (2025, 1)])


if __name__ == "__main__":
    unittest.main()

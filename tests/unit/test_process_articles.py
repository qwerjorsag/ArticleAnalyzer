from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[2] / "onlyOne" / "processedarticles" / "process_articles.py"
SPEC = importlib.util.spec_from_file_location("process_articles", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class ProcessArticlesTests(unittest.TestCase):
    def test_process_articles_filters_types_and_removes_duplicate_urls(self) -> None:
        records = [
            {"id": "1", "type": "article", "web_url": "https://example.com/a", "headline": "This is a headline", "body_text": "This is a body with words"},
            {"id": "2", "type": "video", "web_url": "https://example.com/b", "headline": "B", "body_text": "B"},
            {"id": "3", "type": "article", "web_url": "https://example.com/a", "headline": "A duplicate", "body_text": "duplicate body"},
            {"id": "4", "type": "article", "web_url": "https://example.com/c", "headline": "Another headline", "body_text": "Another body text"},
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "articles.jsonl"
            output_dir = Path(temp_dir) / "processed"
            input_path.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")

            result = MODULE.process_articles_jsonl(input_path=input_path, output_dir=output_dir)

            self.assertEqual(result["records_kept"], 2)
            self.assertEqual(result["filtered_by_type"], 1)
            self.assertEqual(result["duplicate_urls_removed"], 1)
            payload = [json.loads(line) for line in (output_dir / "articles.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(payload[0]["headline"], "headline")
            self.assertEqual(payload[0]["body_text_processed"], "body words")
            self.assertNotIn("id", payload[0])
            self.assertNotIn("web_url", payload[0])
            self.assertNotIn("web_title", payload[0])
            self.assertNotIn("body_text", payload[0])
            self.assertNotIn("headline_original", payload[0])
            self.assertNotIn("trail_text_original", payload[0])
            self.assertNotIn("body_text_original", payload[0])
            self.assertNotIn("type", payload[0])
            self.assertNotIn("section_id", payload[0])
            self.assertNotIn("section_name", payload[0])
            self.assertNotIn("api_url", payload[0])
            self.assertNotIn("pillar_name", payload[0])
            self.assertNotIn("thumbnail", payload[0])


if __name__ == "__main__":
    unittest.main()

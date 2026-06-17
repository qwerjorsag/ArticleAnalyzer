from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import requests

from awtapm.ingestion.guardian import fetch_guardian_articles, resolve_guardian_api_key


class GuardianIngestionTests(unittest.TestCase):
    def test_resolve_guardian_api_key_prefers_explicit_value(self) -> None:
        with patch.dict(os.environ, {"GUARDIAN_API_KEY": "from-env"}, clear=False):
            self.assertEqual(resolve_guardian_api_key("from-arg"), "from-arg")

    def test_fetch_guardian_articles_saves_json_csv_and_metadata(self) -> None:
        first_response = Mock()
        first_response.raise_for_status.return_value = None
        first_response.json.return_value = {
            "response": {
                "status": "ok",
                "total": 2,
                "pages": 2,
                "results": [
                    {
                        "id": "world/2026/apr/28/story-one",
                        "type": "article",
                        "sectionId": "world",
                        "sectionName": "World news",
                        "webPublicationDate": "2026-04-28T09:00:00Z",
                        "webTitle": "Story One",
                        "webUrl": "https://www.theguardian.com/world/2026/apr/28/story-one",
                        "apiUrl": "https://content.guardianapis.com/world/2026/apr/28/story-one",
                        "pillarName": "News",
                        "fields": {
                            "headline": "Story One",
                            "trailText": "Lead one",
                            "bodyText": "Body one",
                            "byline": "Author One",
                            "thumbnail": "https://example.com/one.jpg",
                            "wordcount": "321",
                            "lastModified": "2026-04-28T09:10:00Z",
                        },
                    }
                ],
            }
        }
        second_response = Mock()
        second_response.raise_for_status.return_value = None
        second_response.json.return_value = {
            "response": {
                "status": "ok",
                "total": 2,
                "pages": 2,
                "results": [
                    {
                        "id": "world/2026/apr/28/story-two",
                        "type": "article",
                        "sectionId": "world",
                        "sectionName": "World news",
                        "webPublicationDate": "2026-04-28T08:00:00Z",
                        "webTitle": "Story Two",
                        "webUrl": "https://www.theguardian.com/world/2026/apr/28/story-two",
                        "apiUrl": "https://content.guardianapis.com/world/2026/apr/28/story-two",
                        "pillarName": "News",
                        "fields": {
                            "headline": "Story Two",
                            "trailText": "Lead two",
                            "bodyText": "Body two",
                            "byline": "Author Two",
                            "thumbnail": "https://example.com/two.jpg",
                            "wordcount": "654",
                            "lastModified": "2026-04-28T08:10:00Z",
                        },
                    }
                ],
            }
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("awtapm.ingestion.guardian.requests.Session.get", side_effect=[first_response, second_response]):
                result = fetch_guardian_articles(
                    output_dir=Path(temp_dir),
                    api_key="test-key",
                    section="world",
                    pages=0,
                    page_size=1,
                    request_delay_seconds=0,
                )

            self.assertEqual(result.records_saved, 2)
            self.assertEqual(result.pages_fetched, 2)
            self.assertTrue(result.completed)
            self.assertEqual(result.stopped_reason, "completed")
            payload = [json.loads(line) for line in result.json_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(payload[0]["headline"], "Story One")
            self.assertEqual(payload[1]["body_text"], "Body two")

            frame = pd.read_csv(result.csv_path)
            self.assertEqual(len(frame), 2)
            self.assertEqual(frame.loc[0, "section_id"], "world")

            metadata = json.loads(result.metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(metadata["section"], "world")
            self.assertEqual(metadata["records_saved"], 2)
            self.assertEqual(metadata["pages_requested"], None)
            self.assertEqual(metadata["last_completed_page"], 2)

    def test_fetch_guardian_articles_stops_gracefully_on_rate_limit(self) -> None:
        first_response = Mock()
        first_response.raise_for_status.return_value = None
        first_response.json.return_value = {
            "response": {
                "status": "ok",
                "total": 2,
                "pages": 2,
                "results": [
                    {
                        "id": "world/2026/apr/28/story-one",
                        "type": "article",
                        "sectionId": "world",
                        "sectionName": "World news",
                        "webPublicationDate": "2026-04-28T09:00:00Z",
                        "webTitle": "Story One",
                        "webUrl": "https://www.theguardian.com/world/2026/apr/28/story-one",
                        "apiUrl": "https://content.guardianapis.com/world/2026/apr/28/story-one",
                        "pillarName": "News",
                        "fields": {"headline": "Story One", "bodyText": "Body one"},
                    }
                ],
            }
        }
        second_response = Mock()
        rate_limit_response = requests.Response()
        rate_limit_response.status_code = 429
        second_response.raise_for_status.side_effect = requests.HTTPError(response=rate_limit_response)

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("awtapm.ingestion.guardian.requests.Session.get", side_effect=[first_response, second_response]):
                result = fetch_guardian_articles(
                    output_dir=Path(temp_dir),
                    api_key="test-key",
                    section="world",
                    pages=0,
                    page_size=1,
                    request_delay_seconds=0,
                )

            self.assertFalse(result.completed)
            self.assertEqual(result.stopped_reason, "rate_limited")
            self.assertEqual(result.records_saved, 1)
            metadata = json.loads(result.metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(metadata["stopped_reason"], "rate_limited")
            self.assertEqual(metadata["last_completed_page"], 1)

    def test_fetch_guardian_articles_serializes_missing_fields_as_null(self) -> None:
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "response": {
                "status": "ok",
                "total": 1,
                "pages": 1,
                "results": [
                    {
                        "id": "world/2026/apr/28/story-null",
                        "type": "article",
                        "sectionId": "world",
                        "sectionName": "World news",
                        "webPublicationDate": "2026-04-28T09:00:00Z",
                        "webTitle": None,
                        "webUrl": "https://www.theguardian.com/world/2026/apr/28/story-null",
                        "apiUrl": "https://content.guardianapis.com/world/2026/apr/28/story-null",
                        "pillarName": "News",
                        "fields": {
                            "headline": None,
                            "trailText": None,
                            "bodyText": None,
                            "byline": None,
                            "thumbnail": None,
                            "wordcount": None,
                            "lastModified": None,
                        },
                    }
                ],
            }
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("awtapm.ingestion.guardian.requests.Session.get", return_value=response):
                result = fetch_guardian_articles(
                    output_dir=Path(temp_dir),
                    api_key="test-key",
                    section="world",
                    pages=1,
                    page_size=1,
                    request_delay_seconds=0,
                )

            payload = [json.loads(line) for line in result.json_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertIsNone(payload[0]["headline"])
            self.assertIsNone(payload[0]["trail_text"])
            self.assertIsNone(payload[0]["body_text"])
            self.assertIsNone(payload[0]["wordcount"])
            self.assertEqual(result.records_saved, 1)


if __name__ == "__main__":
    unittest.main()

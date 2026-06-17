from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from awtapm.testing.only_one_pipeline import fetch_trump_archive


class OnlyOnePipelineTests(unittest.TestCase):
    @patch("awtapm.testing.only_one_pipeline.requests.get")
    def test_fetch_trump_archive_saves_json_csv_and_plain_text_content(self, mock_get) -> None:
        response = Mock()
        response.json.return_value = [
            {
                "id": "1",
                "created_at": "2026-04-27T20:06:30.200Z",
                "content": 'Hello <span class="mention">@world</span> &amp; friends',
                "url": "https://example.com/post/1",
                "media": ["https://example.com/image.jpg"],
                "replies_count": 5,
                "reblogs_count": 7,
                "favourites_count": 11,
            }
        ]
        response.raise_for_status.return_value = None
        mock_get.return_value = response

        with tempfile.TemporaryDirectory() as temp_dir:
            result = fetch_trump_archive(output_dir=Path(temp_dir), source_name="cnn")

            self.assertEqual(result.records_saved, 1)
            payload = json.loads(result.json_path.read_text(encoding="utf-8"))
            self.assertEqual(payload[0]["content_text"], "Hello @world & friends")
            self.assertEqual(payload[0]["media_count"], 1)

            frame = pd.read_csv(result.csv_path)
            self.assertEqual(frame.loc[0, "id"], 1)
            self.assertEqual(frame.loc[0, "is_repost"], False)

            metadata = json.loads(result.metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(metadata["source_name"], "cnn")
            self.assertEqual(metadata["records_saved"], 1)


if __name__ == "__main__":
    unittest.main()

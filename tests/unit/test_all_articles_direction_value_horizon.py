from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

import requests


SCRIPT_PATH = Path(__file__).resolve().parents[2] / "allArticlesDirectionValueHorizon" / "run_all_articles_direction_value_horizon.py"
SPEC = importlib.util.spec_from_file_location("run_all_articles_direction_value_horizon", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class AllArticlesDirectionValueHorizonTests(TestCase):
    def test_validate_ollama_url_rejects_placeholder(self) -> None:
        with self.assertRaises(MODULE.InvalidOllamaUrlError) as ctx:
            MODULE.validate_ollama_url("http://HOST:PORT")

        self.assertIn("placeholder", str(ctx.exception))

    def test_parse_ollama_response_text_falls_back_to_neutral_for_broken_output(self) -> None:
        payload = MODULE.parse_ollama_response_text(
            '{ "This is broken prose instead of JSON": -1e-1  more text without fields'
        )

        self.assertEqual(
            payload,
            {
                "direction_of_influence": 0,
                "value_of_influence": 0,
                "horizon_months": 0,
            },
        )

    def test_infer_relevance_hints_detects_oil_related_topics(self) -> None:
        hints = MODULE.infer_relevance_hints(
            headline="Oil prices rise after Iran sanctions",
            trail_text="Shipping lanes and refinery output are in focus",
            body_text="The market is watching OPEC production cuts.",
        )

        self.assertIn("energy", hints)
        self.assertIn("geopolitics", hints)
        self.assertIn("supply", hints)

    def test_call_ollama_returns_neutral_when_connection_fails(self) -> None:
        with patch.object(MODULE.requests, "post", side_effect=requests.exceptions.ConnectionError("refused")):
            payload = MODULE.call_ollama(
                ollama_url="http://127.0.0.1:11434",
                model_name="llama3.1:8b",
                prompt="test prompt",
                timeout_seconds=1,
            )

        self.assertEqual(
            payload,
            {
                "direction_of_influence": 0,
                "value_of_influence": 0,
                "horizon_months": 0,
            },
        )

    def test_build_prompt_includes_relevance_hints(self) -> None:
        prompt = MODULE.build_prompt(
            headline="Oil prices rise after Iran sanctions",
            trail_text="Shipping lanes and refinery output are in focus",
            body_text="The market is watching OPEC production cuts.",
            publication_date="2026-04-27T21:00:30Z",
            article_type="article",
            relevance_hints=["energy", "geopolitics"],
            force_non_neutral=True,
        )

        self.assertIn("Relevance hints: energy, geopolitics", prompt)
        self.assertIn("Do not default to all zeros", prompt)

    def test_call_ollama_sends_schema_format(self) -> None:
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "response": '{"direction_of_influence": 0, "value_of_influence": 0, "horizon_months": 0}'
        }

        with patch.object(MODULE.requests, "post", return_value=response) as post:
            MODULE.call_ollama(
                ollama_url="http://127.0.0.1:11434",
                model_name="llama3.1:8b",
                prompt="test prompt",
                timeout_seconds=1,
            )

        _, kwargs = post.call_args
        self.assertIn("format", kwargs["json"])
        self.assertIsInstance(kwargs["json"]["format"], dict)
        self.assertEqual(kwargs["json"]["format"]["properties"]["direction_of_influence"]["enum"], [-1, 0, 1])

    def test_call_ollama_retries_relevant_neutral_output_when_used_in_score_prompt(self) -> None:
        first = Mock()
        first.raise_for_status.return_value = None
        first.json.return_value = {
            "response": '{"direction_of_influence": 0, "value_of_influence": 0, "horizon_months": 0}'
        }
        second = Mock()
        second.raise_for_status.return_value = None
        second.json.return_value = {
            "response": '{"direction_of_influence": 1, "value_of_influence": 3, "horizon_months": 6}'
        }

        with patch.object(MODULE.requests, "post", side_effect=[first, second]) as post:
            relevance_hints = ["energy"]
            initial = MODULE.call_ollama(
                ollama_url="http://127.0.0.1:11434",
                model_name="llama3.1:8b",
                prompt=MODULE.build_prompt(
                    headline="Oil prices rise after Iran sanctions",
                    trail_text="Shipping lanes and refinery output are in focus",
                    body_text="The market is watching OPEC production cuts.",
                    publication_date="2026-04-27T21:00:30Z",
                    article_type="article",
                    relevance_hints=relevance_hints,
                ),
                timeout_seconds=1,
            )
            if initial == MODULE._neutral_payload():
                retry = MODULE.call_ollama(
                    ollama_url="http://127.0.0.1:11434",
                    model_name="llama3.1:8b",
                    prompt=MODULE.build_prompt(
                        headline="Oil prices rise after Iran sanctions",
                        trail_text="Shipping lanes and refinery output are in focus",
                        body_text="The market is watching OPEC production cuts.",
                        publication_date="2026-04-27T21:00:30Z",
                        article_type="article",
                        relevance_hints=relevance_hints,
                        force_non_neutral=True,
                    ),
                    timeout_seconds=1,
                )
            else:
                retry = initial

        self.assertEqual(retry["direction_of_influence"], 1)
        self.assertEqual(post.call_count, 2)

    def test_call_ollama_accepts_broken_json_response_and_falls_back_to_neutral(self) -> None:
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "response": '{ "This is broken prose instead of JSON": -1e-1  more text without fields'
        }

        with patch.object(MODULE.requests, "post", return_value=response):
            payload = MODULE.call_ollama(
                ollama_url="http://127.0.0.1:11434",
                model_name="llama3.1:8b",
                prompt="test prompt",
                timeout_seconds=1,
            )

        self.assertEqual(
            payload,
            {
                "direction_of_influence": 0,
                "value_of_influence": 0,
                "horizon_months": 0,
            },
        )

    def test_main_continues_when_ollama_is_unavailable(self) -> None:
        args = Mock(
            input_path="input.jsonl",
            output_dir="out",
            ollama_url="http://127.0.0.1:11434",
            ollama_model="llama3.1:8b",
            resume=True,
            max_articles=0,
            log_every=50,
            timeout_seconds=1,
            allow_excluded_types=False,
        )

        with patch.object(MODULE, "parse_args", return_value=args), patch.object(MODULE, "build_logger") as build_logger, patch.object(
            MODULE,
            "score_articles",
            return_value={
                "scored_records": 0,
                "llm_calls": 0,
                "score_path": "out",
            },
        ):
            logger = Mock()
            build_logger.return_value = logger

            MODULE.main()

        logger.error.assert_not_called()

    def test_main_exits_with_invalid_url_placeholder(self) -> None:
        args = Mock(
            input_path="input.jsonl",
            output_dir="out",
            ollama_url="http://HOST:PORT",
            ollama_model="llama3.1:8b",
            resume=True,
            max_articles=0,
            log_every=50,
            timeout_seconds=1,
            allow_excluded_types=False,
        )

        with patch.object(MODULE, "parse_args", return_value=args), patch.object(MODULE, "build_logger") as build_logger:
            logger = Mock()
            build_logger.return_value = logger

            with self.assertRaises(SystemExit) as ctx:
                MODULE.main()

        self.assertEqual(ctx.exception.code, 2)
        logger.error.assert_called_once()
        log_args, _ = logger.error.call_args
        self.assertEqual(log_args[0], "%s")
        self.assertIsInstance(log_args[1], MODULE.InvalidOllamaUrlError)

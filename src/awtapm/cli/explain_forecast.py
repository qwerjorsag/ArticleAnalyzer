from __future__ import annotations

import argparse
import json
from pathlib import Path

from awtapm.llm.explanations import ForecastExplainer
from awtapm.llm.local_llama import LocalLlamaClient, LocalLlamaConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Explain a benchmark result using a local Llama model served through Ollama."
    )
    parser.add_argument("--benchmark-json", required=True, help="Path to the benchmark.json file.")
    parser.add_argument("--article-file", default=None, help="Optional text file with relevant article content.")
    parser.add_argument("--model", default="llama3.1:8b", help="Local Ollama model name.")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434", help="Base URL of the local Ollama server.")
    parser.add_argument("--output-file", default=None, help="Optional path where the explanation should be saved.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = json.loads(Path(args.benchmark_json).read_text(encoding="utf-8"))
    article_context = None
    if args.article_file:
        article_context = Path(args.article_file).read_text(encoding="utf-8")

    client = LocalLlamaClient(
        LocalLlamaConfig(model=args.model, base_url=args.ollama_url),
    )
    explainer = ForecastExplainer(client=client)
    explanation = explainer.explain_payload(payload=payload, article_context=article_context)
    print(explanation)

    if args.output_file:
        Path(args.output_file).write_text(explanation, encoding="utf-8")


if __name__ == "__main__":
    main()

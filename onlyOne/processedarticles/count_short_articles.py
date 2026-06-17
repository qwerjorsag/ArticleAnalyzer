from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "onlyOne" / "processedarticles" / "articles.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Count processed articles with fewer than a given number of words.")
    parser.add_argument(
        "--input-path",
        default=str(DEFAULT_INPUT_PATH),
        help="Path to processed JSONL file. Default: onlyOne/processedarticles/articles.jsonl",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=50,
        help="Strict upper bound for word count. Default: 50",
    )
    return parser.parse_args()


def count_words(text: str) -> int:
    return len(re.findall(r"\S+", text))


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_path)
    if not input_path.exists():
        raise SystemExit(f"Input file does not exist: {input_path}")
    if args.threshold < 0:
        raise SystemExit("threshold must be non-negative")

    total_articles = 0
    short_articles = 0

    with input_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                article = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"Invalid JSON on line {line_number}: {exc}") from exc

            total_articles += 1
            body_text = str(article.get("body_text_processed") or "")
            if count_words(body_text) < args.threshold:
                short_articles += 1

    ratio = (short_articles / total_articles) if total_articles else 0.0
    print(f"input_path={input_path.resolve()}")
    print(f"threshold={args.threshold}")
    print(f"total_articles={total_articles}")
    print(f"articles_below_threshold={short_articles}")
    print(f"share_below_threshold={ratio:.6f}")


if __name__ == "__main__":
    main()

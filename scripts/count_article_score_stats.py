from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCORES_PATH = PROJECT_ROOT / "allArticlesDirectionValueHorizon" / "article_direction_value_horizon_scores.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Print zero vs non-zero statistics for article_direction_value_horizon_scores.jsonl."
    )
    parser.add_argument(
        "--scores-path",
        default=str(DEFAULT_SCORES_PATH),
        help="Path to the JSONL scores file.",
    )
    parser.add_argument(
        "--show-top-combinations",
        action="store_true",
        help="Also print the most common score combinations.",
    )
    return parser.parse_args()


def load_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                records.append(record)
    return records


def main() -> None:
    args = parse_args()
    scores_path = Path(args.scores_path)

    if not scores_path.exists():
        raise FileNotFoundError(f"Scores file does not exist: {scores_path}")

    records = load_records(scores_path)

    zero_count = 0
    non_zero_count = 0
    for record in records:
        direction = int(record.get("direction_of_influence", 0))
        value = int(record.get("value_of_influence", 0))
        horizon = int(record.get("horizon_months", 0))
        if (direction, value, horizon) == (0, 0, 0):
            zero_count += 1
        else:
            non_zero_count += 1

    total = zero_count + non_zero_count
    zero_pct = (zero_count / total * 100) if total else 0.0
    non_zero_pct = (non_zero_count / total * 100) if total else 0.0

    print(f"scores_path: {scores_path}")
    print(f"total_records: {total}")
    print(f"zero_records: {zero_count} ({zero_pct:.2f}%)")
    print(f"non_zero_records: {non_zero_count} ({non_zero_pct:.2f}%)")

    if args.show_top_combinations:
        combo_counts: Counter[tuple[int, int, int]] = Counter()
        for record in records:
            combo = (
                int(record.get("direction_of_influence", 0)),
                int(record.get("value_of_influence", 0)),
                int(record.get("horizon_months", 0)),
            )
            combo_counts[combo] += 1

        print("top_combinations:")
        for combo, count in combo_counts.most_common(10):
            print(f"  {combo}: {count}")


if __name__ == "__main__":
    main()

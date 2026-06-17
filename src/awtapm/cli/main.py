from __future__ import annotations

import sys


HELP_TEXT = """AWTAPM command runner

Usage:
  python main.py download [args...]
  python main.py benchmark [args...]
  python main.py explain [args...]
  python main.py full [args...]
  python main.py help

Commands:
  download   Download one or more FRED series
  benchmark  Run forecasting benchmarks on downloaded CSV files
  explain    Explain a benchmark result with local Llama via Ollama
  full       Download all configured FRED series and run the full benchmark pipeline

Examples:
  python main.py download --use-default-list --output-dir data\\raw\\time_series\\fred
  python main.py benchmark --series-id POILBREUSDM --series-dir data\\raw\\time_series\\fred --output-dir data\\artifacts\\benchmarks
  python main.py benchmark --series-id brent_crude --series-dir data\\raw\\time_series\\fred --output-dir data\\artifacts\\benchmarks --slow-model-for brent_crude
  python main.py benchmark --series-id brent_crude --series-dir data\\raw\\time_series\\fred --output-dir data\\artifacts\\benchmarks --no-deep
  python main.py benchmark --series-id brent_crude --series-dir data\\raw\\time_series\\fred --output-dir data\\artifacts\\benchmarks --run-name brent_20260427
  python main.py explain --benchmark-json data\\artifacts\\benchmarks\\POILBREUSDM\\benchmark.json --model llama3.1:8b
  python main.py full --output-dir data\\raw\\time_series\\fred --benchmark-dir data\\artifacts\\benchmarks_all
"""


def main() -> None:
    if len(sys.argv) <= 1 or sys.argv[1] in {"help", "--help", "-h"}:
        print(HELP_TEXT)
        return

    command = sys.argv[1]
    remaining_args = sys.argv[2:]

    if command == "download":
        from awtapm.ingestion.fred import main as target
    elif command == "benchmark":
        from awtapm.cli.run_benchmark import main as target
    elif command == "explain":
        from awtapm.cli.explain_forecast import main as target
    elif command == "full":
        from awtapm.cli.run_full_pipeline import main as target
    else:
        print(f"Unknown command: {command}\n")
        print(HELP_TEXT)
        raise SystemExit(2)

    sys.argv = [f"{sys.argv[0]} {command}", *remaining_args]
    target()


if __name__ == "__main__":
    main()

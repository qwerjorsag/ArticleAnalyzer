from __future__ import annotations

import json
from dataclasses import dataclass

from awtapm.forecasting.benchmark import BenchmarkResult, EvaluationResult, FutureForecast
from awtapm.llm.local_llama import LocalLlamaClient


def _top_models(results: list[EvaluationResult], limit: int = 5) -> list[EvaluationResult]:
    successful = [result for result in results if result.status == "ok"]
    successful.sort(key=lambda item: item.composite_rank or 9999.0)
    return successful[:limit]


def _top_payload_results(results: list[dict], limit: int = 5) -> list[dict]:
    successful = [result for result in results if result.get("status") == "ok"]
    successful.sort(
        key=lambda item: (
            item.get("composite_rank") if item.get("composite_rank") is not None else 9999.0,
            item.get("metrics", {}).get("smape", 9999.0),
        )
    )
    return successful[:limit]


def _winner_summary(results: list[dict]) -> dict:
    ranked = _top_payload_results(results, limit=1)
    return ranked[0] if ranked else {}


def _future_forecasts_block(future_forecasts: list[FutureForecast]) -> str:
    blocks = []
    for forecast in future_forecasts:
        preview = list(zip(forecast.forecast_index[:5], forecast.values[:5], strict=False))
        blocks.append(
            json.dumps(
                {
                    "mode": forecast.mode,
                    "model_name": forecast.model_name,
                    "preview": preview,
                    "forecast_length": len(forecast.values),
                },
                indent=2,
            )
        )
    return "\n".join(blocks)


@dataclass(slots=True)
class ForecastExplainer:
    client: LocalLlamaClient

    def explain_benchmark(self, benchmark: BenchmarkResult, article_context: str | None = None) -> str:
        prompt = self._build_prompt(benchmark=benchmark, article_context=article_context)
        return self.client.generate(prompt=prompt, system_prompt=_SYSTEM_PROMPT)

    def explain_payload(self, payload: dict, article_context: str | None = None) -> str:
        prompt = self._build_prompt_from_payload(payload=payload, article_context=article_context)
        return self.client.generate(prompt=prompt, system_prompt=_SYSTEM_PROMPT)

    def _build_prompt(self, benchmark: BenchmarkResult, article_context: str | None = None) -> str:
        return self._build_prompt_from_payload(benchmark.to_dict(), article_context=article_context)

    def _build_prompt_from_payload(self, payload: dict, article_context: str | None = None) -> str:
        top_direct = _top_payload_results(payload["direct_results"])
        top_rolling = _top_payload_results(payload["rolling_results"])
        direct_block = json.dumps(top_direct, indent=2)
        rolling_block = json.dumps(top_rolling, indent=2)
        direct_winner = json.dumps(_winner_summary(payload["direct_results"]), indent=2)
        rolling_winner = json.dumps(_winner_summary(payload["rolling_results"]), indent=2)
        future_block = _future_forecasts_block(
            [
                FutureForecast(
                    mode=item["mode"],
                    model_name=item["model_name"],
                    values=item["values"],
                    forecast_index=item["forecast_index"],
                )
                for item in payload["future_forecasts"]
            ]
        )
        article_text = article_context or "No article context was provided."
        return (
            f"Series ID: {payload['series_id']}\n"
            f"Frequency: {payload['frequency']}\n"
            f"Horizon: {payload['horizon']}\n"
            f"Rolling step: {payload['rolling_step']}\n"
            f"Primary metric: {payload['primary_metric']}\n\n"
            "Mode definitions:\n"
            "- whole_year = fit once on the training history and predict the full next-year horizon in one shot.\n"
            "- periodic_year = re-fit over the next-year horizon in smaller rolling blocks and update after each block.\n\n"
            f"Best whole_year row:\n{direct_winner}\n\n"
            f"Best periodic_year row:\n{rolling_winner}\n\n"
            f"Top direct benchmark rows:\n{direct_block}\n\n"
            f"Top rolling benchmark rows:\n{rolling_block}\n\n"
            f"Future forecast previews:\n{future_block}\n\n"
            f"Article context:\n{article_text}\n\n"
            "Write a concise analyst-style explanation in Czech. "
            "Explain which model family won, how the whole_year forecast differs from periodic_year, "
            "and where uncertainty is high only if that conclusion is directly supported by the benchmark rows or forecast preview. "
            "Do not invent unsupported seasonality claims. "
            "If article context is present, describe how it could shift the forecast direction, horizon, and magnitude."
        )


@dataclass(slots=True)
class ArticleImpactAnalyzer:
    client: LocalLlamaClient

    def analyze(self, article_text: str, commodity: str) -> dict:
        prompt = (
            f"Commodity: {commodity}\n\n"
            f"Article:\n{article_text}\n\n"
            "Return strict JSON with keys event_type, summary, confidence, impacts. "
            "Each impact item must contain commodity, direction, magnitude, horizon, score, reasoning."
        )
        raw = self.client.generate(prompt=prompt, system_prompt=_IMPACT_SYSTEM_PROMPT, json_mode=True)
        return json.loads(raw)


_SYSTEM_PROMPT = (
    "You are a quantitative commodity analyst. Focus on forecast quality, uncertainty, model selection, "
    "and event-driven interpretation. Keep the answer factual and concise."
)

_IMPACT_SYSTEM_PROMPT = (
    "You extract commodity-moving events from market news. Reply only with valid JSON."
)

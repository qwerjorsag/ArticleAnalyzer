from __future__ import annotations

from dataclasses import dataclass

import requests


@dataclass(slots=True)
class LocalLlamaConfig:
    model: str = "llama3.1:8b"
    base_url: str = "http://127.0.0.1:11434"
    timeout_seconds: int = 180
    temperature: float = 0.2


class LocalLlamaClient:
    def __init__(self, config: LocalLlamaConfig | None = None) -> None:
        self.config = config or LocalLlamaConfig()

    def generate(self, prompt: str, system_prompt: str | None = None, json_mode: bool = False) -> str:
        payload = {
            "model": self.config.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": self.config.temperature},
        }
        if system_prompt:
            payload["system"] = system_prompt
        if json_mode:
            payload["format"] = "json"

        response = requests.post(
            f"{self.config.base_url}/api/generate",
            json=payload,
            timeout=self.config.timeout_seconds,
        )
        response.raise_for_status()
        body = response.json()
        return str(body.get("response", "")).strip()

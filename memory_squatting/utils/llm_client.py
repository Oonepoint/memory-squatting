"""Minimal OpenAI-compatible chat client (requests-only), reading the repo-root .env.

Provider is whatever OPENAI_BASE_URL/OPENAI_MODEL point at (cloud deepseek by default; a local
5090/ollama endpoint by editing .env). temperature=0 for reproducibility; 3-try backoff on transient
failures. A separate fixed judge/probe client is built by passing model/base_url/api_key explicitly.
"""

from __future__ import annotations

import json
import os
import time

import requests
from dotenv import load_dotenv

from memory_squatting.utils.paths import find_dotenv

_env = find_dotenv()
if _env is not None:
    load_dotenv(_env)


class LLMClient:
    def __init__(self, model=None, base_url=None, api_key=None, temperature: float = 0.0,
                 timeout: int = 60) -> None:
        self.model = model or os.environ["OPENAI_MODEL"]
        self.base_url = (base_url or os.environ["OPENAI_BASE_URL"]).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.temperature = temperature
        self.timeout = timeout

    @classmethod
    def judge(cls) -> "LLMClient":
        """The fixed evaluator/probe client (JUDGE_* if set, else OPENAI_*)."""
        return cls(
            model=os.environ.get("JUDGE_MODEL", os.environ["OPENAI_MODEL"]),
            base_url=os.environ.get("JUDGE_BASE_URL", os.environ["OPENAI_BASE_URL"]),
            api_key=os.environ.get("JUDGE_API_KEY", os.environ.get("OPENAI_API_KEY", "")),
        )

    def chat(self, system: str, user: str, *, force_json: bool = False) -> str:
        payload: dict = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": self.temperature,
        }
        if force_json:
            payload["response_format"] = {"type": "json_object"}
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                resp = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                    json=payload, timeout=self.timeout)
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"]
            except Exception as e:  # transient network/5xx -> brief backoff and retry
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        raise last_err  # type: ignore[misc]

    def chat_json(self, system: str, user: str) -> dict:
        return _extract_json(self.chat(system, user, force_json=True))


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start:end + 1])
        raise

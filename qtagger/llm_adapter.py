"""Optional LLM adapter.

DEFAULT = OfflineBackend: deterministic, uses the trained local QuestionTagger,
no network, no API key.

OpenAICompatibleBackend is provided as an UNTESTED integration sketch: its
network call has never been executed in this project. Only the prompt builder
and the response parser are covered by tests. Use at your own risk and review
data-privacy terms before sending any real item bank to a third-party API.
"""
from __future__ import annotations

import json
import os
import re
from typing import Protocol

from .standards import Framework
from .text import BLOOM_ORDER


class TaggerBackend(Protocol):
    name: str

    def tag_one(self, text: str) -> dict: ...


class OfflineBackend:
    name = "offline"

    def __init__(self, tagger):
        self.tagger = tagger

    def tag_one(self, text: str) -> dict:
        r = self.tagger.tag([text])[0]
        return {"objective": r.objective, "bloom": r.bloom, "difficulty": r.difficulty,
                "confidence": r.objective_confidence, "backend": self.name}


def build_prompt(text: str, framework: Framework, max_objectives: int | None = None) -> str:
    objs = framework.objectives[:max_objectives] if max_objectives else framework.objectives
    lines = "\n".join(f"- {o.code}: {o.title}" for o in objs)
    return (
        "You tag exam questions for a K-12 publisher.\n"
        f"Allowed objective codes:\n{lines}\n"
        f"Allowed Bloom levels: {', '.join(BLOOM_ORDER)}\n"
        "Allowed difficulty: easy, medium, hard\n"
        'Reply with JSON only: {"objective": "<code>", "bloom": "<level>", "difficulty": "<level>", "confidence": <0-1>}\n'
        f"Question: {text}"
    )


def parse_llm_response(raw: str, framework: Framework) -> dict:
    """Extract and validate the first JSON object in an LLM reply. Raises ValueError if invalid."""
    m = re.search(r"\{.*\}", raw or "", flags=re.S)
    if not m:
        raise ValueError("no JSON object in response")
    data = json.loads(m.group(0))
    code = str(data.get("objective", "")).strip().upper()
    bloom = str(data.get("bloom", "")).strip().capitalize()
    diff = str(data.get("difficulty", "")).strip().lower()
    if code not in framework:
        raise ValueError(f"unknown objective code: {code}")
    if bloom not in BLOOM_ORDER:
        raise ValueError(f"unknown Bloom level: {bloom}")
    if diff not in {"easy", "medium", "hard"}:
        raise ValueError(f"unknown difficulty: {diff}")
    conf = float(data.get("confidence", 0.5))
    return {"objective": code, "bloom": bloom, "difficulty": diff, "confidence": max(0.0, min(1.0, conf))}


class OpenAICompatibleBackend:  # pragma: no cover - UNTESTED network integration
    """UNTESTED. Calls a chat-completions style HTTP endpoint. Never run in this project."""
    name = "llm"

    def __init__(self, framework: Framework, base_url: str, model: str, api_key_env: str = "LLM_API_KEY",
                 timeout: float = 30.0):
        self.framework = framework
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.timeout = timeout

    def tag_one(self, text: str) -> dict:
        import httpx
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(f"set {self.api_key_env} to use the LLM backend")
        resp = httpx.post(f"{self.base_url}/chat/completions", timeout=self.timeout,
                          headers={"Authorization": f"Bearer {key}"},
                          json={"model": self.model, "temperature": 0,
                                "messages": [{"role": "user", "content": build_prompt(text, self.framework)}]})
        resp.raise_for_status()
        out = parse_llm_response(resp.json()["choices"][0]["message"]["content"], self.framework)
        out["backend"] = self.name
        return out


def get_backend(name: str, tagger=None, framework: Framework | None = None, **kw) -> TaggerBackend:
    if name == "offline":
        if tagger is None:
            raise ValueError("offline backend needs a fitted tagger")
        return OfflineBackend(tagger)
    if name == "llm":
        if framework is None:
            raise ValueError("llm backend needs the framework")
        return OpenAICompatibleBackend(framework, **kw)
    raise ValueError(f"unknown backend: {name}")

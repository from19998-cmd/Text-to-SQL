"""Unified OpenAI-compatible LLM client (supports SiliconFlow, DeepSeek, OpenAI, and local llama-server)."""

from __future__ import annotations

import json
import os
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def resolve_api_key(explicit_key: str | None = None) -> str | None:
    if explicit_key:
        return explicit_key
    for env_name in ("SILICONFLOW_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY", "LLM_API_KEY"):
        val = os.environ.get(env_name)
        if val:
            return val.strip()
    return None


def chat_completion(
    endpoint: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 600,
    api_key: str | None = None,
    seed: int = 42,
    retries: int = 2,
) -> dict[str, Any]:
    """Send a chat completion request with automatic retry on transient network/rate errors."""
    key = None if endpoint.startswith("http://127.0.0.1:") else resolve_api_key(api_key)
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": False,
    }
    if "siliconflow" in endpoint.lower() and "qwen3" in model.lower():
        payload["enable_thinking"] = False

    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"

    body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None

    for attempt in range(retries + 1):
        try:
            req = Request(endpoint, data=body, headers=headers)
            with urlopen(req, timeout=180) as resp:
                data = json.load(resp)
            choice = data["choices"][0]
            return {
                "content": (choice["message"].get("content") or "").strip(),
                "finish_reason": choice.get("finish_reason"),
                "usage": data.get("usage", {}),
            }
        except (HTTPError, URLError, TimeoutError) as exc:
            last_err = exc
            if isinstance(exc, HTTPError) and exc.code in (400, 401, 403, 404):
                raise
            if attempt < retries:
                time.sleep(2.0 * (attempt + 1))

    raise RuntimeError(f"LLM request failed after {retries + 1} attempts: {last_err}")

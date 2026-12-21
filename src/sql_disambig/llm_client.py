"""Unified OpenAI-compatible LLM client (supports SiliconFlow, DeepSeek, OpenAI, and local llama-server)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import os
import threading
import time
from http.client import IncompleteRead, RemoteDisconnected
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

SJTU_ENDPOINT = "https://models.sjtu.edu.cn/api/v1/chat/completions"
_gate = threading.Lock()
_checkpoint = threading.local()


def set_request_directory(path: Path):
    """Isolate successful calls by run and question, including seed in the key."""
    _checkpoint.path = path



_next_request = 0.0


def _pace_sjtu() -> None:
    """Share the gateway's ten-request budget across all experiment workers."""
    global _next_request
    with _gate:
        time.sleep(max(0, _next_request - time.monotonic()))
        _next_request = time.monotonic() + 6.2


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
    sjtu = endpoint == SJTU_ENDPOINT
    if sjtu:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload["max_tokens"] = 4096
        if retries:
            retries = max(retries, 6)

    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"

    body = json.dumps(payload).encode("utf-8")
    directory = getattr(_checkpoint, "path", None)
    cache = None
    if sjtu and directory:
        directory.mkdir(exist_ok=True, parents=True)
        cache = directory / (hashlib.sha256(body).hexdigest() + ".json")
        if cache.exists():
            return json.loads(cache.read_bytes())
    last_err: Exception | None = None

    for attempt in range(retries + 1):
        try:
            if sjtu:
                _pace_sjtu()
            req = Request(endpoint, data=body, headers=headers)
            with urlopen(req, timeout=600 if sjtu else 180) as resp:
                data = json.load(resp)
            choice = data["choices"][0]
            result = {
                "content": (choice["message"].get("content") or "").strip(),
                "finish_reason": choice.get("finish_reason"),
                "usage": data.get("usage", {}),
            }
            if cache:
                temp = cache.with_suffix(".tmp")
                temp.write_text(json.dumps(result), encoding="utf-8")
                temp.replace(cache)
            return result
        except (HTTPError, URLError, TimeoutError, RemoteDisconnected, IncompleteRead, ConnectionResetError) as exc:
            if not sjtu and not isinstance(exc, (HTTPError, URLError, TimeoutError)):
                raise
            last_err = exc
            if sjtu:
                print(f"SJTU attempt {attempt+1}: {type(exc).__name__} {getattr(exc, 'code', '')}", flush=True)
            if isinstance(exc, HTTPError) and exc.code in (400, 401, 403, 404):
                raise
            if attempt < retries:
                if sjtu and isinstance(exc, HTTPError) and exc.code == 429:
                    delay = exc.headers.get("Retry-After", "")
                    time.sleep(int(delay) if delay.isdigit() else 60)
                    continue
                time.sleep(2.0 * (attempt + 1))

    raise RuntimeError(f"LLM request failed after {retries + 1} attempts: {last_err}")

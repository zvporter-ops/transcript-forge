"""Endpoint resolution and OpenAI-compatible chat calls. Standard library only.

Two things this module exists to get right, because both are silent failures:

1. Thinking-mode control belongs at the TOP LEVEL of the request body as
   ``chat_template_kwargs``. Nesting it inside ``extra_body`` is accepted by the
   HTTP layer and then ignored by the vLLM OpenAI server, so a reasoning model
   keeps thinking, burns the whole output budget, and returns ``content: null``
   with ``finish_reason: "length"``. Nothing errors; you just get nothing.
2. ``max_tokens`` on a reasoning model must cover thinking *and* the answer.
   Budgets in the 4k-8k range produce truncated or empty content on models that
   emit a long internal trace first. The default here is deliberately large.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_MAX_TOKENS = 16000
DEFAULT_TIMEOUT = 900


class EndpointError(RuntimeError):
    """The endpoint is not configured or not reachable."""


class ModelError(RuntimeError):
    """The endpoint answered but returned no usable model or content."""


def load_env(path=None):
    """Read KEY=value pairs from a dotenv file. Missing file is not an error."""
    if path is None:
        home = os.environ.get("HERMES_HOME") or os.path.join(Path.home(), ".hermes")
        path = os.path.join(home, ".env")
    values = {}
    try:
        with open(path, encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip('"').strip("'")
    except OSError:
        pass
    return values


def resolve_endpoint(cli_base=None, env=None):
    env = load_env() if env is None else env
    base = cli_base or os.environ.get("SPARK_VLLM_BASE_URL") or env.get("SPARK_VLLM_BASE_URL")
    if not base:
        raise EndpointError(
            "No endpoint configured. Set SPARK_VLLM_BASE_URL or pass --base-url "
            "(for example http://localhost:8000/v1)."
        )
    return base.rstrip("/")


def resolve_key(env=None):
    env = load_env() if env is None else env
    return os.environ.get("SPARK_VLLM_API_KEY") or env.get("SPARK_VLLM_API_KEY") or ""


def _auth_headers(key):
    return {"Authorization": "Bearer " + key} if key else {}


def discover_model(base, key, timeout=30):
    """Return the first served model id. vLLM serves short ids, not HF repo paths."""
    request = urllib.request.Request(base + "/models", headers=_auth_headers(key))
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as exc:
        raise EndpointError(f"{base}/models returned HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise EndpointError(f"{base}/models unreachable: {exc.reason}") from exc
    ids = [item.get("id") for item in payload.get("data", []) if item.get("id")]
    if not ids:
        raise ModelError(f"{base} served no models")
    return ids[0]


def chat(base, key, model, system, user, max_tokens=DEFAULT_MAX_TOKENS,
         temperature=0.1, timeout=DEFAULT_TIMEOUT):
    """One chat completion. Returns (content, metadata)."""
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        # Top level, NOT inside extra_body. See the module docstring.
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        base + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", **_auth_headers(key)},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:500]
        raise ModelError(f"HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise EndpointError(f"{base}/chat/completions unreachable: {exc.reason}") from exc

    choice = (payload.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content = message.get("content") or ""
    metadata = {
        "finish_reason": choice.get("finish_reason"),
        "usage": payload.get("usage", {}),
        "model": payload.get("model", model),
    }
    return content, metadata

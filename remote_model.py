"""Remote model adapter — call an OpenAI-compatible chat-completions endpoint.

Implements the AgroBot model contract ``generate(system_prompt, messages) -> str``
by POSTing to a GPU inference server that speaks the OpenAI chat API: vLLM
(``vllm serve``), Modal, Hugging Face Inference Endpoints, Together, etc.

This is what lets the FastAPI backend run on a cheap CPU host (e.g. Render) while
the fine-tuned model runs on a GPU elsewhere (Recipe 1 in
RUN_WITH_FINETUNED_MODEL.md). The guardian, product lookup and post-checks still
run locally; only token generation is delegated.

Dependency-free (stdlib ``urllib``). Configured entirely via env vars — see
:func:`build_remote_model_from_env`.
"""
from __future__ import annotations

import json
import os
import ssl
import urllib.error
import urllib.request

# Build an SSL context with a real CA bundle. On macOS python.org builds the
# default verify path is often empty (cafile=None), which breaks HTTPS verify;
# certifi ships a bundle that fixes it on Mac, Render, and Colab alike.
try:
    import certifi

    _SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except Exception:  # pragma: no cover - certifi missing -> system defaults
    _SSL_CTX = ssl.create_default_context()


def _resolve_chat_url(url: str) -> str:
    """Accept a full chat URL, a ``/v1`` base, or a bare host and normalise it."""
    url = url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return url + "/chat/completions"
    return url + "/v1/chat/completions"


class RemoteChatModel:
    """OpenAI-compatible chat-completions client matching the model contract."""

    def __init__(self, url, model, api_key=None, timeout=120.0,
                 max_tokens=512, temperature=0.7):
        self.url = _resolve_chat_url(url)
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.temperature = temperature

    def generate(self, system_prompt: str, messages: list[dict]) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system_prompt}]
            + [{"role": m["role"], "content": m["content"]} for m in messages],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": False,
        }
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(self.url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout, context=_SSL_CTX) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "ignore")[:300]
            raise RuntimeError(f"remote model HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"remote model unreachable: {exc.reason}") from exc
        except (TimeoutError, OSError) as exc:
            raise RuntimeError(f"remote model request failed: {exc}") from exc

        try:
            return body["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                f"unexpected remote response shape: {str(body)[:300]}"
            ) from exc


def build_remote_model_from_env():
    """Return ``(model, detail)`` if ``AGROBOT_REMOTE_URL`` is set, else ``(None, "")``.

    Env:
        AGROBOT_REMOTE_URL       chat URL / ``/v1`` base / host of the GPU endpoint
        AGROBOT_REMOTE_MODEL     model name the endpoint expects (vLLM: the served name)
        AGROBOT_REMOTE_API_KEY   optional bearer token
        AGROBOT_REMOTE_TIMEOUT   seconds (default 120)
        AGROBOT_MAX_TOKENS       default 512
        AGROBOT_TEMPERATURE      default 0.7
    """
    url = os.getenv("AGROBOT_REMOTE_URL", "").strip()
    if not url:
        return None, ""

    model_name = os.getenv("AGROBOT_REMOTE_MODEL", "").strip() or "default"
    api_key = os.getenv("AGROBOT_REMOTE_API_KEY", "").strip() or None
    timeout = float(os.getenv("AGROBOT_REMOTE_TIMEOUT", "120"))
    max_tokens = int(os.getenv("AGROBOT_MAX_TOKENS", "512"))
    temperature = float(os.getenv("AGROBOT_TEMPERATURE", "0.7"))

    model = RemoteChatModel(
        url, model_name, api_key=api_key, timeout=timeout,
        max_tokens=max_tokens, temperature=temperature,
    )
    detail = (
        f"remote GPU endpoint: {model.url} "
        f"(model={model_name}, api_key={'set' if api_key else 'none'})"
    )
    return model, detail

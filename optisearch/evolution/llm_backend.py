"""LLM backend abstraction for `LLMCrossoverOperator` (see `crossover.py`).

Kept separate from `crossover.py` so tests can inject a fake backend without
touching the network, and so a future backend (vLLM's OpenAI-compatible
endpoint, a hosted API, ...) is a new `LLMBackend` subclass rather than a
change to the operator or the prompt-building/parsing logic around it.
"""

from __future__ import annotations

import abc
import json
import os
import urllib.error
import urllib.request


class LLMBackendError(RuntimeError):
    """The backend itself failed (network error, timeout, malformed HTTP
    response) -- distinct from the backend succeeding but returning text
    that doesn't parse into a valid genome, which `crossover.py` handles
    separately since it means something different (retry with the same
    backend vs. the backend being unreachable at all)."""


class LLMBackend(abc.ABC):
    @abc.abstractmethod
    def generate(self, prompt: str, schema: dict | None = None) -> str:
        """Return the model's raw text completion for `prompt`. `schema`, if
        given, is a JSON Schema the response should be constrained to --
        support is backend-specific (`OllamaBackend` maps it to Ollama's
        grammar-constrained structured-output `format` field; a backend that
        can't honor it is free to ignore the argument and fall back to plain
        generation). Passing `schema` changes what a caller should expect
        the raw response to look like -- see `llm_prompt.py::genome_json_schema`
        for the specific shape (`{"rationale": ..., "genome": {...}}`, no
        surrounding prose or code fence) used by `DesignerAgent`."""


class OllamaBackend(LLMBackend):
    """Talks to a local Ollama server's `/api/generate` endpoint. Uses only
    `urllib` (stdlib) rather than adding a `requests` dependency to
    `pyproject.toml` for what is a single JSON POST."""

    def __init__(
        self,
        host: str = "http://localhost:11434",
        model: str = "qwen2.5-coder:7b",
        timeout: float = 120.0,
        temperature: float = 0.7,
    ) -> None:
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.temperature = temperature

    def generate(self, prompt: str, schema: dict | None = None) -> str:
        payload_dict = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        if schema is not None:
            # Ollama's structured-output support: constrains sampling itself
            # (compiled to a grammar server-side) to only ever emit text that
            # validates against this JSON Schema -- not a prompt instruction
            # the model can ignore, a guarantee enforced at the token level.
            # See https://ollama.com/blog/structured-outputs.
            payload_dict["format"] = schema
        payload = json.dumps(payload_dict).encode("utf-8")
        request = urllib.request.Request(
            f"{self.host}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise LLMBackendError(f"Ollama request to {self.host!r} failed: {exc}") from exc
        try:
            return body["response"]
        except KeyError as exc:
            raise LLMBackendError(f"Ollama response missing 'response' field: {body!r}") from exc


def backend_from_env() -> LLMBackend:
    """Build the default `OllamaBackend` from `OPTISEARCH_LLM_*` env vars --
    shared by `LLMCrossoverOperator` and `LLMImmigrantGenerator` (both are
    constructed with zero arguments by `cli.py`'s dotted-path resolution, so
    both need the same "read config from the environment" fallback, and
    both should build a backend against the SAME model/host by default)."""
    return OllamaBackend(
        host=os.environ.get("OPTISEARCH_LLM_HOST", "http://localhost:11434"),
        model=os.environ.get("OPTISEARCH_LLM_MODEL", "qwen2.5-coder:7b"),
        timeout=float(os.environ.get("OPTISEARCH_LLM_TIMEOUT", "120")),
        temperature=float(os.environ.get("OPTISEARCH_LLM_TEMPERATURE", "0.7")),
    )

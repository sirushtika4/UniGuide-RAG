"""Local Ollama chat generation with explicit configuration and errors."""

from __future__ import annotations

import ipaddress
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse

from dotenv import load_dotenv
from ollama import Client


DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_GENERATION_MODEL = "llama3.2:3b"
DEFAULT_TEMPERATURE = 0.1
DEFAULT_CONTEXT_WINDOW = 4096
DEFAULT_MAX_OUTPUT_TOKENS = 512
DEFAULT_TIMEOUT_SECONDS = 180.0


class GenerationError(Exception):
    """Base class for local model setup and generation failures."""


class OllamaUnavailableError(GenerationError):
    """Raised when the local Ollama server cannot be reached."""


class ModelNotFoundError(GenerationError):
    """Raised when the selected local generation model is not installed."""


class GenerationTimeoutError(GenerationError):
    """Raised when Ollama does not answer before the configured timeout."""


class InvalidGenerationResponseError(GenerationError):
    """Raised when Ollama returns no usable assistant text."""


class ModelConfigurationError(GenerationError):
    """Raised when configuration would use a remote or cloud service."""


@dataclass(frozen=True)
class GenerationConfig:
    """Settings for a local Ollama model."""

    host: str = DEFAULT_OLLAMA_HOST
    model: str = DEFAULT_GENERATION_MODEL
    temperature: float = DEFAULT_TEMPERATURE
    context_window: int = DEFAULT_CONTEXT_WINDOW
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        _validate_local_host(self.host)
        if not self.model.strip():
            raise ValueError("Generation model name cannot be empty.")
        if _is_cloud_model(self.model):
            raise ModelConfigurationError(
                "Cloud Ollama models are not allowed. Select a model installed on the local server."
            )
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be a finite number greater than or equal to zero.")
        if self.context_window <= 0 or self.max_output_tokens <= 0:
            raise ValueError("context_window and max_output_tokens must be positive integers.")
        if self.max_output_tokens >= self.context_window:
            raise ValueError("max_output_tokens must be smaller than context_window.")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be a finite positive number.")

    @classmethod
    def from_env(cls, *, load_file: bool = True) -> "GenerationConfig":
        """Read model settings from `.env` and process environment variables."""
        if load_file:
            load_dotenv()
        return cls(
            host=os.getenv("UNIGUIDE_OLLAMA_HOST", DEFAULT_OLLAMA_HOST),
            model=os.getenv("UNIGUIDE_MODEL", DEFAULT_GENERATION_MODEL),
            temperature=float(os.getenv("UNIGUIDE_TEMPERATURE", str(DEFAULT_TEMPERATURE))),
            context_window=int(os.getenv("UNIGUIDE_CONTEXT_WINDOW", str(DEFAULT_CONTEXT_WINDOW))),
            max_output_tokens=int(
                os.getenv("UNIGUIDE_MAX_OUTPUT_TOKENS", str(DEFAULT_MAX_OUTPUT_TOKENS))
            ),
            timeout_seconds=float(
                os.getenv("UNIGUIDE_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS))
            ),
        )


@dataclass(frozen=True)
class GenerationResult:
    """Text and timing/token metadata returned by Ollama."""

    answer: str
    model_name: str
    generation_time_seconds: float
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    model_load_time_seconds: float | None = None


def _is_cloud_model(model: str) -> bool:
    suffix = model.casefold().rsplit(":", 1)[-1]
    return suffix == "cloud" or "-cloud" in suffix


def _validate_local_host(host: str) -> None:
    parsed = urlparse(host)
    hostname = parsed.hostname
    if (
        parsed.scheme != "http"
        or not hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ModelConfigurationError(
            "Ollama must use a local HTTP endpoint, for example http://localhost:11434."
        )
    is_local = hostname.casefold() == "localhost"
    if not is_local:
        try:
            is_local = ipaddress.ip_address(hostname).is_loopback
        except ValueError:
            is_local = False
    if not is_local:
        raise ModelConfigurationError(
            "Remote Ollama hosts are disabled so handbook text stays on this computer. "
            "Use localhost, 127.0.0.1, or ::1."
        )


def _field(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(key, default)
    return getattr(value, key, default)


def _installed_model_names(response: Any) -> set[str]:
    models = _field(response, "models", []) or []
    names: set[str] = set()
    for model in models:
        name = _field(model, "model") or _field(model, "name")
        if isinstance(name, str):
            names.add(name)
    return names


class OllamaGenerator:
    """Reuse one official Ollama Python client for local model operations."""

    def __init__(self, config: GenerationConfig | None = None, client: Any | None = None) -> None:
        self.config = config or GenerationConfig.from_env()
        _validate_local_host(self.config.host)
        self._client = client
        self._available_checked = False
        self.token_counting_time_seconds = 0.0
        self._token_counts: dict[tuple[tuple[str, str], ...], int] = {}

    @property
    def client(self) -> Any:
        """Create the official client lazily, once, with the configured timeout."""
        if self._client is None:
            # Prevent HTTP proxy environment settings from routing localhost away
            # from the local Ollama daemon or exposing handbook prompts externally.
            self._client = Client(
                host=self.config.host,
                timeout=self.config.timeout_seconds,
                trust_env=False,
            )
        return self._client

    @property
    def model_name(self) -> str:
        return self.config.model

    def check_available(self, *, force: bool = False) -> dict[str, Any]:
        """Check the local daemon and selected installed model without downloading it."""
        if self._available_checked and not force:
            return {"available": True, "model_name": self.model_name}
        if _is_cloud_model(self.model_name):
            raise ModelConfigurationError("Cloud generation models are disabled.")
        try:
            installed = _installed_model_names(self.client.list())
        except Exception as exc:
            if _is_timeout(exc):
                raise GenerationTimeoutError(
                    f"Timed out while checking local Ollama ({self.config.timeout_seconds:g}s)."
                ) from exc
            raise OllamaUnavailableError(
                "Cannot reach the local Ollama server at "
                f"{self.config.host}. Install Ollama from https://ollama.com/download, "
                "start the Ollama application, then retry."
            ) from exc
        if self.model_name not in installed:
            raise ModelNotFoundError(
                f"Model {self.model_name!r} is not installed locally. Run "
                f"`ollama pull {self.model_name}` in PowerShell, or set UNIGUIDE_MODEL "
                "to the name of an installed local model."
            )
        self._available_checked = True
        return {"available": True, "model_name": self.model_name}

    def count_tokens(self, messages: Sequence[Mapping[str, str]]) -> int | None:
        """Count prompt tokens with the local model, with a public tokenizer if available.

        Ollama client/server versions without a tokenizer endpoint are probed with a
        one-token local chat request; its prompt_eval_count uses the generation model's
        tokenizer and exact chat template. The probe output is discarded.
        """
        key = tuple((str(message.get("role", "")), str(message.get("content", ""))) for message in messages)
        if key in self._token_counts:
            return self._token_counts[key]
        tokenizer = getattr(self.client, "tokenize", None)
        if not callable(tokenizer):
            self.check_available()
            started = time.perf_counter()
            try:
                response = self.client.chat(
                    model=self.model_name,
                    messages=list(messages),
                    options={
                        "temperature": 0.0,
                        "num_ctx": self.config.context_window,
                        "num_predict": 1,
                    },
                    stream=False,
                )
            except Exception as exc:
                self.token_counting_time_seconds += time.perf_counter() - started
                if _is_timeout(exc):
                    raise GenerationTimeoutError(
                        f"Local Ollama prompt-token check timed out after "
                        f"{self.config.timeout_seconds:g} seconds."
                    ) from exc
                status_code = getattr(exc, "status_code", None)
                error_text = str(getattr(exc, "error", exc))
                if status_code == 404 or "model" in error_text.casefold() and "not found" in error_text.casefold():
                    raise ModelNotFoundError(
                        f"Model {self.model_name!r} is unavailable. Install it with "
                        f"`ollama pull {self.model_name}`."
                    ) from exc
                if isinstance(exc, (ConnectionError, OSError)) or "connect" in error_text.casefold():
                    raise OllamaUnavailableError(
                        f"Lost connection to local Ollama at {self.config.host}."
                    ) from exc
                # If the server cannot count this prompt (for example, context too long),
                # the caller will use the conservative non-MiniLM fallback estimate.
                return None
            self.token_counting_time_seconds += time.perf_counter() - started
            count = _optional_int(_field(response, "prompt_eval_count"))
            if count is not None:
                self._token_counts[key] = count
            return count

        try:
            text = "\n".join(f"{message['role']}: {message['content']}" for message in messages)
            response = tokenizer(model=self.model_name, input=text)
            for field_name in ("count", "token_count"):
                value = _field(response, field_name)
                if isinstance(value, int) and value >= 0:
                    count = value + 8 * len(messages)
                    self._token_counts[key] = count
                    return count
            tokens = _field(response, "tokens")
            if isinstance(tokens, (list, tuple)):
                count = len(tokens) + 8 * len(messages)
                self._token_counts[key] = count
                return count
        except Exception:
            return None
        return None

    def generate(self, messages: Sequence[Mapping[str, str]]) -> GenerationResult:
        """Run one non-streaming chat completion and normalize its response."""
        if not messages or any(
            message.get("role") not in {"system", "user", "assistant"}
            or not isinstance(message.get("content"), str)
            for message in messages
        ):
            raise ValueError("messages must contain role/content chat messages.")
        self.check_available()
        started = time.perf_counter()
        try:
            response = self.client.chat(
                model=self.model_name,
                messages=list(messages),
                options={
                    "temperature": self.config.temperature,
                    "num_ctx": self.config.context_window,
                    "num_predict": self.config.max_output_tokens,
                },
                stream=False,
            )
        except Exception as exc:
            if _is_timeout(exc):
                raise GenerationTimeoutError(
                    f"Ollama generation timed out after {self.config.timeout_seconds:g} seconds."
                ) from exc
            status_code = getattr(exc, "status_code", None)
            error_text = str(getattr(exc, "error", exc))
            if status_code == 404 or "model" in error_text.casefold() and "not found" in error_text.casefold():
                raise ModelNotFoundError(
                    f"Model {self.model_name!r} is unavailable. Install it with "
                    f"`ollama pull {self.model_name}`."
                ) from exc
            if isinstance(exc, (ConnectionError, OSError)) or "connect" in error_text.casefold():
                raise OllamaUnavailableError(
                    f"Lost connection to local Ollama at {self.config.host}. "
                    "Start the Ollama application and retry."
                ) from exc
            raise GenerationError(f"Ollama generation failed: {error_text}") from exc

        elapsed = time.perf_counter() - started
        message = _field(response, "message")
        answer = _field(message, "content", "") if message is not None else ""
        if not isinstance(answer, str) or not answer.strip():
            raise InvalidGenerationResponseError("Ollama returned an empty or malformed answer.")

        prompt_tokens = _optional_int(_field(response, "prompt_eval_count"))
        output_tokens = _optional_int(_field(response, "eval_count"))
        load_duration_ns = _optional_int(_field(response, "load_duration"))
        return GenerationResult(
            answer=answer.strip(),
            model_name=_field(response, "model", self.model_name) or self.model_name,
            generation_time_seconds=elapsed,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            model_load_time_seconds=(load_duration_ns / 1_000_000_000 if load_duration_ns is not None else None),
        )


def _optional_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _is_timeout(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    try:
        import httpx

        return isinstance(exc, httpx.TimeoutException)
    except ImportError:
        return "timed out" in str(exc).casefold() or "timeout" in str(exc).casefold()

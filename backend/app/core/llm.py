"""Provider-agnostic LLM interface. The provider is chosen by the LLM_PROVIDER env var."""

import json
import logging
from abc import ABC, abstractmethod
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ValidationError

from app.core.config import Settings

logger = logging.getLogger("ticketpilot.llm")


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class LLMResponse(BaseModel):
    text: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None


class LLMError(RuntimeError):
    """Raised when an LLM call fails. Callers decide on retry or escalation.

    schema_may_be_cause: the same call without response_schema might work.
    """

    def __init__(self, message: str, *, schema_may_be_cause: bool = False) -> None:
        super().__init__(message)
        self.schema_may_be_cause = schema_may_be_cause


class LLMProvider(ABC):
    @abstractmethod
    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        response_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Return the model's reply to a list of chat messages.

        response_schema is the JSON schema the answer should follow. Each provider enforces it
        in its own way, or ignores it if it cannot: callers describe the format in the prompt
        and always check the answer themselves.
        """

    async def aclose(self) -> None:  # noqa: B027  # optional hook; default is a no-op
        """Release any resources (e.g. HTTP connections) held by the provider."""


class _OllamaMessage(BaseModel):
    content: str


class _OllamaChatResponse(BaseModel):
    model: str
    message: _OllamaMessage
    prompt_eval_count: int | None = None
    eval_count: int | None = None


class OllamaProvider(LLMProvider):
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self._default_model = settings.ollama_model
        self._context_tokens = settings.llm_context_tokens
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=settings.ollama_base_url, timeout=settings.llm_timeout_seconds
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        response_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": model or self._default_model,
            "messages": [m.model_dump() for m in messages],
            "stream": False,
            # Without num_ctx Ollama uses a small default and silently drops the oldest
            # messages when the prompt is longer. The same value on every call also keeps it
            # from reloading the model between nodes.
            "options": {"temperature": temperature, "num_ctx": self._context_tokens},
        }
        if response_schema is not None:
            payload["format"] = response_schema
        try:
            response = await self._client.post("/api/chat", json=payload)
            if response.status_code == httpx.codes.BAD_REQUEST and "format" in payload:
                # This server or model does not accept the schema (Ollama before 0.5, for
                # example). The prompt still describes the format and the caller checks it.
                logger.warning(json.dumps({"event": "llm_schema_rejected", "provider": "ollama"}))
                del payload["format"]
                response = await self._client.post("/api/chat", json=payload)
            response.raise_for_status()
            data = _OllamaChatResponse.model_validate(response.json())
        except (httpx.HTTPError, ValidationError, ValueError) as exc:
            # Ollama answers 500 when it fails to use the schema while generating.
            server_error = (
                isinstance(exc, httpx.HTTPStatusError)
                and exc.response.status_code == httpx.codes.INTERNAL_SERVER_ERROR
            )
            raise LLMError(
                f"Ollama request failed: {type(exc).__name__}",
                schema_may_be_cause=server_error and "format" in payload,
            ) from exc

        return LLMResponse(
            text=data.message.content,
            model=data.model,
            input_tokens=data.prompt_eval_count,
            output_tokens=data.eval_count,
        )


def get_llm_provider(settings: Settings) -> LLMProvider:
    match settings.llm_provider.lower():
        case "ollama":
            return OllamaProvider(settings)
        case other:
            raise ValueError(f"Unknown LLM_PROVIDER: {other!r}")

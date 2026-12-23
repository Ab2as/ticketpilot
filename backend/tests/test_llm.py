import json
from typing import Any

import httpx
import pytest

from app.core.config import Settings
from app.core.llm import ChatMessage, LLMError, OllamaProvider, get_llm_provider


def _settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "database_url": "postgresql+asyncpg://u:p@localhost:5432/db",
        "llm_provider": "ollama",
        "ollama_base_url": "http://ollama.test",
        "ollama_model": "test-model",
        "llm_context_tokens": 12_345,
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def test_factory_returns_ollama_provider() -> None:
    provider = get_llm_provider(_settings())
    assert isinstance(provider, OllamaProvider)


def test_factory_rejects_unknown_provider() -> None:
    with pytest.raises(ValueError, match="Unknown LLM_PROVIDER"):
        get_llm_provider(_settings(llm_provider="nope"))


async def test_ollama_complete_parses_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        body = json.loads(request.content)
        assert body["model"] == "test-model"
        assert body["stream"] is False
        # Without num_ctx Ollama uses a small default and silently drops the oldest messages.
        assert body["options"]["num_ctx"] == 12_345
        assert body["messages"] == [{"role": "user", "content": "hi"}]
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "message": {"role": "assistant", "content": "hello"},
                "prompt_eval_count": 3,
                "eval_count": 2,
            },
        )

    client = httpx.AsyncClient(
        base_url="http://ollama.test", transport=httpx.MockTransport(handler)
    )
    provider = OllamaProvider(_settings(), client=client)

    result = await provider.complete([ChatMessage(role="user", content="hi")])

    assert result.text == "hello"
    assert result.model == "test-model"
    assert result.input_tokens == 3
    assert result.output_tokens == 2


@pytest.mark.parametrize("schema", [None, {"type": "object", "properties": {}}])
async def test_ollama_enforces_a_response_schema_with_format(schema: dict[str, Any] | None) -> None:
    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"model": "m", "message": {"content": "{}"}})

    client = httpx.AsyncClient(
        base_url="http://ollama.test", transport=httpx.MockTransport(handler)
    )
    provider = OllamaProvider(_settings(), client=client)

    await provider.complete([ChatMessage(role="user", content="hi")], response_schema=schema)

    assert sent[0].get("format") == schema
    assert ("format" in sent[0]) is (schema is not None)


async def test_ollama_that_rejects_the_schema_is_asked_again_without_it() -> None:
    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        if "format" in sent[-1]:
            return httpx.Response(400, json={"error": "invalid format"})
        return httpx.Response(200, json={"model": "m", "message": {"content": "{}"}})

    client = httpx.AsyncClient(
        base_url="http://ollama.test", transport=httpx.MockTransport(handler)
    )
    provider = OllamaProvider(_settings(), client=client)

    result = await provider.complete(
        [ChatMessage(role="user", content="hi")], response_schema={"type": "object"}
    )

    assert result.text == "{}"
    assert ["format" in body for body in sent] == [True, False]


@pytest.mark.parametrize(
    ("status", "schema", "expected"),
    [(500, {"type": "object"}, True), (500, None, False), (503, {"type": "object"}, False)],
)
async def test_only_a_500_with_a_schema_points_at_the_schema(
    status: int, schema: dict[str, Any] | None, expected: bool
) -> None:
    client = httpx.AsyncClient(
        base_url="http://ollama.test",
        transport=httpx.MockTransport(lambda _: httpx.Response(status, text="boom")),
    )
    provider = OllamaProvider(_settings(), client=client)

    with pytest.raises(LLMError) as caught:
        await provider.complete([ChatMessage(role="user", content="hi")], response_schema=schema)

    assert caught.value.schema_may_be_cause is expected


async def test_ollama_aclose_closes_owned_client_only() -> None:
    owned = OllamaProvider(_settings())
    await owned.aclose()
    assert owned._client.is_closed

    injected = httpx.AsyncClient()
    provider = OllamaProvider(_settings(), client=injected)
    await provider.aclose()
    assert not injected.is_closed
    await injected.aclose()


async def test_ollama_complete_raises_llm_error_on_http_failure() -> None:
    client = httpx.AsyncClient(
        base_url="http://ollama.test",
        transport=httpx.MockTransport(lambda _: httpx.Response(500, text="boom")),
    )
    provider = OllamaProvider(_settings(), client=client)

    with pytest.raises(LLMError):
        await provider.complete([ChatMessage(role="user", content="hi")])

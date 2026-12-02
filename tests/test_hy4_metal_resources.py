"""HY4 packed-cache graph lifetime and failure reporting on its direct serving lane."""
import io
import json
from types import SimpleNamespace

import mlx.core as mx
import pytest
from fastapi.testclient import TestClient

from vmlx_engine import server
from vmlx_engine.engine.simple import SimpleEngine
from vmlx_engine.errors import MetalResourceExhausted
from tests.test_lyber_hy4 import _init_mini_model, _mini_hy4_args


@pytest.mark.parametrize("row_exact", [False, True])
def test_unused_values_graph_is_bounded_through_verify_and_trim(row_exact):
    model = _init_mini_model(_mini_hy4_args(index_topk=16))
    layers = model.make_cache()
    slots = [slot for layer in layers for slot in layer.caches]
    prompt = mx.array([[10, 20, 30]])
    edges = []
    for step in range(64):
        mx.eval(model(prompt, cache=layers, last_only=True, row_exact_verify=row_exact))
        for slot in slots:
            slot.trim(2)
        if step in (0, 63):
            graph = io.StringIO()
            mx.export_to_dot(graph, *(slot.values for slot in slots))
            edges.append(graph.getvalue().count("->"))
    assert edges[0] == edges[1]
    for slot in slots:
        assert slot.state[0].shape[2] == 64
        assert slot.state[1].shape == (1, 1, 64, 0)


LIMIT = "[metal::malloc] Resource limit (499000) exceeded."


class FailingModel:
    def __init__(self, partial=False):
        self.partial = partial
        self.tokenizer = None
        self.calls = 0

    def lyber_hy4_text_lane(self, kwargs):
        return True

    def stream_generate(self, **kwargs):
        self.calls += 1
        if self.partial:
            yield SimpleNamespace(text="first", finished=False, finish_reason=None,
                                  completion_tokens=1, prompt_tokens=2)
        raise RuntimeError(LIMIT)


@pytest.fixture
def serving(monkeypatch):
    model = FailingModel()
    engine = SimpleEngine("test", force_mllm=False)
    engine._is_mllm = False
    engine._model = model
    engine._loaded = True
    monkeypatch.setattr(server, "_engine", engine)
    monkeypatch.setattr(server, "_served_model_name", "test")
    monkeypatch.setattr(server, "_model_name", "test")
    monkeypatch.setattr(server, "_model_path", None)
    monkeypatch.setattr(server, "_standby_state", None)
    # Skip template/tokenizer setup and retain the real lock, model worker,
    # stream parser, error handling, response guard and HTTP transport.
    def stream_chat(messages, **kwargs):
        return engine.stream_generate("prompt", **kwargs)
    monkeypatch.setattr(engine, "stream_chat", stream_chat)
    async def chat(messages, **kwargs):
        return await engine._drain(stream_chat(messages, **kwargs))
    monkeypatch.setattr(engine, "chat", chat)
    return TestClient(server.app), engine, model


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("endpoint", ["/v1/chat/completions", "/v1/completions", "/v1/responses"])
def test_allocator_fault_before_output_and_readiness(serving, endpoint, stream):
    client, engine, model = serving
    body = {"model": "test", "max_tokens": 8, "stream": stream}
    if endpoint == "/v1/chat/completions":
        body["messages"] = [{"role": "user", "content": "hi"}]
    elif endpoint == "/v1/responses":
        body["input"] = "hi"
        body["max_output_tokens"] = body.pop("max_tokens")
    else:
        body["prompt"] = "hi"
    response = client.post(endpoint, json=body)
    assert response.status_code == 503, response.text
    assert response.json()["error"]["code"] == MetalResourceExhausted.code
    assert LIMIT in response.text
    health = client.get("/health")
    assert health.status_code == 503
    assert health.json()["error"]["code"] == MetalResourceExhausted.code
    assert client.post(endpoint, json=body).status_code == 503
    assert model.calls == 1


def test_midstream_fault_has_error_without_success_trailer(serving):
    client, _, model = serving
    model.partial = True
    response = client.post("/v1/chat/completions", json={
        "model": "test", "messages": [{"role": "user", "content": "hi"}],
        "stream": True, "max_tokens": 8,
    })
    assert response.status_code == 200
    assert "[DONE]" not in response.text
    frames = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert any(c.get("delta", {}).get("content") == "first" for frame in frames for c in frame.get("choices", []))
    assert frames[-1]["error"]["code"] == MetalResourceExhausted.code
    assert client.get("/health").status_code == 503


def test_empty_iterator_is_an_error_but_explicit_eos_can_be_empty(serving):
    client, _, model = serving
    body = {"model": "test", "prompt": "hi", "stream": True, "max_tokens": 8}
    model.stream_generate = lambda **kwargs: iter(())
    response = client.post("/v1/completions", json=body)
    assert response.status_code == 500
    assert "without a token or terminal result" in response.text
    assert client.get("/health").status_code == 200

    terminal = SimpleNamespace(text="", finished=True, finish_reason="stop",
                               prompt_tokens=1, completion_tokens=0)
    model.stream_generate = lambda **kwargs: iter([terminal])
    response = client.post("/v1/completions", json=body)
    assert response.status_code == 200
    assert "[DONE]" in response.text


@pytest.mark.asyncio
async def test_health_fault_clears_only_after_model_load(serving, monkeypatch):
    _, engine, _ = serving
    engine.metal_resource_error = LIMIT
    await engine.start()  # An already-loaded engine has not recovered.
    with pytest.raises(MetalResourceExhausted):
        engine._check_metal_resources()
    engine._loaded = False
    from vmlx_engine.models.llm import MLXLanguageModel
    monkeypatch.setattr(MLXLanguageModel, "load", lambda self: None)
    await engine.start()
    engine._check_metal_resources()

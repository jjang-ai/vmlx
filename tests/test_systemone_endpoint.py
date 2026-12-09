# SPDX-License-Identifier: Apache-2.0
"""Contract tests for the optional System One route."""

import json
import platform
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or platform.machine() != "arm64",
    reason="Requires Apple Silicon",
)


@pytest.fixture
def client(monkeypatch):
    from fastapi.testclient import TestClient

    from vmlx_engine import server

    monkeypatch.setattr(server, "_api_key", None)
    monkeypatch.delenv("VMLX_SYSTEMONE_BACKEND_PORT", raising=False)
    monkeypatch.delenv("VMLX_SYSTEMONE_MODEL_PATH", raising=False)
    return TestClient(server.app)


def test_requires_opt_in(client):
    assert client.post("/v1/systemone", json={}).status_code == 404


def test_rejects_invalid_port(client, monkeypatch):
    monkeypatch.setenv("VMLX_SYSTEMONE_BACKEND_PORT", "99999")
    assert client.post("/v1/systemone", json={}).status_code == 503


def test_applies_gateway_auth_before_forwarding(client, monkeypatch):
    from vmlx_engine import server

    monkeypatch.setattr(server, "_api_key", "gateway-key")
    assert client.post("/v1/systemone", json={}).status_code in (401, 403)


def test_caps_body_before_forwarding(client, monkeypatch):
    from vmlx_engine import systemone

    monkeypatch.setenv("VMLX_SYSTEMONE_BACKEND_PORT", "12345")
    monkeypatch.setattr(systemone, "_MAX_REQUEST_BYTES", 8)
    response = client.post("/v1/systemone", json={"state": "test"})
    assert response.status_code == 413


def test_native_backend_owns_inference_and_lifespan(client, monkeypatch):
    from vmlx_engine import server, systemone
    from vmlx_engine.api.systemone import ContextOverflowError
    from vmlx_engine.engine import decision

    events = []
    result = {
        "model": "hs-decide-1-flash",
        "answers": {"q": {"type": "noul", "noul": 0.9}},
        "usage": {"input_tokens": 32, "output_tokens": 0},
    }

    class Engine:
        def __init__(self, model_path, tokenizer_path, max_tokens, *, model_name):
            self.model_name = model_name
            events.append((model_path.name, tokenizer_path.name, max_tokens))

        async def answer(self, request):
            if request.state == "overflow":
                raise ContextOverflowError("prompt exceeds limit")
            return result

        async def unload(self):
            events.append("unloaded")

    async def unexpected_forward(_request):
        pytest.fail("native inference attempted to forward the request")

    monkeypatch.setattr(decision, "DecisionEngine", Engine)
    monkeypatch.setattr(systemone, "proxy_systemone", unexpected_forward)
    monkeypatch.setenv("VMLX_SYSTEMONE_MODEL_PATH", "weights")
    monkeypatch.setenv("VMLX_SYSTEMONE_MODEL_NAME", "hs-decide-1-flash")
    monkeypatch.setenv("VMLX_SYSTEMONE_TOKENIZER_PATH", "tokenizer")
    monkeypatch.setenv("VMLX_SYSTEMONE_MAX_TOKENS", "128")
    monkeypatch.setenv("VMLX_SYSTEMONE_BACKEND_PORT", "12345")
    payload = {"state": "answer", "questions": {"q": {"type": "noul"}}}
    with client:
        assert client.post("/v1/systemone", json={}).status_code == 422
        assert not events
        response = client.post("/v1/systemone", json=payload)
        assert response.status_code == 200
        assert response.json() == result
        response = client.post("/v1/systemone", json={**payload, "state": "overflow"})
        assert response.status_code == 400
        assert response.json()["detail"]["error_type"] == "max_tokens_exceeded"
        response = client.post("/v1/systemone", json={**payload, "assets": {"x": {}}})
        assert response.status_code == 422
    assert events == [("weights", "tokenizer", 128), "unloaded"]
    assert not hasattr(server.app.state, "decision_engine")


def test_decision_session_releases_and_reloads_weights(client, monkeypatch):
    from starlette.datastructures import State

    from vmlx_engine import server

    class Engine:
        model_name = "local-decision"
        loaded = False
        loads = 0

        async def start(self):
            assert not self.loaded
            self.loaded = True
            self.loads += 1

        async def release(self):
            assert self.loaded
            self.loaded = False

        async def answer(self, request):
            assert self.loaded
            return {
                "model": request.model,
                "answers": {"q": {"type": "noul", "noul": 0.9}},
            }

        async def unload(self):
            self.loaded = False

    engine = Engine()
    monkeypatch.setattr(server, "_model_type", "decision")
    monkeypatch.setattr(server, "_wake_lock", None)
    monkeypatch.setattr(server, "_standby_state", None)
    monkeypatch.setattr(server, "_pre_sleep_cache_limit", None)
    monkeypatch.setattr(server.app, "state", State({"decision_engine": engine}))
    payload = {"state": "The model is ready.", "questions": {"q": {"type": "noul"}}}
    with client:
        assert engine.loads == 1
        first = client.post("/v1/systemone", json=payload)
        assert first.status_code == 200
        monkeypatch.setattr(server, "_decision_requests", 1)
        assert client.post("/admin/deep-sleep").status_code == 409
        assert engine.loaded
        monkeypatch.setattr(server, "_decision_requests", 0)
        assert client.post("/admin/deep-sleep").json() == {"status": "deep_sleep"}
        assert not engine.loaded
        monkeypatch.setattr(server, "_api_key", "test-session-key")
        assert client.post("/v1/systemone", json=payload).status_code == 401
        assert not engine.loaded
        second = client.post(
            "/v1/systemone",
            json=payload,
            headers={"Authorization": "Bearer test-session-key"},
        )
        assert second.status_code == 200
        assert second.json() == first.json()
        assert engine.loads == 2
    assert not engine.loaded


@pytest.mark.parametrize("status", [200, 400])
def test_preserves_backend_contract(client, monkeypatch, status):
    received = {}
    result = {"model": "decision", "answers": {"q": {"choice": "a"}}}
    if status == 400:
        result = {"detail": {"error_type": "max_tokens_exceeded"}}

    class Backend(BaseHTTPRequestHandler):
        def do_POST(self):
            received.update(
                path=self.path,
                auth=self.headers.get("Authorization"),
                body=json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
            )
            data = json.dumps(result).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(("127.0.0.1", 0), Backend) as backend:
        thread = Thread(target=backend.serve_forever, daemon=True)
        thread.start()
        try:
            monkeypatch.setenv("VMLX_SYSTEMONE_BACKEND_PORT", str(backend.server_port))
            monkeypatch.setenv("VMLX_SYSTEMONE_BACKEND_API_KEY", "backend-key")
            payload = {
                "model": "decision",
                "state": "a",
                "questions": {"q": {"type": "noul"}},
            }
            response = client.post(
                "/v1/systemone",
                headers={"Authorization": "Bearer client-key"},
                json=payload,
            )
            assert response.status_code == status
            assert response.json() == result
            assert received == {
                "path": "/v1/systemone",
                "auth": "Bearer backend-key",
                "body": payload,
            }
        finally:
            backend.shutdown()
            thread.join()

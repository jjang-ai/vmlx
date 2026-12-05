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
            payload = {"model": "decision", "state": "a", "questions": {"q": {"type": "noul"}}}
            response = client.post("/v1/systemone", headers={"Authorization": "Bearer client-key"}, json=payload)
            assert response.status_code == status
            assert response.json() == result
            assert received == {"path": "/v1/systemone", "auth": "Bearer backend-key", "body": payload}
        finally:
            backend.shutdown()
            thread.join()

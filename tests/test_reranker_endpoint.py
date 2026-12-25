# SPDX-License-Identifier: Apache-2.0
"""Tests for the /v1/rerank endpoint validation in server.py.

Tests the input validation logic (empty query, empty docs, too many docs)
and document normalization (string vs dict formats) using FastAPI TestClient.
"""

import platform
import sys
from unittest.mock import Mock

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or platform.machine() != "arm64",
    reason="Requires Apple Silicon",
)


@pytest.fixture
def reranker():
    ranker = Mock(model_path="some-model")
    ranker.rerank.return_value = []
    return ranker


@pytest.fixture
def client(monkeypatch, reranker):
    from starlette.testclient import TestClient

    from vmlx_engine import server

    monkeypatch.setattr(server, "_api_key", None)
    monkeypatch.setattr(server, "_reranker", reranker)
    return TestClient(server.app, raise_server_exceptions=False)


class TestRerankerValidation:
    """Tests for reranker endpoint input validation."""

    def test_rerank_requires_json_object(self, client):
        resp = client.post("/v1/rerank", json=["one", "two"])
        assert resp.status_code == 400
        assert "object" in resp.json()["detail"].lower()

    def test_rerank_empty_query_rejected(self, client):
        """Empty query should return 400."""
        resp = client.post("/v1/rerank", json={
            "query": "",
            "documents": ["doc1", "doc2"],
            "model": "some-model",
        })
        assert resp.status_code == 400
        assert "query" in resp.json()["detail"].lower()

    def test_rerank_empty_documents_rejected(self, client):
        """Empty documents list should return 400."""
        resp = client.post("/v1/rerank", json={
            "query": "test query",
            "documents": [],
            "model": "some-model",
        })
        assert resp.status_code == 400
        assert "documents" in resp.json()["detail"].lower()

    @pytest.mark.parametrize("documents", ["one", {"text": "one"}, 42])
    def test_rerank_requires_document_list(self, client, reranker, documents):
        resp = client.post("/v1/rerank", json={
            "query": "test query",
            "documents": documents,
        })
        assert resp.status_code == 400
        assert "documents" in resp.json()["detail"].lower()
        reranker.rerank.assert_not_called()

    def test_rerank_too_many_documents_rejected(self, client):
        """More than 1000 documents should return 400."""
        resp = client.post("/v1/rerank", json={
            "query": "test query",
            "documents": [f"doc-{i}" for i in range(1001)],
            "model": "some-model",
        })
        assert resp.status_code == 400
        assert "1000" in resp.json()["detail"]

    @pytest.mark.parametrize("documents", [
        ["one", "two"],
        [{"text": "one"}, {"text": "two"}],
        ["one", {"text": "two"}],
    ])
    def test_rerank_document_normalization(self, client, reranker, documents):
        """Normalize each document while preserving the input order."""
        resp = client.post("/v1/rerank", json={
            "query": "test query",
            "documents": documents,
            "model": "some-model",
        })
        assert resp.status_code == 200
        assert reranker.rerank.call_args.kwargs["documents"] == ["one", "two"]

    @pytest.mark.parametrize("query", [123, ["a"], {"q": 1}, "   "])
    def test_rerank_requires_non_empty_string_query(self, client, reranker, query):
        resp = client.post("/v1/rerank", json={
            "query": query,
            "documents": ["one"],
            "model": "some-model",
        })
        assert resp.status_code == 400
        assert "query" in resp.json()["detail"].lower()
        reranker.rerank.assert_not_called()

    @pytest.mark.parametrize("top_n", [0, -1, True, "2", 1.5])
    def test_rerank_invalid_top_n_rejected(self, client, reranker, top_n):
        resp = client.post("/v1/rerank", json={
            "query": "test query",
            "documents": ["one", "two"],
            "top_n": top_n,
            "model": "some-model",
        })
        assert resp.status_code == 400
        assert "top_n" in resp.json()["detail"].lower()
        reranker.rerank.assert_not_called()

    def test_rerank_invalid_return_documents_model_and_doc_text_rejected(self, client, reranker):
        for payload in (
            {"query": "q", "documents": ["one"], "return_documents": "yes", "model": "some-model"},
            {"query": "q", "documents": ["one"], "model": 123},
            {"query": "q", "documents": ["one"], "instruction": 123, "model": "some-model"},
            {"query": "q", "documents": [{"text": None}], "model": "some-model"},
        ):
            resp = client.post("/v1/rerank", json=payload)
            assert resp.status_code == 400
        reranker.rerank.assert_not_called()

    def test_rerank_instruction_forwarded_and_resolved_model_reused(self, client, monkeypatch):
        from vmlx_engine import server
        from vmlx_engine.reranker import RerankResult

        calls = []

        class StubReranker:
            def __init__(self, requested):
                self._requested_model_path = requested
                self.model_path = "/tmp/hf-cache/snapshots/abc123"
                self.unloaded = False

            def matches_model(self, model: str) -> bool:
                return model in (self.model_path, self._requested_model_path)

            def unload(self):
                self.unloaded = True

            def rerank(self, **kwargs):
                calls.append(kwargs)
                return [RerankResult(index=0, relevance_score=1.25)]

        stub = StubReranker("Qwen/Qwen3-Reranker-0.6B")
        monkeypatch.setattr(server, "_reranker", stub)

        resp = client.post("/v1/rerank", json={
            "query": "Capital of France",
            "documents": ["Paris"],
            "model": "Qwen/Qwen3-Reranker-0.6B",
            "instruction": "Match factual answers",
        })
        assert resp.status_code == 200
        assert not stub.unloaded
        assert calls[0]["instruction"] == "Match factual answers"

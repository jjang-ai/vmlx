# SPDX-License-Identifier: Apache-2.0
"""Serve System One decisions with an explicitly configured backend."""

import asyncio
import os
from http.client import HTTPConnection
from http.client import HTTPException as UpstreamHTTPError
from pathlib import Path

from fastapi import HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from .api.systemone import ContextOverflowError, SystemOneRequest

_MAX_REQUEST_BYTES = 2 * 1024 * 1024
_MAX_RESPONSE_BYTES = 4 * 1024 * 1024
_MAX_TEXT_TOKENS = 65536


def _forward(port: int, body: bytes) -> tuple[int, bytes]:
    connection = HTTPConnection("127.0.0.1", port, timeout=60)
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    backend_key = os.getenv("VMLX_SYSTEMONE_BACKEND_API_KEY")
    if backend_key:
        headers["Authorization"] = f"Bearer {backend_key}"
    try:
        connection.request("POST", "/v1/systemone", body=body, headers=headers)
        response = connection.getresponse()
        payload = response.read(_MAX_RESPONSE_BYTES + 1)
        if (
            len(payload) > _MAX_RESPONSE_BYTES
            or response.status < 200
            or 300 <= response.status < 400
        ):
            raise UpstreamHTTPError("Invalid System One backend response")
        if response.headers.get_content_type() != "application/json":
            raise UpstreamHTTPError(
                "Expected a JSON response from the System One backend"
            )
        return response.status, payload
    finally:
        connection.close()


async def _read_body(request: Request) -> bytes:
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > _MAX_REQUEST_BYTES:
            raise HTTPException(
                status_code=413, detail="System One request is too large"
            )
        body.extend(chunk)
    return bytes(body)


def new_decision_engine(
    model_path: Path,
    *,
    tokenizer_path: str | None = None,
    embedding_path: str | None = None,
    reranker_path: str | None = None,
):
    from .engine.decision import DecisionEngine

    max_tokens = int(os.getenv("VMLX_SYSTEMONE_MAX_TOKENS", "8192"))
    if not 1 <= max_tokens <= _MAX_TEXT_TOKENS:
        raise ValueError("System One token limit is out of range")
    tokenizer = tokenizer_path or os.getenv("VMLX_SYSTEMONE_TOKENIZER_PATH")
    if bool(embedding_path) != bool(reranker_path):
        raise ValueError("Configure both Hindsight encoder directories")
    embedding = Path(embedding_path).expanduser().resolve() if embedding_path else None
    reranker = Path(reranker_path).expanduser().resolve() if reranker_path else None
    if embedding is not None and (
        reranker is None or not embedding.is_dir() or not reranker.is_dir()
    ):
        raise ValueError("Hindsight encoders require local model directories")
    if embedding is None:
        return DecisionEngine(
            model_path,
            Path(tokenizer).expanduser() if tokenizer else model_path,
            max_tokens,
        )
    return DecisionEngine(
        model_path,
        Path(tokenizer).expanduser() if tokenizer else model_path,
        max_tokens,
        embedding_path=embedding,
        reranker_path=reranker,
    )


async def serve_systemone(request: Request, run_native) -> Response:
    model_path = os.getenv("VMLX_SYSTEMONE_MODEL_PATH")
    if getattr(request.app.state, "decision_engine", None) is not None:
        return await _serve_native(request, run_native)
    if model_path:
        return await _serve_native(request, run_native, Path(model_path))
    return await proxy_systemone(request)


async def _serve_native(
    request: Request, run_native, model_path: Path | None = None
) -> Response:
    body = await _read_body(request)
    try:
        parsed = SystemOneRequest.model_validate_json(body)
    except ValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail=exc.errors(include_context=False, include_input=False),
        ) from exc

    engine = getattr(request.app.state, "decision_engine", None)
    if engine is None:
        try:
            assert model_path is not None
            engine = new_decision_engine(model_path)
        except ValueError as exc:
            raise HTTPException(
                status_code=503, detail="Invalid System One token limit"
            ) from exc
        request.app.state.decision_engine = engine

    try:
        result = await run_native(engine, parsed)
    except ContextOverflowError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error_type": "max_tokens_exceeded", "msg": str(exc)},
        ) from exc
    return JSONResponse(result)


async def proxy_systemone(request: Request) -> Response:
    configured_port = os.getenv("VMLX_SYSTEMONE_BACKEND_PORT")
    if not configured_port:
        raise HTTPException(
            status_code=404, detail="System One backend is not configured"
        )
    try:
        port = int(configured_port)
    except ValueError:
        port = 0
    bound = request.scope.get("server")
    if not 1 <= port <= 65535 or (bound and port == bound[1]):
        raise HTTPException(status_code=503, detail="Invalid System One backend port")

    body = await _read_body(request)
    try:
        status, payload = await asyncio.to_thread(_forward, port, body)
    except TimeoutError as exc:
        raise HTTPException(
            status_code=504, detail="System One backend timed out"
        ) from exc
    except (OSError, UpstreamHTTPError) as exc:
        raise HTTPException(
            status_code=502, detail="System One backend request failed"
        ) from exc
    return Response(content=payload, status_code=status, media_type="application/json")

# SPDX-License-Identifier: Apache-2.0
"""Forward System One requests to an explicitly configured local runtime."""

import asyncio
import os
from http.client import HTTPConnection, HTTPException as UpstreamHTTPError

from fastapi import HTTPException, Request, Response

_MAX_REQUEST_BYTES = 2 * 1024 * 1024
_MAX_RESPONSE_BYTES = 4 * 1024 * 1024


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
        if len(payload) > _MAX_RESPONSE_BYTES or response.status < 200 or 300 <= response.status < 400:
            raise UpstreamHTTPError("Invalid System One backend response")
        if response.headers.get_content_type() != "application/json":
            raise UpstreamHTTPError("Expected a JSON response from the System One backend")
        return response.status, payload
    finally:
        connection.close()


async def proxy_systemone(request: Request) -> Response:
    configured_port = os.getenv("VMLX_SYSTEMONE_BACKEND_PORT")
    if not configured_port:
        raise HTTPException(status_code=404, detail="System One backend is not configured")
    try:
        port = int(configured_port)
    except ValueError:
        port = 0
    bound = request.scope.get("server")
    if not 1 <= port <= 65535 or (bound and port == bound[1]):
        raise HTTPException(status_code=503, detail="Invalid System One backend port")

    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > _MAX_REQUEST_BYTES:
            raise HTTPException(status_code=413, detail="System One request is too large")
        body.extend(chunk)
    try:
        status, payload = await asyncio.to_thread(_forward, port, bytes(body))
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail="System One backend timed out") from exc
    except (OSError, UpstreamHTTPError) as exc:
        raise HTTPException(status_code=502, detail="System One backend request failed") from exc
    return Response(content=payload, status_code=status, media_type="application/json")

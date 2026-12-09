# SPDX-License-Identifier: Apache-2.0
"""Model ownership for an embedding-only or reranking-only server session."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from ..embedding import EmbeddingEngine
from ..mlx_memory import clear_mlx_memory_cache
from ..reranker import Reranker


class EncoderSessionEngine:
    def __init__(self, model_path: Path, role: str):
        self.model_path = model_path
        self.role = role
        self._encoder: EmbeddingEngine | Reranker | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="encoder-session")

    @property
    def loaded(self) -> bool:
        return self._encoder is not None

    async def _run(self, fn, *args, **kwargs):
        work = asyncio.get_running_loop().run_in_executor(
            self._executor, partial(fn, *args, **kwargs)
        )
        try:
            return await asyncio.shield(work)
        except asyncio.CancelledError:
            await asyncio.gather(work, return_exceptions=True)
            raise

    async def start(self) -> None:
        await self._run(self._load)

    async def release(self) -> None:
        await self._run(self._release)

    async def unload(self) -> None:
        try:
            await self.release()
        finally:
            self._executor.shutdown(wait=False)

    async def embed(self, texts):
        return await self._run(self._embed, texts)

    async def rerank(self, **kwargs):
        return await self._run(self._rerank, **kwargs)

    def _load(self) -> None:
        if self.loaded:
            return
        if self.role == "embedding":
            encoder = EmbeddingEngine(str(self.model_path))
            encoder.load()
        else:
            encoder = Reranker(str(self.model_path))
            encoder._load()
        self._encoder = encoder

    def _release(self) -> None:
        if isinstance(self._encoder, Reranker):
            self._encoder.unload()
        self._encoder = None
        clear_mlx_memory_cache()

    def _embed(self, texts):
        encoder = self._encoder
        assert isinstance(encoder, EmbeddingEngine)
        return encoder.count_tokens(texts), encoder.embed(texts)

    def _rerank(self, **kwargs):
        encoder = self._encoder
        assert isinstance(encoder, Reranker)
        return encoder.rerank(**kwargs)

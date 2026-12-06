# SPDX-License-Identifier: Apache-2.0
"""Direct MLX inference for the System One protocol."""

from __future__ import annotations

import asyncio
import logging
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..api.systemone import SystemOneRequest, answer, render, softmax
from ..mlx_memory import clear_mlx_memory_cache

logger = logging.getLogger(__name__)

class DecisionEngine:
    """Load and score on the same MLX thread, like the direct generation engine."""

    def __init__(
        self,
        model_path: Path,
        tokenizer_path: Path,
        max_tokens: int,
        *,
        model_name: str | None = None,
        embedding_path: Path | None = None,
        embedding_name: str | None = None,
        reranker_path: Path | None = None,
        reranker_name: str | None = None,
    ):
        self.model_path = model_path
        self.model_name = model_name or model_path.name
        self.tokenizer_path = tokenizer_path
        self.max_tokens = max_tokens
        self._model: Any = None
        self._tokenizer: Any = None
        self.embedding_path = embedding_path
        self.embedding_name = embedding_name
        self.reranker_path = reranker_path
        self.reranker_name = reranker_name
        self._embedding = None
        self._reranker = None
        self._lock = asyncio.Lock()
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="decision-engine-model"
        )

    async def answer(self, request: SystemOneRequest) -> dict:
        return await self._run(self._answer, request)

    async def embed(self, texts):
        return await self._run(self._embed, texts)

    async def rerank(self, **kwargs):
        return await self._run(self._rank, kwargs)

    async def _run(self, fn, *args):
        async with self._lock:
            loop = asyncio.get_running_loop()
            work = loop.run_in_executor(self._executor, fn, *args)
            try:
                return await asyncio.shield(work)
            except asyncio.CancelledError:
                # A disconnected caller cannot interrupt Metal work. Keep the
                # request and model lock active until the worker actually drains.
                await asyncio.gather(work, return_exceptions=True)
                raise

    @property
    def loaded(self) -> bool:
        return self._model is not None

    async def start(self) -> None:
        async with self._lock:
            if not self.loaded:
                await asyncio.get_running_loop().run_in_executor(
                    self._executor, self._load
                )

    async def release(self) -> None:
        await self._run(self._unload)

    async def unload(self) -> None:
        async with self._lock:
            loop = asyncio.get_running_loop()
            try:
                await loop.run_in_executor(self._executor, self._unload)
            finally:
                self._executor.shutdown(wait=False)

    def _load(self) -> None:
        from mlx_lm import load
        from transformers import AutoTokenizer

        if not self.model_path.is_dir() or not self.tokenizer_path.is_dir():
            raise ValueError(
                "System One requires local model and tokenizer directories"
            )
        model, _ = load(
            str(self.model_path), tokenizer_config={"trust_remote_code": False}
        )
        language_model = getattr(model, "language_model", model)
        backbone = getattr(language_model, "model", None)
        if not hasattr(backbone, "embed_tokens") or not getattr(
            getattr(language_model, "args", None), "tie_word_embeddings", False
        ):
            raise ValueError(
                "System One requires compatible MLX weights with tied embeddings"
            )
        tokenizer = AutoTokenizer.from_pretrained(
            self.tokenizer_path, local_files_only=True, trust_remote_code=False
        )
        self._model, self._tokenizer = language_model, tokenizer
        logger.info("System One decision model loaded: %s", self.model_path.name)

    def _unload(self) -> None:
        from ..api.systemone import clear_tokenizer_caches

        self._model, self._tokenizer = None, None
        self._embedding = None
        if self._reranker is not None:
            self._reranker.unload()
            self._reranker = None
        clear_tokenizer_caches()
        clear_mlx_memory_cache(log=logger)

    def _embed(self, texts):
        from ..embedding import EmbeddingEngine

        if self._embedding is None:
            engine = EmbeddingEngine(str(self.embedding_path))
            engine.load()
            self._embedding = engine
        return self._embedding.count_tokens(texts), self._embedding.embed(texts)

    def _rank(self, kwargs):
        from ..reranker import Reranker

        if self._reranker is None:
            self._reranker = Reranker(str(self.reranker_path))
        return self._reranker.rerank(**kwargs)

    def _answer(self, request: SystemOneRequest) -> dict:
        try:
            if self._model is None:
                self._load()
            return self._score(request)
        finally:
            clear_mlx_memory_cache(log=logger)

    def _score(self, request: SystemOneRequest) -> dict:
        import mlx.core as mx
        import mlx.nn as nn

        ids, questions = render(self._tokenizer, request, self.max_tokens)
        columns = sorted(
            {token for _, _, groups in questions for group in groups for token in group}
        )
        column_index = {token: index for index, token in enumerate(columns)}
        indices = mx.array(columns)
        backbone = self._model.model
        hidden = backbone(mx.array([ids]))[0]
        # Score only the answer slots and their classifier tokens. Projecting
        # the full prompt to the full vocabulary wastes memory on long states.
        slots = hidden[mx.array([position for _, position, _ in questions])]
        embedding = backbone.embed_tokens
        if isinstance(embedding, nn.QuantizedEmbedding):
            logits = mx.quantized_matmul(
                slots,
                embedding.weight[indices],
                scales=embedding.scales[indices],
                biases=embedding.biases[indices]
                if embedding.biases is not None
                else None,
                transpose=True,
                group_size=embedding.group_size,
                bits=embedding.bits,
                mode=embedding.mode,
            )
        else:
            logits = slots @ embedding.weight[indices].T
        rows = logits.astype(mx.float32).tolist()

        answers = {}
        for row, (name, _, groups) in zip(rows, questions, strict=True):
            if not all(math.isfinite(value) for value in row):
                raise RuntimeError("System One produced non-finite classifier logits")
            group_logits = [
                max(row[column_index[token]] for token in group) for group in groups
            ]
            answers[name] = answer(request.questions[name], softmax(group_logits))
        return {
            "model": self.model_name,
            "answers": answers,
            "usage": {"input_tokens": len(ids), "output_tokens": 0},
        }

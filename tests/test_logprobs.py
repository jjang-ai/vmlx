# SPDX-License-Identifier: Apache-2.0
"""Regression and correctness tests for OpenAI-compatible logprobs helpers."""

import json
import math

import pytest


class _MapTokenizer:
    def __init__(self, mapping: dict[int, str]):
        self._mapping = mapping

    def decode(self, token_ids):
        if isinstance(token_ids, int):
            return self._mapping[token_ids]
        return "".join(self._mapping[i] for i in token_ids)


def test_format_token_logprobs_preserves_single_token_vocab_with_batch_dim():
    import mlx.core as mx

    from vmlx_engine.logprobs import format_token_logprobs_for_output

    formatted = format_token_logprobs_for_output(0, mx.array([[-0.25]]), 1)

    assert formatted is not None
    assert formatted["token_id"] == 0
    assert formatted["logprob"] == pytest.approx(-0.25)
    assert formatted["top_logprobs"] == [(0, pytest.approx(-0.25))]


def test_format_token_logprobs_rejects_multi_row_tensor_and_zero_dim():
    import mlx.core as mx

    from vmlx_engine.logprobs import format_token_logprobs_for_output

    assert format_token_logprobs_for_output(0, mx.array(-0.5), 1) is None
    assert (
        format_token_logprobs_for_output(
            0, mx.array([[-0.2, -0.8], [-0.4, -0.6]]), 2
        )
        is None
    )
    assert format_token_logprobs_for_output(0, mx.array([]), 1) is None
    assert format_token_logprobs_for_output(True, mx.array([-0.1, -0.2]), 1) is None


def test_format_token_logprobs_ranks_finite_above_nan_without_dropping_entries():
    import mlx.core as mx

    from vmlx_engine.logprobs import format_token_logprobs_for_output

    vec = mx.array([-0.5, float("nan"), -1.0, -2.0], dtype=mx.float32)

    top3 = format_token_logprobs_for_output(0, vec, 3)
    assert top3 is not None
    assert top3["top_logprobs"] == [
        (0, pytest.approx(-0.5)),
        (2, pytest.approx(-1.0)),
        (3, pytest.approx(-2.0)),
    ]

    top4 = format_token_logprobs_for_output(0, vec, 4)
    assert top4 is not None
    assert len(top4["top_logprobs"]) == 4
    assert top4["top_logprobs"][:3] == [
        (0, pytest.approx(-0.5)),
        (2, pytest.approx(-1.0)),
        (3, pytest.approx(-2.0)),
    ]
    assert top4["top_logprobs"][3][0] == 1
    assert math.isnan(top4["top_logprobs"][3][1])


@pytest.mark.parametrize("dtype_name", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("top_k", [0, 1, 3, 5, 8])
def test_format_token_logprobs_matches_reference_across_dtypes_and_shapes(
    dtype_name, top_k
):
    import mlx.core as mx

    from vmlx_engine.logprobs import format_token_logprobs_for_output

    dtype = getattr(mx, dtype_name)
    raw = [-4.0, -0.3, -1.2, -0.7, -2.5]
    vec_1d = mx.array(raw, dtype=dtype)
    vec_3d = mx.reshape(vec_1d, (1, 1, len(raw)))
    mx.eval(vec_1d, vec_3d)

    expected_vals = [float(v) for v in vec_1d.tolist()]
    expected_sorted = sorted(
        enumerate(expected_vals),
        key=lambda item: (-item[1], item[0]),
    )
    expected_k = min(top_k, len(raw))

    formatted = format_token_logprobs_for_output(2, vec_3d, top_k)
    assert formatted is not None
    assert formatted["token_id"] == 2
    assert formatted["logprob"] == pytest.approx(expected_vals[2])
    assert formatted["top_logprobs"] == expected_sorted[:expected_k]


def test_format_token_logprobs_handles_neg_inf_and_ties():
    import mlx.core as mx

    from vmlx_engine.logprobs import format_token_logprobs_for_output

    neg_inf = mx.array([float("-inf"), -1.0, float("-inf"), -0.2], dtype=mx.float32)
    res_inf = format_token_logprobs_for_output(1, neg_inf, 3)
    assert res_inf is not None
    assert res_inf["logprob"] == pytest.approx(-1.0)
    assert [tid for tid, _ in res_inf["top_logprobs"][:2]] == [3, 1]
    assert res_inf["top_logprobs"][2][1] == float("-inf")
    assert res_inf["top_logprobs"][2][0] in (0, 2)

    ties = mx.array([-1.0, -1.0, -0.5, -1.0], dtype=mx.float32)
    res_ties = format_token_logprobs_for_output(0, ties, 3)
    assert res_ties is not None
    assert len(res_ties["top_logprobs"]) == 3
    assert res_ties["top_logprobs"][0] == (2, pytest.approx(-0.5))
    assert all(lp == pytest.approx(-1.0) for _, lp in res_ties["top_logprobs"][1:])
    assert len({tid for tid, _ in res_ties["top_logprobs"]}) == 3


def test_format_token_logprobs_large_vocab_matches_argsort_without_full_vocab_host_copy():
    import tracemalloc

    import mlx.core as mx

    from vmlx_engine.logprobs import format_token_logprobs_for_output

    mx.random.seed(7)
    vocab = 151_936
    vec = mx.random.normal((vocab,), dtype=mx.float32)
    mx.eval(vec)

    # Warm up any one-time imports/caches before measuring per-token Python heap.
    _ = format_token_logprobs_for_output(0, mx.array([-0.1, -0.2]), 1)

    tracemalloc.start()
    try:
        formatted = format_token_logprobs_for_output(42, vec, 5)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert formatted is not None
    assert formatted["token_id"] == 42
    assert formatted["logprob"] == pytest.approx(float(vec[42].item()))
    # Full-vocab vec.tolist() + Python value_to_ids dict allocates >15 MB per token;
    # selecting top-k inside MLX transfers only 1 + 2*k scalars (<10 KB).
    assert peak_bytes < 512 * 1024, f"Unexpected per-token Python allocation: {peak_bytes} bytes"

    order = mx.argsort(-vec)[:5]
    vals = vec[order]
    mx.eval(order, vals)
    expected = [(int(i), float(v)) for i, v in zip(order.tolist(), vals.tolist())]
    assert formatted["top_logprobs"] == expected


def test_format_completion_logprobs_keeps_highest_logprob_on_decoded_collision():
    from vmlx_engine.logprobs import format_completion_logprobs

    tokenizer = _MapTokenizer({10: " ", 11: " ", 12: "ok"})
    formatted = format_completion_logprobs(
        [
            {
                "token_id": 10,
                "logprob": -0.1,
                "top_logprobs": [(10, -0.1), (11, -8.5), (12, -2.0)],
            }
        ],
        tokenizer,
    )

    assert formatted == {
        "tokens": [" "],
        "token_logprobs": [-0.1],
        "top_logprobs": [{" ": -0.1, "ok": -2.0}],
        "text_offset": [0],
    }


def test_format_completion_logprobs_supports_start_offset():
    from vmlx_engine.logprobs import format_completion_logprobs

    tokenizer = _MapTokenizer({10: " hello", 11: "world"})
    formatted = format_completion_logprobs(
        [
            {"token_id": 11, "logprob": -0.3, "top_logprobs": [(11, -0.3)]},
        ],
        tokenizer,
        start_offset=6,
    )

    assert formatted == {
        "tokens": ["world"],
        "token_logprobs": [-0.3],
        "top_logprobs": [{"world": -0.3}],
        "text_offset": [6],
    }


def test_streaming_completions_advances_text_offset_across_chunks_and_resets_per_prompt(
    monkeypatch,
):
    import asyncio
    import vmlx_engine.server as server
    from vmlx_engine.api.models import CompletionRequest
    from vmlx_engine.engine.base import GenerationOutput

    class _Engine:
        tokenizer = _MapTokenizer({10: " hello", 11: "world"})

        async def stream_generate(self, **kwargs):
            r1 = {"token_id": 10, "logprob": -0.1, "top_logprobs": [(10, -0.1)]}
            r2 = {"token_id": 11, "logprob": -0.4, "top_logprobs": [(11, -0.4)]}
            yield GenerationOutput(
                text=" hello",
                new_text=" hello",
                tokens=[10],
                prompt_tokens=2,
                completion_tokens=1,
                finished=False,
                logprobs=[r1],
            )
            yield GenerationOutput(
                text=" helloworld",
                new_text="world",
                tokens=[10, 11],
                prompt_tokens=2,
                completion_tokens=2,
                finished=True,
                finish_reason="stop",
                logprobs=[r1, r2],
            )

    monkeypatch.setattr(server, "_default_timeout", 5.0)
    request = CompletionRequest(
        model="loaded-model",
        prompt=["first", "second"],
        stream=True,
        logprobs=1,
    )

    async def _collect():
        collected = []
        async for line in server.stream_completions_multi(
            _Engine(), ["first", "second"], request
        ):
            if line.startswith("data: ") and line.strip() != "data: [DONE]":
                collected.append(json.loads(line.removeprefix("data: ")))
        return collected

    chunks = asyncio.run(_collect())

    by_prompt = {0: [], 1: []}
    for chunk in chunks:
        choice = chunk["choices"][0]
        by_prompt[choice["index"]].append(choice["logprobs"]["text_offset"])

    assert by_prompt[0] == [[0], [6]]
    assert by_prompt[1] == [[0], [6]]

# SPDX-License-Identifier: Apache-2.0
"""Exhaustive stress regression tests for caching, PLD, samplers, MTP, LiLiCorr, and streaming parity."""

from __future__ import annotations

import contextlib
import copy
import json
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from vmlx_engine.api.anthropic_adapter import AnthropicStreamAdapter
from vmlx_engine.cache.fp8_kv_cache import (
    BatchFp8KVCache,
    BatchRotatingFp8KVCache,
    Fp8KVCache,
    RotatingFp8KVCache,
)
from vmlx_engine.commands.convert import _validate_mlx_quantization_contract
from vmlx_engine.models.ernie4_5.ernie4_5_moe import (
    Ernie4_5_MLP,
    Ernie4_5_MTP,
    ModelArgs as ErnieModelArgs,
)
from vmlx_engine.models.nemotron_lilicorr import GroupedConv, draft_grouped_conv_2tap
from vmlx_engine.sampling import make_minimax_m3_sampler, make_sampler
from vmlx_engine.scheduler import Request, SamplingParams, Scheduler
from vmlx_engine.text_mtp.lane import batch_is_greedy
from vmlx_engine.utils.single_batch_generator import SingleBatchGenerator, _Request


def test_fp8_kv_caches_deepcopy_and_batch_generator_end_to_end():
    """All FP8 KV cache classes must survive copy.deepcopy and mlx_lm.BatchGenerator."""
    from mlx_lm.generate import BatchGenerator

    k = mx.random.normal((1, 2, 6, 16)).astype(mx.bfloat16)
    v = mx.random.normal((1, 2, 6, 16)).astype(mx.bfloat16)

    c_plain = Fp8KVCache()
    c_plain.update_and_fetch(k, v)
    c_plain_copy = copy.deepcopy(c_plain)
    assert c_plain_copy.offset == 6
    assert c_plain_copy._dtype == c_plain._dtype
    assert mx.array_equal(c_plain_copy.k_u8, c_plain.k_u8)

    c_rot = RotatingFp8KVCache(max_size=4)
    for t in range(6):
        c_rot.update_and_fetch(k[:, :, t : t + 1, :], v[:, :, t : t + 1, :])
    assert c_rot.offset == 6
    assert c_rot.stored_len == 4
    c_rot_copy = copy.deepcopy(c_rot)
    assert c_rot_copy.offset == 6
    assert c_rot_copy.stored_len == 4

    b_plain = Fp8KVCache.merge([c_plain, copy.deepcopy(c_plain)])
    assert isinstance(b_plain, BatchFp8KVCache)
    b_plain_copy = copy.deepcopy(b_plain)
    assert b_plain_copy._idx == 6
    assert b_plain_copy.extract(0).offset == 6

    b_rot = RotatingFp8KVCache.merge([c_rot, copy.deepcopy(c_rot)])
    assert isinstance(b_rot, BatchRotatingFp8KVCache)
    assert b_rot._idx == 4
    assert int(b_rot.offset[0].item()) == 6
    b_rot_copy = copy.deepcopy(b_rot)
    assert b_rot_copy._idx == 4
    assert b_rot_copy.extract(0).offset == 6

    class _TinyAttentionModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.vocab = 32
            self.embed = nn.Embedding(self.vocab, 16)
            self.head = nn.Linear(16, self.vocab, bias=False)

        def make_cache(self):
            return [Fp8KVCache(), RotatingFp8KVCache(max_size=8)]

        def __call__(self, inputs, cache=None):
            x = self.embed(inputs).astype(mx.bfloat16)
            B, L, D = x.shape
            k_in = x.reshape(B, 1, L, D)
            v_in = x.reshape(B, 1, L, D)
            if cache is not None:
                for c in cache:
                    c.update_and_fetch(k_in, v_in)
            return self.head(x.astype(mx.float32))

    model = _TinyAttentionModel()
    gen = BatchGenerator(
        model=model,
        max_tokens=4,
        stop_tokens=set(),
    )
    uids = gen.insert(
        [[1, 2, 3], [4, 5]],
        max_tokens=[3, 2],
        caches=[model.make_cache(), model.make_cache()],
    )
    assert len(uids) == 2
    seen = {u: 0 for u in uids}
    for _ in range(20):
        step_out = gen.next()
        gen_resps = step_out[1] if isinstance(step_out, tuple) else step_out
        if not gen_resps and not (isinstance(step_out, tuple) and step_out[0]):
            break
        for r in gen_resps:
            seen[r.uid] += 1
    assert seen[uids[0]] == 3
    assert seen[uids[1]] == 2


def test_pld_stochastic_exclusion_renormalizes_and_probes_insert_signature():
    """PLD rejection must renormalize masked logprobs and safely probe insert() kwargs."""
    scheduler = Scheduler.__new__(Scheduler)
    scheduler._pld_spec_attempts = 0
    scheduler._pld_win_d0_skip = 0
    scheduler._pld_spec_accepted = 0
    scheduler._pld_spec_wasted = 0
    scheduler._pld_win_attempts = 0
    scheduler._pld_win_accepted = 0
    scheduler._pld_win_full = 0
    scheduler._pld_win_zero = 0
    scheduler._pld_win_tokens = 0
    scheduler._pld_num_drafts = 2
    scheduler._pld_spec_max_temp = 1.0
    scheduler._pld_ngram_indices = {}
    scheduler._pld_maybe_log_summary = lambda: None
    scheduler._request_logits_processors = lambda req, prompt_tokens: [lambda t, l: l]

    vocab = 32
    # High probability on rejected d0=5 (p≈0.90), remaining mass split across tokens 6 and 7.
    # Without renormalization after masking d0=-inf, apply_top_p(0.5) zeroes the entire vocab!
    raw = np.full(vocab, -30.0, dtype=np.float32)
    raw[5] = 2.2
    raw[6] = -0.3
    raw[7] = -0.5
    raw_mx = mx.array(raw)
    fwd_lp = raw_mx - mx.logsumexp(raw_mx)

    class _DummyCache:
        offset = 10
        keys = None
        values = None

        def is_trimmable(self):
            return True

    inserted_calls = []

    class _LegacyBatchGenerator:
        def __init__(self):
            self.active_batch = SimpleNamespace(uids=[1], logprobs=[fwd_lp])

        def remove(self, uids, return_prompt_caches=True):
            return {uids[0]: [_DummyCache()]}

        # Deliberately omit samplers / all_tokens / logits_processors to test capability probe
        def insert(self, prompts, max_tokens=None, caches=None):
            inserted_calls.append((prompts, max_tokens))
            return [2]

    class _DummyModel:
        def __call__(self, verify_input, cache=None):
            # shape (1, K, vocab)
            K = int(verify_input.shape[1])
            return mx.broadcast_to(raw_mx[None, None, :], (1, K, vocab))

    scheduler.model = _DummyModel()
    scheduler.batch_generator = _LegacyBatchGenerator()
    scheduler._request_sampler = lambda req: make_sampler(
        temp=0.7, top_p=0.5, min_p=0.0, top_k=0, seed=req.sampling_params.seed
    )

    # Force d0 rejection by setting _vmlx_random_uniform to return 0.999999
    for trial in range(20):
        sampler = make_sampler(temp=0.7, top_p=0.5, min_p=0.0, top_k=0, seed=100 + trial)
        sampler._vmlx_random_uniform = lambda: 0.999999
        scheduler._request_sampler = lambda req, _s=sampler: _s
        scheduler.request_id_to_uid = {"r1": 1}
        scheduler.uid_to_request_id = {1: "r1"}
        req = Request(
            request_id="r1",
            prompt="hi",
            # N-gram match [4, 8] -> drafts [5, 6]
            prompt_token_ids=[1, 2, 4, 8, 5, 6, 9, 4],
            sampling_params=SamplingParams(max_tokens=16, temperature=0.7, top_p=0.5, seed=100 + trial),
        )
        req.output_token_ids = [8]
        out = scheduler._try_speculative_decode("r1", req, last_token=8)
        assert len(out) == 1
        assert out[0] in (6, 7), f"Expected renormalized draw in {{6, 7}}, got {out[0]}"
    assert len(inserted_calls) == 20


def test_ernie45_mtp_force_dense_and_prompt_priming_drop():
    """Ernie4_5_MTP must remain dense even when moe_layer_start_index==0, and unused priming drops cleanly."""
    args = ErnieModelArgs(
        model_type="ernie4_5_moe",
        hidden_size=32,
        intermediate_size=64,
        max_position_embeddings=128,
        num_attention_heads=2,
        num_hidden_layers=2,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        use_bias=False,
        tie_word_embeddings=False,
        vocab_size=64,
        moe_num_experts=4,
        moe_k=2,
        moe_layer_start_index=0,
        moe_layer_interval=1,
        moe_intermediate_size=32,
        num_nextn_predict_layers=1,
    )
    mtp = Ernie4_5_MTP(args)
    assert len(mtp.layers) == 1
    assert isinstance(mtp.layers[0].mlp, Ernie4_5_MLP)

    from vmlx_engine.native_mtp_prompt_priming import (
        capture_requested,
        drop_context,
        prepare_prompt,
    )

    dummy_model = SimpleNamespace(
        model_type="ernie4_5_moe",
        mtp=object(),
        mtp_forward=lambda *a, **k: None,
        make_mtp_cache=lambda: [],
        _vmlx_native_mtp_prompt_priming=True,
    )
    prepare_prompt(
        dummy_model,
        request_id="text:99",
        prompt_tokens=[1, 2, 3, 4],
        cached_tokens=0,
        prefix_cache=None,
    )
    assert capture_requested(dummy_model) is True
    drop_context(dummy_model)
    assert capture_requested(dummy_model) is False


def test_lilicorr_fused_conv_negative_strides_and_validation():
    """Fused 2-tap Metal grouped conv must handle negative strides bit-exactly and reject invalid inputs."""
    rng = np.random.default_rng(7)
    x = mx.array(rng.standard_normal((16, 64)), dtype=mx.bfloat16)
    delta = mx.array(rng.standard_normal((16, 2, 4)), dtype=mx.bfloat16)
    base = mx.array(rng.standard_normal((2, 64)), dtype=mx.bfloat16)

    # Negative-stride reversed views
    x_rev = x[::-1]
    d_rev = delta[::-1]
    b_rev = base[:, ::-1]

    # Reference computation via GroupedConv fallback (fused_metal=False)
    conv = GroupedConv.__new__(GroupedConv)
    conv.base_kernel = mx.stack([b_rev, b_rev], axis=0)
    conv.block = 8
    conv.taps = 2
    conv.gs = 16
    conv.fused_metal = False
    ref = conv._convolve(x_rev, d_rev, 0)
    mx.eval(ref)

    if mx.metal.is_available():
        got = draft_grouped_conv_2tap(x_rev, d_rev, b_rev, block=8, group_size=16)
        mx.eval(got)
        assert mx.array_equal(got, ref)

    with pytest.raises(ValueError, match="divisible"):
        draft_grouped_conv_2tap(x, delta, base, block=8, group_size=15)
    with pytest.raises(ValueError, match="bfloat16"):
        draft_grouped_conv_2tap(x.astype(mx.float32), delta, base, block=8, group_size=16)


def test_minimax_m3_sampler_greedy_contract_and_batch_is_greedy():
    """MiniMax-M3 sampler stamps temp/greedy contract and batch_is_greedy honors it."""
    s_greedy = make_minimax_m3_sampler(temp=0.0, seed=42)
    assert getattr(s_greedy, "_vmlx_is_greedy", False) is True
    assert getattr(s_greedy, "temp", None) == 0.0
    assert callable(getattr(s_greedy, "_vmlx_random_uniform", None))
    assert batch_is_greedy(SimpleNamespace(samplers=[s_greedy], fallback_sampler=None)) is True

    s_stoch = make_minimax_m3_sampler(temp=0.8, top_p=0.95, seed=42)
    assert getattr(s_stoch, "_vmlx_is_greedy", False) is False
    assert getattr(s_stoch, "temp", None) == 0.8
    assert batch_is_greedy(SimpleNamespace(samplers=[s_stoch], fallback_sampler=None)) is False


def test_single_batch_generator_prefill_token_context_no_duplication():
    """_prefill_full_and_sample must pass exact non-duplicated prompt tokens to logits processors."""
    seen_legacy = []
    seen_tail = []

    def legacy_proc(tokens_arr, logits):
        seen_legacy.append([int(x) for x in tokens_arr.tolist()])
        return logits

    def tail_proc(tail_view, logits):
        seen_tail.append(list(tail_view))
        return logits

    tail_proc._vmlx_accepts_token_view = True

    class _DummyM3Model:
        def __call__(self, inputs, cache=None):
            B, L = inputs.shape
            return mx.zeros((B, L, 16), dtype=mx.float32)

    gen = SingleBatchGenerator.__new__(SingleBatchGenerator)
    gen.model = _DummyM3Model()
    gen.prefill_step_size = 4
    gen.sampler = make_sampler(temp=0.0)
    gen._decode_stream = None
    gen._stream_context = contextlib.nullcontext
    gen._eval_on_stream = lambda *xs, **kw: (mx.eval(*xs) or xs)
    gen._submit_on_stream = lambda *xs, **kw: (mx.eval(*xs) or xs)
    gen._sync = lambda: None
    gen._m3_reserve_prefill = lambda cache, rows: True
    gen._m3_clear_each_chunk = lambda: False
    gen._m3_cache_rows = lambda cache: []
    gen._model_call = lambda chunk, req, lookahead=None: gen.model(mx.array([chunk], dtype=mx.int32))
    gen._logprobs_required = lambda req: False

    from vmlx_engine.utils.single_batch_generator import TokenBuffer

    req = _Request(
        uid=1,
        prompt_tokens=[10, 11, 12, 13, 14, 15],
        max_tokens=4,
        cache=[],
        sampler=gen.sampler,
        logits_processors=[tail_proc, legacy_proc],
        state_machine=None,
        matcher_state=None,
        context_tokens=[],
        token_context=TokenBuffer(),
    )
    gen._prefill_full_and_sample(req)
    assert seen_tail == [[10, 11, 12, 13, 14, 15]]
    assert seen_legacy == [[10, 11, 12, 13, 14, 15]]
    assert req.context_tokens == [10, 11, 12, 13, 14, 15]


def test_anthropic_stream_adapter_preserves_max_tokens_and_convert_auto_bits():
    """AnthropicStreamAdapter preserves finish_reason='length' -> stop_reason='max_tokens' and convert auto-defaults fixed mode bits."""
    adapter = AnthropicStreamAdapter(model="test-model", request_id="msg_1")
    adapter.process_chunk(
        "data: "
        + json.dumps(
            {
                "choices": [
                    {"delta": {"content": "hello"}, "finish_reason": None}
                ]
            }
        )
    )
    adapter.process_chunk(
        "data: "
        + json.dumps(
            {
                "choices": [
                    {"delta": {}, "finish_reason": "length"}
                ]
            }
        )
    )
    tail = "".join(adapter.finalize())
    assert '"stop_reason": "max_tokens"' in tail

    # Fixed MLX modes validate exact (bits, group_size) contracts
    _validate_mlx_quantization_contract("mxfp4", 4, 32)
    _validate_mlx_quantization_contract("nvfp4", 4, 16)
    _validate_mlx_quantization_contract("mxfp8", 8, 32)
    with pytest.raises(ValueError, match="requires --bits 4"):
        _validate_mlx_quantization_contract("mxfp4", 8, 32)
    with pytest.raises(ValueError, match="supports --group-size"):
        _validate_mlx_quantization_contract("affine", 4, 16)

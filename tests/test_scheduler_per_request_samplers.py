# SPDX-License-Identifier: Apache-2.0
"""Regression tests for per-request sampling isolation and PLD verify/re-insert (#234)."""

from __future__ import annotations

import inspect
import random
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.generate import BatchGenerator
from mlx_lm.models.cache import KVCache

from vmlx_engine.request import Request, RequestStatus, SamplingParams
from vmlx_engine.scheduler import Scheduler, SchedulerConfig
from vmlx_engine.text_mtp.lane import batch_is_greedy, batch_sampler


class _TinyConstantLogitsModel(nn.Module):
    """Minimal MLX model returning fixed per-token logits for real BatchGenerator tests."""

    def __init__(self, logits_row: list[float]):
        super().__init__()
        self._logits_row = mx.array(logits_row, dtype=mx.float32)

    def __call__(self, inputs: mx.array, cache=None):
        batch, seq = inputs.shape
        if cache is not None:
            k = mx.zeros((batch, 1, seq, 4), dtype=mx.float32)
            v = mx.zeros((batch, 1, seq, 4), dtype=mx.float32)
            for c in cache:
                c.update_and_fetch(k, v)
        return mx.broadcast_to(
            self._logits_row[None, None, :],
            (batch, seq, self._logits_row.shape[0]),
        )

    def make_cache(self):
        return [KVCache()]


class _DummyTrimmableCache:
    """Minimal trimmable cache compatible with mlx_lm.BatchGenerator and PLD."""

    def __init__(self):
        self.offset = 0
        self.keys = None
        self.values = None
        self.state = []

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        actual = min(n, self.offset)
        self.offset -= actual
        return actual

    @property
    def meta_state(self):
        return (self.offset,)

    @meta_state.setter
    def meta_state(self, value):
        self.offset = int(value[0])


class _DummyArrayCache:
    """Minimal non-trimmable ArraysCache stand-in for hybrid PLD rollback tests."""

    def __init__(self, state_val: float = 1.0):
        self.offset = 0
        self.cache = [mx.array([state_val], dtype=mx.float32)]

    def is_trimmable(self) -> bool:
        return False


class _RecordingBatchGenerator:
    """Stand-in BatchGenerator capturing every insert(...) call."""

    def __init__(self, *, fail_cached_once: bool = False):
        self.calls: list[dict] = []
        self.sampler = None
        self._next_uid = 1
        self._fail_cached_once = fail_cached_once

    def insert(
        self,
        prompts,
        max_tokens=None,
        caches=None,
        all_tokens=None,
        samplers=None,
        logits_processors=None,
        state_machines=None,
    ):
        self.calls.append(
            {
                "prompts": [list(p) for p in prompts],
                "max_tokens": list(max_tokens) if max_tokens is not None else None,
                "caches": caches,
                "all_tokens": [list(t) for t in all_tokens] if all_tokens is not None else None,
                "samplers": list(samplers) if samplers is not None else None,
                "logits_processors": logits_processors,
            }
        )
        if self._fail_cached_once and caches is not None:
            self._fail_cached_once = False
            raise RuntimeError("cache mismatch during insert")
        uid = self._next_uid
        self._next_uid += 1
        return [uid]


def _make_minimal_scheduler(*, max_num_seqs: int = 2, batch_generator=None) -> Scheduler:
    """Construct a bare Scheduler suitable for _schedule_waiting unit tests."""
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        enable_prefix_cache=False,
        enable_disk_cache=False,
        use_paged_cache=False,
    )
    scheduler.model = MagicMock()
    scheduler.tokenizer = MagicMock()
    scheduler.tokenizer.eos_token_ids = {999}
    scheduler.tokenizer.eos_token_id = 999
    scheduler._actual_tokenizer = scheduler.tokenizer
    scheduler.stop_tokens = {999}
    scheduler.waiting = deque()
    scheduler.running = {}
    scheduler.finished_req_ids = set()
    scheduler.request_id_to_uid = {}
    scheduler.uid_to_request_id = {}
    scheduler.batch_generator = batch_generator
    scheduler._current_sampler_params = None
    scheduler._uses_m3_msa_cache = False
    scheduler._uses_dsv4_cache = False
    scheduler._uses_dsv41_cache = False
    scheduler._uses_openpangu_cache = False
    scheduler._uses_glm5_next_cache = False
    scheduler._uses_zaya_cache = False
    scheduler._m3_aligned_prefix = False
    scheduler._is_hybrid = False
    scheduler._mixed_attention_cache_model = False
    scheduler._long_repetition_context = False
    scheduler._pld_spec_enabled = False
    scheduler._pld_spec_max_temp = 1.0
    scheduler._pld_num_drafts = 2
    scheduler._pld_ngram_indices = {}
    scheduler._pld_spec_attempts = 0
    scheduler._pld_spec_accepted = 0
    scheduler._pld_spec_wasted = 0
    scheduler._pld_win_attempts = 0
    scheduler._pld_win_accepted = 0
    scheduler._pld_win_full = 0
    scheduler._pld_win_zero = 0
    scheduler._pld_win_tokens = 0
    scheduler._pld_win_d0_skip = 0
    scheduler._pld_maybe_log_summary = lambda: None
    scheduler.memory_aware_cache = None
    scheduler.disk_cache = None
    scheduler.block_aware_cache = None
    scheduler._ssm_state_cache = None
    scheduler.paged_cache_manager = None
    scheduler.model_name = "test-model"
    scheduler.num_requests_processed = 0
    scheduler.total_prompt_tokens = 0
    scheduler._evict_cold_prefix_caches_if_needed = lambda: None
    scheduler._find_prefix_cache_match = lambda req: (None, 0)
    scheduler._prepare_prefix_cache_for_request = lambda req: (None, list(req.prompt_token_ids))
    scheduler._release_unusable_paged_hit = lambda req: None
    scheduler._dsv4_remaining_thinking_soft_cap = lambda req: None
    scheduler._register_request_logprobs_need = lambda uid, need: None
    scheduler._record_scheduled_cache_hit = lambda req: None
    return scheduler


def test_schedule_waiting_passes_distinct_per_request_samplers_for_unseeded_cobatched_requests():
    """Co-batched unseeded requests must each receive their own request-local sampler."""
    gen = _RecordingBatchGenerator()
    scheduler = _make_minimal_scheduler(max_num_seqs=2, batch_generator=gen)
    scheduler._current_sampler_params = (0.0, 1.0, 0.0, 0, 1.0)

    req_greedy = Request(
        request_id="req-greedy",
        prompt="greedy",
        prompt_token_ids=[1, 2, 3],
        sampling_params=SamplingParams(max_tokens=8, temperature=0.0),
    )
    req_stoch = Request(
        request_id="req-stoch",
        prompt="stoch",
        prompt_token_ids=[4, 5, 6],
        sampling_params=SamplingParams(
            max_tokens=8,
            temperature=1.35,
            top_p=0.55,
            min_p=0.08,
            top_k=7,
        ),
    )

    scheduler.waiting.append(req_greedy)
    scheduler._schedule_waiting()
    assert "req-greedy" in scheduler.running

    # Second unseeded request arrives while req-greedy is still running.
    scheduler.waiting.append(req_stoch)
    scheduler._schedule_waiting()
    assert "req-stoch" in scheduler.running
    assert len(gen.calls) == 2

    greedy_samplers = gen.calls[0]["samplers"]
    stoch_samplers = gen.calls[1]["samplers"]
    assert greedy_samplers is not None and len(greedy_samplers) == 1
    assert stoch_samplers is not None and len(stoch_samplers) == 1
    assert greedy_samplers[0] is not None
    assert stoch_samplers[0] is not None
    assert greedy_samplers[0] is not stoch_samplers[0]

    assert getattr(greedy_samplers[0], "temp", None) == 0.0
    assert getattr(greedy_samplers[0], "_vmlx_is_greedy", False) is True
    assert getattr(greedy_samplers[0], "_vmlx_greedy", False) is True

    assert getattr(stoch_samplers[0], "temp", None) == pytest.approx(1.35)
    assert getattr(stoch_samplers[0], "top_p", None) == pytest.approx(0.55)
    assert getattr(stoch_samplers[0], "min_p", None) == pytest.approx(0.08)
    assert getattr(stoch_samplers[0], "top_k", None) == 7


def test_real_batch_generator_cobatched_greedy_request_does_not_inherit_stochastic_fallback():
    """End-to-end with real mlx_lm.BatchGenerator: greedy request co-batched with high-temp request."""
    # Nearly flat logits where token 0 is strictly the unique argmax.
    vocab = 16
    logits_row = [1.0 - 0.005 * i for i in range(vocab)]
    model = _TinyConstantLogitsModel(logits_row)

    scheduler = _make_minimal_scheduler(max_num_seqs=2)
    scheduler.model = model

    req_stoch = Request(
        request_id="stoch-first",
        prompt="stoch",
        prompt_token_ids=[1, 2],
        sampling_params=SamplingParams(max_tokens=20, temperature=5.0, top_p=1.0, top_k=0),
    )
    req_greedy = Request(
        request_id="greedy-second",
        prompt="greedy",
        prompt_token_ids=[3, 4],
        sampling_params=SamplingParams(max_tokens=20, temperature=0.0),
    )

    scheduler.waiting.append(req_stoch)
    scheduler._schedule_waiting()
    assert isinstance(scheduler.batch_generator, BatchGenerator)

    # Schedule greedy unseeded request while stochastic request is active in the same BatchGenerator.
    scheduler.waiting.append(req_greedy)
    scheduler._schedule_waiting()

    greedy_uid = scheduler.request_id_to_uid["greedy-second"]
    stoch_uid = scheduler.request_id_to_uid["stoch-first"]
    emitted: dict[int, list[int]] = {greedy_uid: [], stoch_uid: []}

    for _ in range(30):
        prompt_resps, gen_resps = scheduler.batch_generator.next()
        if not prompt_resps and not gen_resps:
            break
        for resp in gen_resps:
            emitted[resp.uid].append(int(resp.token))

    assert len(emitted[greedy_uid]) == 20
    # Greedy request MUST pick argmax (token 0) every single step instead of inheriting temp=5.0.
    assert emitted[greedy_uid] == [0] * 20
    # Stochastic request still uses its own high-temperature sampler (not forced greedy).
    assert len(set(emitted[stoch_uid])) > 1


def test_schedule_waiting_cache_retry_preserves_unseeded_and_seeded_samplers():
    """Cache-error retry insert must pass and reuse the request-local sampler."""
    for seed in (None, 4242):
        gen = _RecordingBatchGenerator(fail_cached_once=True)
        scheduler = _make_minimal_scheduler(max_num_seqs=2, batch_generator=gen)
        scheduler._current_sampler_params = (0.0, 1.0, 0.0, 0, 1.0)
        dummy_layer = _DummyTrimmableCache()
        dummy_layer.offset = 2
        dummy_layer.keys = mx.zeros((1, 1, 2, 4), dtype=mx.float16)
        dummy_layer.values = mx.zeros((1, 1, 2, 4), dtype=mx.float16)
        dummy_layer.state = [dummy_layer.keys, dummy_layer.values]
        dummy_cache = [dummy_layer]
        scheduler._prepare_prefix_cache_for_request = (
            lambda req, c=dummy_cache: (c, list(req.prompt_token_ids))
        )

        req = Request(
            request_id=f"retry-seed-{seed}",
            prompt="retry",
            prompt_token_ids=[1, 2, 3],
            sampling_params=SamplingParams(max_tokens=6, temperature=0.7, top_k=5, seed=seed),
        )
        req.prompt_cache = dummy_cache
        req.cached_tokens = 2
        req.remaining_tokens = [3]
        scheduler.waiting.append(req)
        scheduler._schedule_waiting()

        assert len(gen.calls) == 2
        assert gen.calls[0]["caches"] is not None
        assert gen.calls[1]["caches"] is None
        first_sampler = gen.calls[0]["samplers"][0]
        second_sampler = gen.calls[1]["samplers"][0]
        assert first_sampler is not None
        assert second_sampler is first_sampler
        assert getattr(first_sampler, "temp", None) == pytest.approx(0.7)
        assert getattr(first_sampler, "top_k", None) == 5


def test_native_mtp_batch_helpers_see_per_request_sampler_for_unseeded_requests():
    """Even when BatchGenerator.fallback_sampler is stochastic, per-request sampler drives MTP greedy check."""
    scheduler = _make_minimal_scheduler(max_num_seqs=1)
    stoch_fallback = scheduler._build_sampler(SamplingParams(max_tokens=4, temperature=0.9, top_k=8))
    req_greedy = Request(
        request_id="mtp-greedy",
        prompt="mtp",
        prompt_token_ids=[1, 2],
        sampling_params=SamplingParams(max_tokens=4, temperature=0.0),
    )
    req_sampler = scheduler._request_sampler(req_greedy)

    fake_batch = SimpleNamespace(
        samplers=[req_sampler],
        fallback_sampler=stoch_fallback,
    )
    assert batch_sampler(fake_batch) is req_sampler
    assert batch_is_greedy(fake_batch) is True


class _FakePLDBatchGenerator:
    """Minimal MLLM-like BatchGenerator exposing active_batch, remove(), and insert()."""

    def __init__(self, uid: int, forward_logprobs: mx.array, kv_cache: list):
        self.active_batch = SimpleNamespace(
            uids=[uid],
            logprobs=[forward_logprobs],
        )
        self._kv_cache = kv_cache
        self.insert_calls: list[dict] = []
        self._next_uid = uid + 1

    def remove(self, uids, return_prompt_caches: bool = False):
        uid = uids[0]
        return {uid: self._kv_cache}

    def insert(
        self,
        prompts,
        max_tokens=None,
        caches=None,
        all_tokens=None,
        samplers=None,
        logits_processors=None,
        state_machines=None,
    ):
        self.insert_calls.append(
            {
                "prompts": [list(p) for p in prompts],
                "max_tokens": list(max_tokens) if max_tokens is not None else None,
                "caches": caches,
                "all_tokens": [list(t) for t in all_tokens] if all_tokens is not None else None,
                "samplers": list(samplers) if samplers is not None else None,
                "logits_processors": logits_processors,
            }
        )
        uid = self._next_uid
        self._next_uid += 1
        return [uid]


def _setup_pld_case(
    *,
    sampling_params: SamplingParams,
    forward_logprobs: mx.array,
    verify_logits: mx.array | None,
    hybrid: bool = False,
    raise_on_forward: bool = False,
):
    """Build a Scheduler + Request positioned right before _try_speculative_decode."""
    # Prompt has repeated n-gram [1, 2, 3, 4, 5], output ends with [1, 2] so drafts = [3, 4].
    prompt = [1, 2, 3, 4, 5, 6]
    output = [1, 2]
    req = Request(
        request_id="pld-req",
        prompt="pld",
        prompt_token_ids=prompt,
        sampling_params=sampling_params,
    )
    req.status = RequestStatus.RUNNING
    req.output_token_ids = list(output)

    kv_cache = [_DummyTrimmableCache()]
    kv_cache[0].offset = len(prompt) + len(output)
    if hybrid:
        kv_cache.append(_DummyArrayCache(state_val=7.0))

    gen = _FakePLDBatchGenerator(uid=10, forward_logprobs=forward_logprobs, kv_cache=kv_cache)
    scheduler = _make_minimal_scheduler(max_num_seqs=2, batch_generator=gen)
    scheduler._pld_spec_enabled = True
    scheduler._pld_spec_max_temp = 1.5
    scheduler._pld_num_drafts = 2
    scheduler.request_id_to_uid["pld-req"] = 10
    scheduler.uid_to_request_id[10] = "pld-req"

    def _fake_model(verify_input, cache=None):
        if raise_on_forward:
            raise RuntimeError("synthetic verify forward failure")
        if cache is not None:
            for c in cache:
                c.offset += int(verify_input.shape[1])
                if not c.is_trimmable():
                    c.cache = [mx.array([99.0], dtype=mx.float32)]
        return verify_logits

    scheduler.model = _fake_model
    return scheduler, req, gen


@pytest.mark.parametrize("seed", [None, 777])
def test_pld_reinsert_sites_pass_per_request_sampler_and_logits_processors(seed):
    """All 3 PLD re-insert sites (hybrid reject, pure-KV accept, emergency finally) preserve sampler & processors."""
    vocab = 10
    # forward_logprobs strongly prefers d0=3
    fwd_lp = mx.full((vocab,), -20.0, dtype=mx.float32)
    fwd_lp = fwd_lp.at[3].add(20.0)
    fwd_lp = fwd_lp - mx.logsumexp(fwd_lp)

    # Pure-KV full accept: logits[0, 0] prefers d1=4, logits[0, 1] prefers bonus=5
    accept_logits = mx.zeros((1, 2, vocab), dtype=mx.float32)
    accept_logits = accept_logits.at[0, 0, 4].add(12.0)
    accept_logits = accept_logits.at[0, 1, 5].add(12.0)

    # Hybrid partial reject: logits[0, 0] rejects d1=4 (prefers 7 instead)
    reject_logits = mx.zeros((1, 2, vocab), dtype=mx.float32)
    reject_logits = reject_logits.at[0, 0, 7].add(12.0)
    reject_logits = reject_logits.at[0, 1, 8].add(12.0)

    params = SamplingParams(
        max_tokens=16,
        temperature=0.0,
        seed=seed,
        repetition_penalty=1.2,
        logit_bias={9: 0.5},
    )

    # Site #3: Hybrid partial reject
    sched_h, req_h, gen_h = _setup_pld_case(
        sampling_params=params,
        forward_logprobs=fwd_lp,
        verify_logits=reject_logits,
        hybrid=True,
    )
    out_h = sched_h._try_speculative_decode("pld-req", req_h, 2)
    assert out_h == [3]
    assert len(gen_h.insert_calls) == 1
    call_h = gen_h.insert_calls[0]
    assert call_h["samplers"] == [sched_h._request_sampler(req_h)]
    assert call_h["samplers"][0] is not None
    assert call_h["logits_processors"] is not None and len(call_h["logits_processors"][0]) == 2
    assert call_h["all_tokens"] == [list(req_h.prompt_token_ids) + list(req_h.output_token_ids)]

    # Site #4: Pure-KV full accept
    sched_kv, req_kv, gen_kv = _setup_pld_case(
        sampling_params=params,
        forward_logprobs=fwd_lp,
        verify_logits=accept_logits,
        hybrid=False,
    )
    out_kv = sched_kv._try_speculative_decode("pld-req", req_kv, 2)
    assert out_kv == [3, 4, 5]
    assert len(gen_kv.insert_calls) == 1
    call_kv = gen_kv.insert_calls[0]
    assert call_kv["samplers"] == [sched_kv._request_sampler(req_kv)]
    assert call_kv["samplers"][0] is not None
    assert call_kv["logits_processors"] is not None and len(call_kv["logits_processors"][0]) == 2
    assert call_kv["all_tokens"] == [
        list(req_kv.prompt_token_ids) + list(req_kv.output_token_ids) + [3, 4]
    ]

    # Site #5: Emergency finally re-insert after verify forward failure
    sched_em, req_em, gen_em = _setup_pld_case(
        sampling_params=params,
        forward_logprobs=fwd_lp,
        verify_logits=None,
        hybrid=False,
        raise_on_forward=True,
    )
    out_em = sched_em._try_speculative_decode("pld-req", req_em, 2)
    assert out_em == []
    assert len(gen_em.insert_calls) == 1
    call_em = gen_em.insert_calls[0]
    assert call_em["prompts"] == [[2]]
    assert call_em["samplers"] == [sched_em._request_sampler(req_em)]
    assert call_em["samplers"][0] is not None
    assert call_em["logits_processors"] is not None and len(call_em["logits_processors"][0]) == 2
    # Emergency re-insert feeds last_token=2, so all_tokens holds tokens prior to last_token.
    assert call_em["all_tokens"] == [
        (list(req_em.prompt_token_ids) + list(req_em.output_token_ids))[:-1]
    ]


def test_pld_seeded_stochastic_verification_is_deterministic_independent_of_global_random():
    """Seeded PLD verify & hybrid rollback must use request-local RNG/sampler, not global random."""
    vocab = 16
    # Moderate probabilities so acceptance coin flips & bonus sampling are genuinely stochastic.
    fwd_logits = mx.array([0.0] * vocab, dtype=mx.float32)
    fwd_logits = fwd_logits.at[3].add(1.8)
    fwd_lp = fwd_logits - mx.logsumexp(fwd_logits)

    verify_logits = mx.zeros((1, 2, vocab), dtype=mx.float32)
    verify_logits = verify_logits.at[0, 0, 4].add(0.4)
    verify_logits = verify_logits.at[0, 1, 5].add(0.4)

    def _run_once(*, hybrid: bool, seed: int, global_seed: int):
        random.seed(global_seed)
        params = SamplingParams(
            max_tokens=16,
            temperature=0.85,
            top_p=0.95,
            top_k=8,
            seed=seed,
        )
        sched, req, _ = _setup_pld_case(
            sampling_params=params,
            forward_logprobs=fwd_lp,
            verify_logits=verify_logits,
            hybrid=hybrid,
        )
        return sched._try_speculative_decode("pld-req", req, 2)

    # Pure-KV path: same request seed + wildly different global random seeds -> identical results.
    for test_seed in (101, 202, 303, 404, 505):
        r1 = _run_once(hybrid=False, seed=test_seed, global_seed=1)
        r2 = _run_once(hybrid=False, seed=test_seed, global_seed=987654321)
        assert r1 == r2

    # Hybrid path: same request seed + different global random seeds -> identical results.
    for test_seed in (101, 202, 303, 404, 505):
        h1 = _run_once(hybrid=True, seed=test_seed, global_seed=7)
        h2 = _run_once(hybrid=True, seed=test_seed, global_seed=123456789)
        assert h1 == h2


def test_pld_verification_applies_logits_processors_without_double_applying_forward_logprobs():
    """PLD verify applies repetition_penalty & logit_bias to raw verify logits, not twice to forward_logprobs."""
    vocab = 10
    # forward_logprobs is ALREADY processed by BatchGenerator; d0=3 is argmax even though
    # logit_bias gives token 3 a strong negative bias (if double-applied, d0 would be rejected!).
    fwd_lp = mx.full((vocab,), -10.0, dtype=mx.float32)
    fwd_lp = fwd_lp.at[3].add(10.0)
    fwd_lp = fwd_lp - mx.logsumexp(fwd_lp)

    # Raw verify logits without processors:
    # - pos 0 (predicts d1): raw argmax is 4 (+2.0), runner-up is 8 (+1.0)
    # - pos 1 (predicts bonus): raw argmax is 2 (+3.0, which is in generated output [1, 2]!), runner-up is 7 (+2.0)
    raw_verify_logits = mx.zeros((1, 2, vocab), dtype=mx.float32)
    raw_verify_logits = raw_verify_logits.at[0, 0, 4].add(2.0)
    raw_verify_logits = raw_verify_logits.at[0, 0, 8].add(1.0)
    raw_verify_logits = raw_verify_logits.at[0, 1, 2].add(3.0)
    raw_verify_logits = raw_verify_logits.at[0, 1, 7].add(2.0)

    # 1. Repetition penalty penalizes generated token 2 (3.0 / 2.0 = 1.5 < 2.0) so bonus flips 2 -> 7,
    #    while d0=3 is accepted from forward_logprobs without double-penalizing it.
    params_rep = SamplingParams(
        max_tokens=16,
        temperature=0.0,
        repetition_penalty=2.0,
        logit_bias={3: -50.0},
    )
    sched_rep, req_rep, _ = _setup_pld_case(
        sampling_params=params_rep,
        forward_logprobs=fwd_lp,
        verify_logits=raw_verify_logits,
    )
    # pos 0 accepts d1=4 (not penalized), pos 1 picks bonus=7 (token 2 penalized below 7).
    assert sched_rep._try_speculative_decode("pld-req", req_rep, 2) == [3, 4, 7]

    # 2. Positive logit_bias on token 8 (+5.0) overrides raw argmax 4 at pos 0 -> rejects d1=4 and emits bonus=8.
    params_bias = SamplingParams(
        max_tokens=16,
        temperature=0.0,
        logit_bias={8: 5.0},
    )
    sched_bias, req_bias, _ = _setup_pld_case(
        sampling_params=params_bias,
        forward_logprobs=fwd_lp,
        verify_logits=raw_verify_logits,
    )
    assert sched_bias._try_speculative_decode("pld-req", req_bias, 2) == [3, 8]

    # 3. Stochastic mode: strong logit_bias on token 9 (+30.0) steers bonus sample to token 9.
    params_stoch = SamplingParams(
        max_tokens=16,
        temperature=0.7,
        top_k=4,
        seed=42,
        logit_bias={9: 30.0},
    )
    sched_stoch, req_stoch, _ = _setup_pld_case(
        sampling_params=params_stoch,
        forward_logprobs=fwd_lp,
        verify_logits=raw_verify_logits,
    )
    out_stoch = sched_stoch._try_speculative_decode("pld-req", req_stoch, 2)
    assert out_stoch == [3, 9]


def test_create_batch_generator_removes_unused_logits_processors_block():
    """_create_batch_generator should not construct and discard an unused logits_processors local."""
    create_src = inspect.getsource(Scheduler._create_batch_generator)
    assert "make_logits_processors(" not in create_src
    req_proc_src = inspect.getsource(Scheduler._request_logits_processors)
    assert "rep_context_size = 512 if self._long_repetition_context else 20" in req_proc_src

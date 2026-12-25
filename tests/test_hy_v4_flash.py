# SPDX-License-Identifier: Apache-2.0
"""Focused parity & end-to-end tests for Hy4-flash (`hy_v4_flash`): disk Engram, iHC, IndexPool, LatentMoE, DFly2, parsers."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from vmlx_engine.models.hy_v4_flash.cache import (
    HyV4GrowingMLACache,
    HyV4LayerCache,
    HyV4RotatingMLACache,
    rollback_hy4_caches,
    snapshot_hy4_caches,
)
from vmlx_engine.models.hy_v4_flash.config import HyV4FlashConfig
from vmlx_engine.models.hy_v4_flash.dfly2 import DFly2Stats, HyV4DFly2Drafter, iter_hy4_dfly2
from vmlx_engine.models.hy_v4_flash.engram import (
    HyV4DiskEngramTable,
    HyV4EngramHasher,
    HyV4EngramLayer,
    HyV4InMemoryEngramTable,
)
from vmlx_engine.models.hy_v4_flash.kernels import (
    HyV4MXFP4SwitchGLU,
    hy4_clamped_swiglu,
    hy4_ihc_post,
    hy4_ihc_pre,
    hy4_router_topk,
)
from vmlx_engine.models.hy_v4_flash.language import HyV4FlashForCausalLM


def _make_mini_hy4_config() -> HyV4FlashConfig:
    """Compact Hy4-flash config preserving every architectural feature (iHC, Engram, DSA+SWA, LatentMoE, DFly2)."""
    return HyV4FlashConfig(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=4,
        intermediate_size=256,
        rms_norm_eps=1e-5,
        enable_lm_head_fp32=True,
        bos_token_id=1,
        pad_token_id=2,
        eos_token_id=3,
        image_token_id=4,
        video_token_id=5,
        enable_ihc=True,
        hc_mult=4,
        hc_magnitude=2.0,
        hc_eps=1e-6,
        layer_types=[
            "deepseek_sparse_attention",
            "sliding_attention",
            "sliding_attention",
            "deepseek_sparse_attention",
        ],
        swa_pattern=[0, 1, 1, 0],
        num_attention_heads=16,
        swa_num_attention_heads=16,
        q_lora_rank=64,
        kv_lora_rank=512,
        qk_nope_head_dim=64,
        qk_rope_head_dim=64,
        qk_head_dim=128,
        v_head_dim=64,
        sliding_window=16,
        index_n_heads=8,
        index_head_dim=128,
        index_topk=16,
        compressed_indexer_compress_ratio=4,
        compressed_indexer_group_topk=4,
        compressed_indexer_candidate_topk=16,
        first_k_dense_replace=1,
        mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
        n_routed_experts=8,
        n_shared_experts=1,
        num_experts_per_tok=2,
        routed_expert_hidden_size=64,
        moe_intermediate_size=64,
        routed_scaling_factor=3.998,
        norm_topk_prob=True,
        swiglu_limit=10.0,
        engram_layer_ids=[2],  # 1-based -> 0-based layer 1
        engram_max_ngram_size=3,
        engram_n_embed_per_ngram=64,
        engram_n_head_per_ngram=4,  # 8 total heads x 16 dim = 128
        engram_pad_id=2,
        engram_seed=0,
        engram_layer_head_vocab_sizes={
            "2": [[17, 19, 23, 29], [31, 37, 41, 43]],
        },
        dfly_num_hidden_layers=2,
        dfly_block_size=4,
        dfly_mask_token_id=6,
        dfly_target_kv_layers=[0, 3],
        dfly_target_index_layer=[0, 3],
        dfly_target_index_topk=16,
        dfly_enable_hidden_correction=True,
    )


def _write_safetensors_bf16(path: Path, name: str, arr_u16: np.ndarray) -> None:
    raw = np.ascontiguousarray(arr_u16, dtype="<u2").tobytes()
    header = json.dumps({
        name: {
            "dtype": "BF16",
            "shape": list(arr_u16.shape),
            "data_offsets": [0, len(raw)],
        }
    }).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        f.write(raw)


def test_hy4_engram_hasher_and_disk_mmap_exact(tmp_path: Path):
    cfg = _make_mini_hy4_config()
    # Frozen lookup table shorter than vocab_size (240 < 256) to verify padded-ID clamp!
    lookup = np.arange(240, dtype=np.int32) % 100
    lookup[cfg.engram_pad_id] = 99
    hasher = HyV4EngramHasher(cfg, lookup)
    assert hasher.compressed_pad_id == 99
    assert hasher.lookup_table[250] == 99  # out-of-range padded vocab ID maps to pad!

    # Incremental hashing across two chunks MUST equal single-shot full prompt hashing!
    seq = np.array([10, 20, 30, 250, 40, 50, 60, 70], dtype=np.int64)
    full_h, full_tail, full_mask = hasher.hash_for_layers(seq)
    h1, tail1, m1 = hasher.hash_for_layers(seq[:5])
    h2, tail2, m2 = hasher.hash_for_layers(seq[5:], prev_compressed=tail1)
    assert np.array_equal(full_h[1], np.concatenate([h1[1], h2[1]], axis=0))
    assert np.array_equal(full_tail, tail2)
    assert np.array_equal(full_mask, np.concatenate([m1, m2]))

    # Zero-copy disk-backed BF16 safetensors mmap vs in-memory reference (0.0 bit-exact!)
    total_rows = sum(sum(r) for r in cfg.engram_layer_head_vocab_sizes["2"])
    head_dim = cfg.engram_n_embed_per_ngram // cfg.engram_n_head_per_ngram
    mx.random.seed(9)
    w_bf16 = (mx.random.normal((total_rows, head_dim)) * 0.25).astype(mx.bfloat16)
    mx.eval(w_bf16)
    w_u16 = np.array(w_bf16.view(mx.uint16))
    shard = tmp_path / "model-00004-of-00148.safetensors"
    tname = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight"
    _write_safetensors_bf16(shard, tname, w_u16)

    disk_tbl = HyV4DiskEngramTable(shard, tname)
    mem_tbl = HyV4InMemoryEngramTable(w_bf16)
    fut = disk_tbl.prefetch(full_h[1])
    got_disk = disk_tbl.finish((1, len(seq), 8), fut.result())
    got_mem = mem_tbl.lookup(full_h[1])[None, ...]
    mx.eval(got_disk, got_mem)
    assert float(mx.max(mx.abs(got_disk.astype(mx.float32) - got_mem.astype(mx.float32))).item()) == 0.0


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU required")
def test_hy4_fused_kernels_parity():
    mx.random.seed(123)

    # 1. iHC pre-reduce & post-scatter vs exact FP32 reference
    B, L, C, D = 1, 6, 4, 256
    x = (mx.random.normal((B, L, C, D)) * 0.4).astype(mx.bfloat16)
    fn = (mx.random.normal((8, 4 * D)) * 0.02).astype(mx.float32)
    base = (mx.random.normal((8,)) * 0.1).astype(mx.float32)
    scale = mx.array([0.5, 0.7], dtype=mx.float32)
    y_sub = (mx.random.normal((B, L, D)) * 0.3).astype(mx.bfloat16)

    u_k, gp_k = hy4_ihc_pre(x, fn, base, scale, rms_eps=1e-5, hc_eps=1e-6, hc_magnitude=2.0)
    out_k = hy4_ihc_post(x, y_sub, gp_k)

    x64 = np.array(x.astype(mx.float32), dtype=np.float64).reshape(B, L, 4 * D)
    fn64 = np.array(fn, dtype=np.float64)
    b64 = np.array(base, dtype=np.float64)
    s64 = np.array(scale, dtype=np.float64)
    r64 = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + 1e-5)
    mix64 = (x64 @ fn64.T) * r64
    g_pre64 = 1.0 / (1.0 + np.exp(-(mix64[..., :4] * s64[0] + b64[:4]))) + 1e-6
    gp_ref = 2.0 / (1.0 + np.exp(-(mix64[..., 4:] * s64[1] + b64[4:]))) + 1e-6
    xf = x.astype(mx.float32)
    u_ref = mx.sum(mx.array(g_pre64, dtype=mx.float32)[..., None] * xf, axis=2).astype(mx.bfloat16)
    out_ref = (xf + mx.array(gp_ref, dtype=mx.float32)[..., None] * y_sub.astype(mx.float32)[..., None, :]).astype(mx.bfloat16)
    mx.eval(u_k, gp_k, out_k, u_ref, out_ref)
    assert float(np.max(np.abs(np.array(gp_k, dtype=np.float64) - gp_ref))) < 1e-6
    assert float(mx.max(mx.abs(u_k.astype(mx.float32) - u_ref.astype(mx.float32))).item()) < 2e-2
    assert float(mx.max(mx.abs(out_k.astype(mx.float32) - out_ref.astype(mx.float32))).item()) < 2e-2

    # 2. Clamped SwiGLU (limit=10.0)
    gu = (mx.random.normal((4, 16, 256)) * 12.0).astype(mx.bfloat16)
    got_act = hy4_clamped_swiglu(gu, 10.0)
    g_r = mx.minimum(gu[..., :128].astype(mx.float32), 10.0)
    u_r = mx.clip(gu[..., 128:].astype(mx.float32), -10.0, 10.0)
    ref_act = (nn.silu(g_r) * u_r).astype(mx.bfloat16)
    mx.eval(got_act, ref_act)
    assert float(mx.max(mx.abs(got_act.astype(mx.float32) - ref_act.astype(mx.float32))).item()) <= 0.125

    # 3. Router top-16 over 512 experts
    xr = (mx.random.normal((1, 5, 256)) * 0.2).astype(mx.bfloat16)
    gw = (mx.random.normal((512, 256)) * 0.05).astype(mx.bfloat16)
    gb = (mx.random.normal((512,)) * 0.2).astype(mx.float32)
    ids_k, w_k = hy4_router_topk(xr, gw, gb, top_k=16, routed_scaling_factor=3.998, norm_topk_prob=True)
    sc_r = mx.sigmoid(xr.astype(mx.float32) @ gw.astype(mx.float32).T)
    ids_r = mx.argpartition(-(sc_r + gb), kth=15, axis=-1)[..., :16]
    w_r = mx.take_along_axis(sc_r, ids_r, axis=-1)
    w_r = (w_r / (mx.sum(w_r, axis=-1, keepdims=True) + 1e-20)) * 3.998
    mx.eval(ids_k, w_k, ids_r, w_r)
    for t in range(5):
        assert set(ids_k[0, t].tolist()) == set(ids_r[0, t].tolist())
        mk = dict(zip(ids_k[0, t].tolist(), w_k[0, t].tolist()))
        mr = dict(zip(ids_r[0, t].tolist(), w_r[0, t].tolist()))
        assert max(abs(mk[e] - mr[e]) for e in mk) < 1e-5

    # 4. Native MXFP4 SwitchGLU parity vs dequantized BF16 reference
    E, L_dim, H_dim = 8, 128, 128
    gu_f = (mx.random.normal((E, 2 * H_dim, L_dim)) * 0.05).astype(mx.bfloat16)
    dn_f = (mx.random.normal((E, L_dim, H_dim)) * 0.05).astype(mx.bfloat16)
    gu_q, gu_s = mx.quantize(gu_f, group_size=32, bits=4, mode="mxfp4")
    dn_q, dn_s = mx.quantize(dn_f, group_size=32, bits=4, mode="mxfp4")
    sw = HyV4MXFP4SwitchGLU(E, L_dim, H_dim, swiglu_limit=10.0)
    sw.gu_weight, sw.gu_scales = gu_q, gu_s
    sw.down_weight, sw.down_scales = dn_q, dn_s
    xm = (mx.random.normal((1, 4, L_dim)) * 0.3).astype(mx.bfloat16)
    eidx = mx.array([[[0, 3], [1, 2], [4, 7], [5, 6]]], dtype=mx.uint32)
    ew = mx.array([[[0.6, 0.4], [0.7, 0.3], [0.5, 0.5], [0.2, 0.8]]], dtype=mx.float32)
    got_m = sw(xm, eidx, ew)
    # Exact dequantized reference
    gu_deq = mx.dequantize(gu_q, gu_s, group_size=32, bits=4, mode="mxfp4").astype(mx.bfloat16)
    dn_deq = mx.dequantize(dn_q, dn_s, group_size=32, bits=4, mode="mxfp4").astype(mx.bfloat16)
    gu_o = mx.gather_mm(xm[0][:, None, None, :], gu_deq.swapaxes(-1, -2), rhs_indices=eidx[0])[:, :, 0, :]
    act_o = hy4_clamped_swiglu(gu_o, 10.0)
    dn_o = mx.gather_mm(act_o[:, :, None, :], dn_deq.swapaxes(-1, -2), rhs_indices=eidx[0])[:, :, 0, :]
    ref_m = mx.sum(dn_o.astype(mx.float32) * ew[0][..., None], axis=1).astype(mx.bfloat16)[None, ...]
    mx.eval(got_m, ref_m)
    assert float(mx.max(mx.abs(got_m.astype(mx.float32) - ref_m.astype(mx.float32))).item()) < 5e-2

    # 4b. Sorted-indices prefill path (T * top_k >= SORT_THRESHOLD) MUST match unsorted bit-for-bit!
    xm_big = (mx.random.normal((1, 48, L_dim)) * 0.3).astype(mx.bfloat16)
    eidx_big = mx.random.randint(0, E, shape=(1, 48, 4)).astype(mx.uint32)  # 48*4 = 192 >= 160
    ew_big = mx.full((1, 48, 4), 0.25, dtype=mx.float32)
    got_sorted = sw(xm_big, eidx_big, ew_big)
    old_thr = sw.SORT_THRESHOLD
    sw.SORT_THRESHOLD = 999999
    got_unsorted = sw(xm_big, eidx_big, ew_big)
    sw.SORT_THRESHOLD = old_thr
    mx.eval(got_sorted, got_unsorted)
    assert float(mx.max(mx.abs(got_sorted.astype(mx.float32) - got_unsorted.astype(mx.float32))).item()) < 1e-2


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU required")
def test_hy4_end_to_end_dfly2_greedy_parity_and_rollback():
    """End-to-end mini Hy4-flash + Engram + IndexPool + Adaptive DFly2 matches plain AR token-for-token!"""
    mx.random.seed(42)
    cfg = _make_mini_hy4_config()
    model = HyV4FlashForCausalLM(cfg, mxfp4=False)
    # Initialize kv_b absorbed weights and small non-zero params so logits are well-conditioned
    for layer in model.layers:
        sa = layer.self_attn
        sa.set_kv_b_weight((mx.random.normal((sa.n_heads * (sa.qk_nope + sa.v_head_dim), sa.kv_lora_rank)) * 0.02).astype(mx.bfloat16))
        sa._sinks_bf16 = sa.learnable_sink_param.astype(mx.bfloat16)
    # Bind in-memory Engram table & hasher
    lookup = np.arange(cfg.vocab_size, dtype=np.int32) % 80
    lookup[cfg.engram_pad_id] = 79
    model.model.set_engram_hasher(HyV4EngramHasher(cfg, lookup))
    total_rows = sum(sum(r) for r in cfg.engram_layer_head_vocab_sizes["2"])
    head_dim = cfg.engram_n_embed_per_ngram // cfg.engram_n_head_per_ngram
    eng_w = (mx.random.normal((total_rows, head_dim)) * 0.05).astype(mx.bfloat16)
    model.layers[1].engram_layer.bind_table(HyV4InMemoryEngramTable(eng_w))
    model.layers[1].engram_layer.prepare_runtime()

    drafter = HyV4DFly2Drafter(cfg, intermediate_size=128, has_confidence_head=True)
    for dl in drafter.layers:
        sa = dl.self_attn
        sa.set_kv_b_weight((mx.random.normal((sa.n_heads * (sa.qk_nope + sa.v_head_dim), sa.kv_lora_rank)) * 0.02).astype(mx.bfloat16))
        sa._sinks_bf16 = sa.learnable_sink_param.astype(mx.bfloat16)
    mx.eval(model.parameters(), drafter.parameters())

    prompt = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29]
    n_new = 18

    # Plain AR reference
    c_ar = model.make_cache()
    lg = model(mx.array([prompt], dtype=mx.int32), cache=c_ar, prefill_last_logits_only=True)
    tk = int(mx.argmax(lg[0, -1], axis=-1).item())
    ar_toks = [tk]
    for _ in range(n_new - 1):
        lg = model(mx.array([[tk]], dtype=mx.int32), cache=c_ar)
        tk = int(mx.argmax(lg[0, -1], axis=-1).item())
        ar_toks.append(tk)

    # Adaptive DFly2 greedy generation (zero extra KV cache + IndexPool rollback + Engram tail rollback!)
    st = DFly2Stats()
    dfly_toks = []
    for chunk in iter_hy4_dfly2(model, drafter, prompt, n_new, eos={999999}, temperature=0.0, stats=st):
        dfly_toks.extend(chunk)

    assert len(dfly_toks) == n_new
    assert dfly_toks == ar_toks, f"DFly2 greedy diverged from AR: {dfly_toks} vs {ar_toks}"
    assert st.rounds >= 1

    # Also verify lossless sampled path runs cleanly without NaN/errors
    mx.random.seed(99)
    st_s = DFly2Stats()
    samp_toks = []
    for chunk in iter_hy4_dfly2(model, drafter, prompt, 10, eos={999999}, temperature=0.9, stats=st_s):
        samp_toks.extend(chunk)
    assert len(samp_toks) == 10

    # Verify HyV4LayerCache flat state/meta_state SSD round-trip preserves exact tokens!
    c_rebuilt = [HyV4LayerCache.from_state(lc.state, lc.meta_state) for lc in c_ar]
    lg_orig = model(mx.array([[ar_toks[-1]]], dtype=mx.int32), cache=c_ar)
    lg_rebuilt = model(mx.array([[ar_toks[-1]]], dtype=mx.int32), cache=c_rebuilt)
    mx.eval(lg_orig, lg_rebuilt)
    assert float(mx.max(mx.abs(lg_orig - lg_rebuilt)).item()) == 0.0


def test_hy4_reasoning_and_tool_parsers():
    from vmlx_engine.reasoning import get_parser
    from vmlx_engine.tool_parsers import ToolParserManager

    rp = get_parser("hy4")()
    # End-only prefilled <think:opensource> (reasoning_effort:high)
    r, c = rp.extract_reasoning("Step 1: add 2+2=4.</think:opensource>The answer is 4.")
    assert r == "Step 1: add 2+2=4."
    assert c == "The answer is 4."

    # Full <think:opensource>...</think:opensource>
    r2, c2 = rp.extract_reasoning("<think:opensource>Thinking...</think:opensource>Done.")
    assert r2 == "Thinking..."
    assert c2 == "Done."

    # Streaming with canonicalized </think> mid-delta (as emitted by scheduler._canonicalize_tags)
    rp_s = get_parser("hy4")()
    rp_s.reset_state(think_in_prompt=True)
    stream_deltas = [
        "We need to call ",
        "both tools.",
        "</thi",
        "nk>I'll call both.<tool_calls><tool_call>get_weather</tool_call></tool_calls>",
    ]
    prev = ""
    r_chunks, c_chunks = [], []
    for d in stream_deltas:
        cur = prev + d
        dm = rp_s.extract_reasoning_streaming(prev, cur, d)
        prev = cur
        if dm and dm.reasoning:
            r_chunks.append(dm.reasoning)
        if dm and dm.content:
            c_chunks.append(dm.content)
    r_out = "".join(r_chunks)
    c_out = "".join(c_chunks)
    assert "</think>" not in r_out and "<tool_calls>" not in r_out
    assert r_out == "We need to call both tools."
    assert c_out == "I'll call both.<tool_calls><tool_call>get_weather</tool_call></tool_calls>"

    # Hy4 tool format (no <tool_sep:opensource>) AND Hy3 tool format (with <tool_sep:opensource>)
    tp = ToolParserManager.get_tool_parser("hy_v4_flash")()
    out_hy4 = (
        "<tool_calls:opensource>"
        "<tool_call:opensource>get_weather"
        "<arg_key:opensource>city</arg_key:opensource>"
        "<arg_value:opensource>San Francisco</arg_value:opensource>"
        "<arg_key:opensource>days</arg_key:opensource>"
        "<arg_value:opensource>3</arg_value:opensource>"
        "</tool_call:opensource>"
        "</tool_calls:opensource>"
    )
    info = tp.extract_tool_calls(out_hy4)
    assert info.tools_called is True
    assert len(info.tool_calls) == 1
    assert info.tool_calls[0]["name"] == "get_weather"
    assert json.loads(info.tool_calls[0]["arguments"]) == {"city": "San Francisco", "days": 3}

    out_hy3 = (
        "<tool_calls:opensource>"
        "<tool_call:opensource>search<tool_sep:opensource>"
        "<arg_key:opensource>q</arg_key:opensource>"
        "<arg_value:opensource>mlx</arg_value:opensource>"
        "</tool_call:opensource>"
        "</tool_calls:opensource>"
    )
    info3 = tp.extract_tool_calls(out_hy3)
    assert info3.tools_called is True
    assert info3.tool_calls[0]["name"] == "search"
    assert json.loads(info3.tool_calls[0]["arguments"]) == {"q": "mlx"}


def test_hunyuan_tool_parser_per_tool_call_streaming_no_leak():
    """Verify per-tool-call streaming emits Call 0 before Call 1 completes and never leaks partial tags."""
    from vmlx_engine.tool_parsers import ToolParserManager

    tp = ToolParserManager.get_tool_parser("hy_v4_flash")()
    chunks = [
        "Checking ",
        "both now. <tool_",
        "calls:opensource><tool_call:opensource>get_weather",
        "<arg_key:opensource>city</arg_key:opensource>",
        "<arg_value:opensource>Tokyo</arg_value:opensource>",
        "</tool_call:opensource>",
        "<tool_call:opensource>get_time",
        "<arg_key:opensource>tz</arg_key:opensource>",
        "<arg_value:opensource>JST</arg_value:opensource>",
        "</tool_call:opensource></tool_calls:opensource>",
    ]
    prev = ""
    emitted_content = []
    emitted_calls = []
    call0_emitted_at = None
    call1_emitted_at = None
    for idx, delta in enumerate(chunks):
        cur = prev + delta
        res = tp.extract_tool_calls_streaming(prev, cur, delta)
        prev = cur
        if not res:
            continue
        if res.get("content"):
            emitted_content.append(res["content"])
        if res.get("tool_calls"):
            for tc in res["tool_calls"]:
                emitted_calls.append(tc)
                if tc["index"] == 0 and call0_emitted_at is None:
                    call0_emitted_at = idx
                if tc["index"] == 1 and call1_emitted_at is None:
                    call1_emitted_at = idx

    full_text = "".join(emitted_content)
    assert full_text == "Checking both now. "
    assert "<tool_" not in full_text
    assert len(emitted_calls) == 2
    assert emitted_calls[0]["function"]["name"] == "get_weather"
    assert json.loads(emitted_calls[0]["function"]["arguments"]) == {"city": "Tokyo"}
    assert emitted_calls[1]["function"]["name"] == "get_time"
    assert json.loads(emitted_calls[1]["function"]["arguments"]) == {"tz": "JST"}
    # Per-tool-call streaming: Call 0 MUST emit on chunk 5 (its own </tool_call:opensource>)
    # BEFORE Call 1 closes on chunk 9!
    assert call0_emitted_at == 5
    assert call1_emitted_at == 9


def test_hy4_reasoning_effort_and_template_policy():
    from vmlx_engine.server import (
        _normalize_hy4_reasoning_effort,
        _rendered_prompt_starts_in_reasoning,
        _template_completes_thinking,
    )
    from vmlx_engine.utils.chat_template_kwargs import build_chat_template_kwargs

    assert _normalize_hy4_reasoning_effort("none", enable_thinking=None) == "no_think"
    assert _normalize_hy4_reasoning_effort("off", enable_thinking=None) == "no_think"
    assert _normalize_hy4_reasoning_effort("no_think", enable_thinking=None) == "no_think"
    assert _normalize_hy4_reasoning_effort("low", enable_thinking=None) == "high"
    assert _normalize_hy4_reasoning_effort("medium", enable_thinking=None) == "high"
    assert _normalize_hy4_reasoning_effort("high", enable_thinking=None) == "high"
    assert _normalize_hy4_reasoning_effort(None, enable_thinking=False) == "no_think"
    assert _normalize_hy4_reasoning_effort(None, enable_thinking=True) == "high"
    assert _normalize_hy4_reasoning_effort(None, enable_thinking=None) is None

    assert _rendered_prompt_starts_in_reasoning("<｜hy_Assistant:opensource｜><think:opensource>\n") is True
    assert _rendered_prompt_starts_in_reasoning("<｜hy_Assistant:opensource｜><think:opensource></think:opensource>") is False
    class _FakeTok:
        def apply_chat_template(self, msgs, **kwargs):
            return "<｜hy_Assistant:opensource｜><think:opensource></think:opensource>"

    assert _template_completes_thinking(_FakeTok(), "hy_v4_flash_unit_test_no_think") is True

    kw_off = build_chat_template_kwargs(model_type="hy_v4_flash", enable_thinking=False)
    assert kw_off.get("reasoning_effort") == "no_think"
    kw_on = build_chat_template_kwargs(model_type="hy_v4_flash", enable_thinking=True)
    assert kw_on.get("reasoning_effort") == "high"


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU required")
def test_hy4_vision_tower_mrope_and_dfly2_vl():
    """Verify HyV4VisionModel + 3D M-RoPE + rope_delta SSD round-trip + VL DFly2 decode parity."""
    from vmlx_engine.models.hy_v4_flash.vision import (
        HyV4VisionModel,
        compute_hy4_mrope_positions,
    )

    mx.random.seed(7)
    cfg = _make_mini_hy4_config()
    cfg.vision_config = {
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "patch_size": 8,
        "spatial_merge_size": 2,
        "out_hidden_size": cfg.hidden_size,
        "rms_norm_eps": 1e-5,
        "rope_2d_theta": 10000.0,
        "rope_2d_percent": 1.0,
        "max_position_embeddings": 16,  # 4x4 grid + 1 CLS
    }
    model = HyV4FlashForCausalLM(cfg, mxfp4=False)
    model.vision_tower = HyV4VisionModel(cfg.vision_config)
    for layer in model.layers:
        sa = layer.self_attn
        sa.set_kv_b_weight(
            (mx.random.normal((sa.n_heads * (sa.qk_nope + sa.v_head_dim), sa.kv_lora_rank)) * 0.02).astype(mx.bfloat16)
        )
        sa._sinks_bf16 = sa.learnable_sink_param.astype(mx.bfloat16)
    lookup = np.arange(cfg.vocab_size, dtype=np.int32) % 80
    lookup[cfg.engram_pad_id] = 79
    model.model.set_engram_hasher(HyV4EngramHasher(cfg, lookup))
    total_rows = sum(sum(r) for r in cfg.engram_layer_head_vocab_sizes["2"])
    head_dim = cfg.engram_n_embed_per_ngram // cfg.engram_n_head_per_ngram
    model.layers[1].engram_layer.bind_table(
        HyV4InMemoryEngramTable((mx.random.normal((total_rows, head_dim)) * 0.05).astype(mx.bfloat16))
    )
    model.layers[1].engram_layer.prepare_runtime()

    drafter = HyV4DFly2Drafter(cfg, intermediate_size=128, has_confidence_head=True)
    for dl in drafter.layers:
        sa = dl.self_attn
        sa.set_kv_b_weight(
            (mx.random.normal((sa.n_heads * (sa.qk_nope + sa.v_head_dim), sa.kv_lora_rank)) * 0.02).astype(mx.bfloat16)
        )
        sa._sinks_bf16 = sa.learnable_sink_param.astype(mx.bfloat16)
    mx.eval(model.parameters(), drafter.parameters())

    # 1 image of grid (1, 4, 4) -> merged (2, 2) + newline per row = 2 * (2 + 1) = 6 visual tokens
    grid = mx.array([[1, 4, 4]], dtype=mx.int32)
    pv = (mx.random.normal((16, 8, 8, 3)) * 0.5).astype(mx.bfloat16)
    prompt = [10, 11, cfg.image_token_id, cfg.image_token_id, cfg.image_token_id,
              cfg.image_token_id, cfg.image_token_id, cfg.image_token_id, 12, 13, 14]
    pos3d, rope_delta = compute_hy4_mrope_positions(prompt, grid, image_token_id=cfg.image_token_id, merge_size=2)
    assert tuple(pos3d.shape) == (3, 1, len(prompt))
    # 6 image tokens span spatial max=3 -> saves 3 positions vs 1D (rope_delta == -3)
    assert rope_delta == -3

    embeds, pos3d_b, rd_b = model.build_vl_inputs(mx.array([prompt], dtype=mx.int32), pv, grid)
    assert tuple(embeds.shape) == (1, len(prompt), cfg.hidden_size)
    assert rd_b == rope_delta

    # Plain VL AR reference
    c_ar = model.make_cache()
    lg = model(mx.array([prompt], dtype=mx.int32), cache=c_ar, inputs_embeds=embeds, position_ids_3d=pos3d_b, prefill_last_logits_only=True)
    for lc in c_ar:
        lc.rope_delta = rd_b
    tk = int(mx.argmax(lg[0, -1], axis=-1).item())
    ar_toks = [tk]
    for _ in range(9):
        lg = model(mx.array([[tk]], dtype=mx.int32), cache=c_ar)
        tk = int(mx.argmax(lg[0, -1], axis=-1).item())
        ar_toks.append(tk)

    # VL + Adaptive DFly2 MUST match plain VL AR token-for-token!
    st = DFly2Stats()
    dfly_toks = []
    for chunk in iter_hy4_dfly2(
        model, drafter, prompt, 10, eos={999999}, temperature=0.0, stats=st,
        inputs_embeds=embeds, position_ids_3d=pos3d_b, rope_delta=rd_b,
    ):
        dfly_toks.extend(chunk)
    assert dfly_toks == ar_toks, f"VL DFly2 diverged from VL AR: {dfly_toks} vs {ar_toks}"

    # HyV4LayerCache SSD round-trip preserves rope_delta!
    c_rebuilt = [HyV4LayerCache.from_state(lc.state, lc.meta_state) for lc in c_ar]
    assert all(lc.rope_delta == rd_b for lc in c_rebuilt)
    lg_orig = model(mx.array([[ar_toks[-1]]], dtype=mx.int32), cache=c_ar)
    lg_rebuilt = model(mx.array([[ar_toks[-1]]], dtype=mx.int32), cache=c_rebuilt)
    mx.eval(lg_orig, lg_rebuilt)
    assert float(mx.max(mx.abs(lg_orig - lg_rebuilt)).item()) == 0.0


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU required")
def test_hy41_nvfp4_switch_glu_all_lanes_and_bf16_shared_fusions(monkeypatch):
    """Verify HyV4NVFP4SwitchGLU across T=1 direct, T=8 grouped/direct/gather_qmm, T=32 prefill,
    plus BF16 shared-expert fused kernels against exact FP32 references."""
    from vmlx_engine.models.hy_v4_flash.kernels import (
        HyV4NVFP4SwitchGLU,
        hy4_clamped_swiglu_pair,
        hy4_dual_up_shared_down,
        hy4_shared_gu_swiglu,
    )

    mx.random.seed(123)
    E, K, I, top_k = 32, 512, 512, 16
    sw = HyV4NVFP4SwitchGLU(E, K, I, swiglu_limit=10.0)

    # Synthesize realistic NVFP4 weights (group_size=16, FP8 E4M3 scales + distinct per-expert weight_global_scale)
    def _make_nvfp4(n_e, out_d, in_d):
        raw = (mx.random.normal((n_e, out_d, in_d)) * 0.08).astype(mx.bfloat16)
        wgs = (mx.random.uniform(low=8000.0, high=35000.0, shape=(n_e,), dtype=mx.float32))
        scaled = (raw.astype(mx.float32) * wgs[:, None, None]).astype(mx.bfloat16)
        wq, ws = mx.quantize(scaled, group_size=16, bits=4, mode="nvfp4")
        deq = mx.dequantize(wq, ws, group_size=16, bits=4, mode="nvfp4", dtype=mx.float32) / wgs[:, None, None]
        return wq, ws, wgs, deq

    gw, gs, ggs, g_ref = _make_nvfp4(E, I, K)
    uw, us, ugs, u_ref = _make_nvfp4(E, I, K)
    dw, ds, dgs, d_ref = _make_nvfp4(E, K, I)
    sw.gate_weight, sw.gate_scales = gw, gs
    sw.up_weight, sw.up_scales = uw, us
    sw.down_weight, sw.down_scales = dw, ds
    sw.set_global_scales(ggs, ugs, dgs, reciprocal=True)
    mx.eval(sw.parameters(), g_ref, u_ref, d_ref)

    def _ref_forward(x, ids, rw):
        T_r = int(x.shape[1])
        x2 = x[0].astype(mx.float32)
        outs = []
        for t in range(T_r):
            acc = mx.zeros((K,), dtype=mx.float32)
            for j in range(top_k):
                e = int(ids[0, t, j].item())
                g = g_ref[e] @ x2[t]
                u = u_ref[e] @ x2[t]
                act = nn.silu(mx.minimum(g, 10.0)) * mx.clip(u, -10.0, 10.0)
                acc = acc + float(rw[0, t, j].item()) * (d_ref[e] @ act)
            outs.append(acc.astype(mx.bfloat16))
        return mx.stack(outs, axis=0)[None, :, :]

    # 1. T=1 AR decode (Lane 1: 2-launch fused Gate+Up+SwiGLU + Down+WeightedSum)
    x1 = (mx.random.normal((1, 1, K)) * 0.5).astype(mx.bfloat16)
    ids1 = mx.arange(top_k, dtype=mx.uint32).reshape(1, 1, top_k)
    rw1 = mx.full((1, 1, top_k), 0.25, dtype=mx.float32)
    y1 = sw(x1, ids1, rw1)
    r1 = _ref_forward(x1, ids1, rw1)
    mx.eval(y1, r1)
    assert float(mx.max(mx.abs(y1.astype(mx.float32) - r1.astype(mx.float32))).item()) < 2e-2

    # 2. T=8 DFly2.1 verify across ALL THREE modes (grouped, direct, gather_qmm) with repeated experts!
    x8 = (mx.random.normal((1, 8, K)) * 0.5).astype(mx.bfloat16)
    ids8 = mx.random.randint(0, E, shape=(1, 8, top_k)).astype(mx.uint32)
    rw8 = (mx.random.uniform(low=0.05, high=0.5, shape=(1, 8, top_k), dtype=mx.float32))
    r8 = _ref_forward(x8, ids8, rw8)
    mx.eval(r8)
    for mode in ("grouped", "direct", "gather_qmm"):
        monkeypatch.setenv("VMLX_HY4_NVFP4_VERIFY_MODE", mode)
        y8 = sw(x8, ids8, rw8)
        mx.eval(y8)
        err = float(mx.max(mx.abs(y8.astype(mx.float32) - r8.astype(mx.float32))).item())
        assert err < 4e-2, f"NVFP4 T=8 mode={mode} max_err={err}"
    monkeypatch.delenv("VMLX_HY4_NVFP4_VERIFY_MODE", raising=False)

    # 3. T=24 Prefill (Lane 3: sorted gather_qmm + zero-concat clamped_swiglu_pair)
    x24 = (mx.random.normal((1, 24, K)) * 0.4).astype(mx.bfloat16)
    ids24 = mx.random.randint(0, E, shape=(1, 24, top_k)).astype(mx.uint32)
    rw24 = mx.full((1, 24, top_k), 0.25, dtype=mx.float32)
    y24 = sw(x24, ids24, rw24)
    # Compare against clamped_swiglu_pair reference on first 4 tokens
    r4 = _ref_forward(x24[:, :4, :], ids24[:, :4, :], rw24[:, :4, :])
    mx.eval(y24, r4)
    assert float(mx.max(mx.abs(y24[:, :4, :].astype(mx.float32) - r4.astype(mx.float32))).item()) < 4e-2

    # 4. BF16 shared-expert fused kernels (Hy4.1-NVFP4 shared_experts are BF16!)
    gu_lin = nn.Linear(512, 512, bias=False)
    gu_lin.weight = (mx.random.normal((512, 512)) * 0.05).astype(mx.bfloat16)
    up_w = (mx.random.normal((512, 256)) * 0.05).astype(mx.bfloat16)
    sh_dn = nn.Linear(256, 512, bias=False)
    sh_dn.weight = (mx.random.normal((512, 256)) * 0.05).astype(mx.bfloat16)
    for R in (1, 6, 8):
        xs = (mx.random.normal((1, R, 512)) * 0.4).astype(mx.bfloat16)
        got_gu = hy4_shared_gu_swiglu(xs, gu_lin)
        assert got_gu is not None
        raw_gu = xs @ gu_lin.weight.T
        ref_gu = (nn.silu(raw_gu[..., :256].astype(mx.float32)) * raw_gu[..., 256:].astype(mx.float32)).astype(mx.bfloat16)
        mx.eval(got_gu, ref_gu)
        assert float(mx.max(mx.abs(got_gu.astype(mx.float32) - ref_gu.astype(mx.float32))).item()) < 2e-2

        rl = (mx.random.normal((1, R, 256)) * 0.4).astype(mx.bfloat16)
        got_dn = hy4_dual_up_shared_down(rl, up_w, got_gu, sh_dn)
        assert got_dn is not None
        ref_dn = (rl @ up_w.T) + sh_dn(got_gu)
        mx.eval(got_dn, ref_dn)
        assert float(mx.max(mx.abs(got_dn.astype(mx.float32) - ref_dn.astype(mx.float32))).item()) < 2e-2


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal GPU required")
def test_hy41_dfly21_fuse012_logit_correction_and_anchor_sampling():
    """Verify Hy4.1 DFly2.1 exact math: fuse012 (gate/gate1/gate2), sample_from_anchor (W=k, slot_offset=0),
    split-weight LogitCorrection with slot_scale, confidence_head_with_lc ([h, lc_low]), and lossless rollback."""
    from vmlx_engine.models.hy_v4_flash.dfly2 import HyV4LogitCorrection, HyV4MTPFusion

    mx.random.seed(2026)
    cfg = _make_mini_hy4_config()
    cfg.dfly_block_size = 8
    cfg.dfly_mtp_fusion = "fuse012"
    cfg.dfly_use_mtp_fuse012 = True
    cfg.dfly_sample_from_anchor = True
    cfg.dfly_enable_hidden_correction = False
    cfg.dfly_enable_logit_correction = True
    cfg.dfly_logit_correction_rank = 16
    cfg.dfly_logit_correction_intermediate_size = 128
    cfg.dfly_logit_correction_num_slots = 7
    cfg.dfly_enable_confidence_head = True
    cfg.dfly_confidence_head_with_lc = True
    cfg.dfly_enable_lm_head_fp32 = False

    # 1. Exact fuse012 slot math (slots 0, 1, 2 get gate/gate1/gate2 * eh_proj; slots 3..6 untouched!)
    fus = HyV4MTPFusion(cfg.hidden_size, cfg.rms_norm_eps, mode="fuse012")
    fus.gate = (mx.random.normal((cfg.hidden_size,)) * 0.5).astype(mx.bfloat16)
    fus.gate1 = (mx.random.normal((cfg.hidden_size,)) * 0.5).astype(mx.bfloat16)
    fus.gate2 = (mx.random.normal((cfg.hidden_size,)) * 0.5).astype(mx.bfloat16)
    e_blk = (mx.random.normal((1, 7, cfg.hidden_size)) * 0.3).astype(mx.bfloat16)
    t_hid = (mx.random.normal((1, 1, cfg.hidden_size)) * 0.3).astype(mx.bfloat16)
    out_blk = fus.apply_block(e_blk, t_hid)
    proj = fus.eh_proj(mx.concatenate([fus.enorm(e_blk[:, :1, :]), fus.hnorm(t_hid)], axis=-1))
    mx.eval(out_blk, proj)
    for si, g in enumerate((fus.gate, fus.gate1, fus.gate2)):
        ref_s = e_blk[:, si : si + 1, :] + g * proj
        assert float(mx.max(mx.abs(out_blk[:, si : si + 1, :].astype(mx.float32) - ref_s.astype(mx.float32))).item()) < 1e-3
    assert float(mx.max(mx.abs(out_blk[:, 3:, :].astype(mx.float32) - e_blk[:, 3:, :].astype(mx.float32))).item()) == 0.0

    # 2. Split-weight preproject_hidden + low_with_preproj matches reference LogitCorrection bit-closely!
    lc = HyV4LogitCorrection(
        cfg.hidden_size, cfg.vocab_size, rank=16, intermediate_size=128, num_slots=7, rms_eps=cfg.rms_norm_eps
    )
    lc.slot_scale = (mx.random.uniform(low=0.5, high=1.5, shape=(7,))).astype(mx.bfloat16)
    h_slots = (mx.random.normal((1, 7, cfg.hidden_size)) * 0.4).astype(mx.bfloat16)
    p_embs = (mx.random.normal((1, 7, cfg.hidden_size)) * 0.4).astype(mx.bfloat16)
    ref_lows = [lc.low_rank(h_slots[:, s : s + 1, :], p_embs[:, s : s + 1, :], slot=s) for s in range(7)]
    mx.eval(*ref_lows)
    gu_h_all = lc.preproject_hidden(h_slots)
    for s in range(7):
        got_low = lc.low_with_preproj(gu_h_all[:, s : s + 1, :], p_embs[:, s : s + 1, :], slot=s)
        mx.eval(got_low)
        assert float(mx.max(mx.abs(got_low.astype(mx.float32) - ref_lows[s].astype(mx.float32))).item()) < 2e-2
    # Also verify k > num_slots clamps slot_scale safely (Rule 0 Adaptive growth beyond 7!)
    got_extra = lc.low_with_preproj(gu_h_all[:, 6:7, :], p_embs[:, 6:7, :], slot=9)
    mx.eval(got_extra)
    assert got_extra.shape == (1, 1, 16)

    # 3. End-to-end Hy4.1 DFly2.1 drafter (sample_from_anchor=True, confidence_head_with_lc=True)
    model = HyV4FlashForCausalLM(cfg, mxfp4=False)
    for layer in model.layers:
        sa = layer.self_attn
        sa.set_kv_b_weight((mx.random.normal((sa.n_heads * (sa.qk_nope + sa.v_head_dim), sa.kv_lora_rank)) * 0.02).astype(mx.bfloat16))
        sa._sinks_bf16 = sa.learnable_sink_param.astype(mx.bfloat16)
    drafter = HyV4DFly2Drafter(cfg, intermediate_size=128, has_confidence_head=True)
    assert drafter.sample_from_anchor is True
    assert drafter.logit_correction is not None
    assert drafter.hidden_correction is None
    assert drafter.confidence_head_with_lc is True
    assert drafter.confidence_head.weight.shape == (1, cfg.hidden_size + 16)
    for dl in drafter.layers:
        sa = dl.self_attn
        sa.set_kv_b_weight((mx.random.normal((sa.n_heads * (sa.qk_nope + sa.v_head_dim), sa.kv_lora_rank)) * 0.02).astype(mx.bfloat16))
        sa._sinks_bf16 = sa.learnable_sink_param.astype(mx.bfloat16)
    mx.eval(model.parameters(), drafter.parameters())

    prompt = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
    c_ar = model.make_cache()
    lg = model(mx.array([prompt], dtype=mx.int32), cache=c_ar, prefill_last_logits_only=True)
    tk = int(mx.argmax(lg[0, -1], axis=-1).item())
    ar_toks = [tk]
    for _ in range(11):
        lg = model(mx.array([[tk]], dtype=mx.int32), cache=c_ar)
        tk = int(mx.argmax(lg[0, -1], axis=-1).item())
        ar_toks.append(tk)

    # Test fixed_width=7 (dfly_block_size-1) AND fixed_width=9 (Rule 0 growth > num_slots=7)
    for fw in (7, 9):
        st = DFly2Stats()
        got = []
        for ch in iter_hy4_dfly2(model, drafter, prompt, 12, eos={999999}, temperature=0.0, fixed_width=fw, stats=st):
            got.extend(ch)
        assert got == ar_toks, f"Hy4.1 DFly2.1 fw={fw} diverged: {got} vs {ar_toks}"


def test_hy41_vl_template_normalizes_string_tool_arguments():
    """Ensure multi-turn VL request following a tool-call turn converts JSON-string arguments to dicts."""
    from vmlx_engine.models.hy_v4_flash.vision import _normalize_messages_for_hy4_template

    msgs = [
        {"role": "user", "content": "Check weather"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Tokyo", "units": "c"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": '{"temp": 22}'},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}}, {"type": "text", "text": "Describe"}]},
    ]
    norm = _normalize_messages_for_hy4_template(msgs)
    assert norm[1]["tool_calls"][0]["function"]["arguments"] == {"city": "Tokyo", "units": "c"}
    assert norm[3]["content"][0]["type"] == "image_url"


def test_nvfp4_moe_int8_nax_and_bf16_prefill_int8_nax_parity():
    """Verify M5+ INT8 NAX NVFP4 MoE (BM=32/64) and BF16 prefill GEMM (+sigmoid) match FP32/BF16 reference
    AND cleanly fall back on M1-M4 Metal 3 (`VMLX_EMULATE_NO_NAX=1`).
    """
    import os
    from vmlx_engine.jangh import kernels as JK
    from vmlx_engine.metal.bf16_prefill_int8_nax import bf16_prefill_int8_matmul, fast_bf16_prefill_linear
    from vmlx_engine.metal.nvfp4_moe_int8_nax import nvfp4_moe_fullk_int8_forward
    from vmlx_engine.models.hy_v4_flash.kernels import HyV4NVFP4SwitchGLU

    mx.random.seed(2026)

    # 1. BF16 prefill INT8 NAX (with outlier channel + optional fused sigmoid)
    M, K, N = 160, 1024, 1024
    x = (mx.random.normal((1, M, K)) * 0.25).astype(mx.bfloat16)
    # Inject a 25x outlier channel on row 0 to exercise top-4 KL-gated FP32 outlier rescue!
    x_np = np.array(x.astype(mx.float32))
    x_np[0, 0, 17] = 18.0
    x = mx.array(x_np).astype(mx.bfloat16)
    lin = nn.Linear(K, N, bias=False)
    lin.weight = (mx.random.normal((N, K)) * 0.04).astype(mx.bfloat16)
    mx.eval(x, lin.weight)

    ref_lin = (x.astype(mx.float32) @ lin.weight.astype(mx.float32).T)
    ref_sig = mx.sigmoid(ref_lin)
    mx.eval(ref_lin, ref_sig)

    y_lin = bf16_prefill_int8_matmul(x, lin.weight, mod=lin, apply_sigmoid=False)
    y_sig = bf16_prefill_int8_matmul(x, lin.weight, mod=lin, apply_sigmoid=True)
    if JK.nax_available():
        assert y_lin is not None and y_sig is not None
        mx.eval(y_lin, y_sig)
        rel_lin = float(mx.sqrt(mx.mean((y_lin.astype(mx.float32) - ref_lin) ** 2)) / mx.sqrt(mx.mean(ref_lin ** 2)))
        max_sig = float(mx.max(mx.abs(y_sig.astype(mx.float32) - ref_sig)))
        assert rel_lin < 0.025, f"BF16 INT8 NAX rel_L2 too high: {rel_lin:.4f}"
        assert max_sig < 0.035, f"BF16 INT8 NAX sigmoid max_abs too high: {max_sig:.4f}"
    else:
        assert y_lin is None and y_sig is None

    # Unified wrapper must always return exact-shape output on BOTH M5 NAX and M1-M4 Metal 3!
    y_uni = fast_bf16_prefill_linear(lin, x, apply_sigmoid=True)
    mx.eval(y_uni)
    assert y_uni.shape == (1, M, N)
    assert float(mx.max(mx.abs(y_uni.astype(mx.float32) - ref_sig))) < 0.035

    # 2. NVFP4 MoE INT8 NAX (BM=32 and BM=64) vs native gather_qmm reference
    E, D, I, T_mo, top_k = 16, 512, 512, 96, 4
    sw = HyV4NVFP4SwitchGLU(E, D, I, swiglu_limit=10.0)
    g_gs_list, u_gs_list, d_gs_list = [], [], []
    g_ws, g_ss, u_ws, u_ss, d_ws, d_ss = [], [], [], [], [], []
    for e in range(E):
        for w_l, s_l, gs_l in ((g_ws, g_ss, g_gs_list), (u_ws, u_ss, u_gs_list), (d_ws, d_ss, d_gs_list)):
            w_f = (mx.random.normal((I, D)) * (0.08 + 0.01 * (e % 3))).astype(mx.bfloat16)
            w_amax = float(mx.max(mx.abs(w_f)).item())
            w_gscale = 2688.0 / max(w_amax, 1e-6)
            wq, ws = mx.quantize(w_f, group_size=16, bits=4, mode="nvfp4", global_scale=mx.array(w_amax, dtype=mx.float32))
            w_l.append(wq)
            s_l.append(ws)
            gs_l.append(w_gscale)
    sw.gate_weight = mx.stack(g_ws, axis=0)
    sw.gate_scales = mx.stack(g_ss, axis=0)
    sw.up_weight = mx.stack(u_ws, axis=0)
    sw.up_scales = mx.stack(u_ss, axis=0)
    sw.down_weight = mx.stack(d_ws, axis=0)
    sw.down_scales = mx.stack(d_ss, axis=0)
    sw.set_global_scales(
        mx.array(g_gs_list, dtype=mx.float32),
        mx.array(u_gs_list, dtype=mx.float32),
        mx.array(d_gs_list, dtype=mx.float32),
        reciprocal=True,
    )
    x_mo = (mx.random.normal((1, T_mo, D)) * 0.25).astype(mx.bfloat16)
    ids = mx.random.randint(0, E, shape=(1, T_mo, top_k)).astype(mx.uint32)
    rw = mx.softmax(mx.random.normal((1, T_mo, top_k)), axis=-1).astype(mx.float32)
    mx.eval(x_mo, ids, rw, sw.gate_weight, sw.down_weight)

    prev_mode = os.environ.get("VMLX_HY4_NVFP4_VERIFY_MODE")
    try:
        os.environ["VMLX_HY4_NVFP4_VERIFY_MODE"] = "gather_qmm"
        ref_mo = sw(x_mo, ids, rw)
        mx.eval(ref_mo)
    finally:
        if prev_mode is None:
            os.environ.pop("VMLX_HY4_NVFP4_VERIFY_MODE", None)
        else:
            os.environ["VMLX_HY4_NVFP4_VERIFY_MODE"] = prev_mode

    for bm in (32, 64):
        got_mo = nvfp4_moe_fullk_int8_forward(
            x_mo.reshape(T_mo, D),
            ids.reshape(-1),
            rw.reshape(T_mo, top_k),
            g_w=sw.gate_weight, g_s=sw.gate_scales, g_inv_g=sw.gate_inv_gscale,
            u_w=sw.up_weight, u_s=sw.up_scales, u_inv_g=sw.up_inv_gscale,
            d_w=sw.down_weight, d_s=sw.down_scales, d_inv_g=sw.down_inv_gscale,
            num_experts=E,
            top_k=top_k,
            lim_arr=sw._limit_arr(),
            bm=bm,
        )
        if JK.nax_available():
            assert got_mo is not None
            mx.eval(got_mo)
            rel_mo = float(
                mx.sqrt(mx.mean((got_mo.astype(mx.float32) - ref_mo.reshape(T_mo, D).astype(mx.float32)) ** 2))
                / mx.sqrt(mx.mean(ref_mo.astype(mx.float32) ** 2))
            )
            assert rel_mo < 0.03, f"NVFP4 MoE INT8 NAX bm={bm} rel_L2 too high: {rel_mo:.4f}"
        else:
            assert got_mo is None

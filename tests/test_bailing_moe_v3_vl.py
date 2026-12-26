# SPDX-License-Identifier: Apache-2.0
"""Unit tests for native `bailing_moe_v3_vl` (`Ling-3.2-Air`) runtime,
Layer-42 Native MTP inspection, fused Metal kernels, and hybrid KDA+MLA cache."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from vmlx_engine.cache_record_validator import _validate_glm5_typed_state
from vmlx_engine.mllm_batch_generator import _native_mtp_rollback_to_confirmed
from vmlx_engine.model_config_registry import get_model_config_registry
from vmlx_engine.models.bailing_moe_v3_vl.config import ModelConfig, TextConfig, VisionConfig
from vmlx_engine.models.bailing_moe_v3_vl.language import (
    Ling32KDACache,
    clone_ling32_layer_cache,
)
from vmlx_engine.models.bailing_moe_v3_vl.vlm import Model
from vmlx_engine.native_mtp import inspect_native_mtp_bundle, native_mtp_max_depth
from vmlx_engine.utils.ssm_companion_cache import SSMCompanionCache
from vmlx_engine.utils.ssm_companion_disk_store import SSMCompanionDiskStore


def test_model_config_registry_ling3_vl_vs_legacy_ling(tmp_path: Path):
    reg = get_model_config_registry()
    ling3_dir = tmp_path / "ling3-air"
    ling3_dir.mkdir()
    (ling3_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "bailing_moe_v3_vl",
                "vision_config": {"depth": 27, "hidden_size": 1152},
                "text_config": {"model_type": "bailing_hybrid", "max_position_embeddings": 1048576},
            }
        ),
        encoding="utf-8",
    )
    cfg = reg.lookup(str(ling3_dir))
    assert cfg is not None
    assert cfg.family_name == "ling3_vl"
    assert cfg.cache_type == "hybrid"
    assert cfg.is_mllm is True
    assert cfg.tool_parser == "glm47"
    assert cfg.reasoning_parser == "qwen3"
    assert cfg.think_in_template is True
    assert cfg.supports_thinking is True
    assert cfg.eos_tokens == ["<|role_end|>", "<|endoftext|>"]

    # Legacy Ling-2.6 (`bailing_hybrid` top-level) remains untouched
    legacy_dir = tmp_path / "ling26"
    legacy_dir.mkdir()
    (legacy_dir / "config.json").write_text(
        json.dumps({"model_type": "bailing_hybrid"}),
        encoding="utf-8",
    )
    legacy_cfg = reg.lookup(str(legacy_dir))
    assert legacy_cfg is not None
    assert legacy_cfg.family_name == "ling"
    assert legacy_cfg.tool_parser == "deepseek"
    assert legacy_cfg.supports_thinking is False


def test_native_mtp_bundle_inspection_janght25_and_mxfp4(tmp_path: Path):
    bundle = tmp_path / "Ling-3.2-Air-JANGHT2.5"
    bundle.mkdir()
    (bundle / "config.json").write_text(
        json.dumps(
            {
                "model_type": "bailing_moe_v3_vl",
                "vision_config": {"depth": 27, "hidden_size": 1152},
                "text_config": {
                    "model_type": "bailing_hybrid",
                    "num_hidden_layers": 42,
                    "num_nextn_predict_layers": 1,
                },
            }
        ),
        encoding="utf-8",
    )
    (bundle / "jang_config.json").write_text(
        json.dumps(
            {
                "format": "jangtq2",
                "architecture": "bailing_moe_v3_vl",
                "mtp": {"included": True, "layer_index": 42},
            }
        ),
        encoding="utf-8",
    )
    (bundle / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.layers.0.attention.q_proj.weight": "model-00001.safetensors",
                    "model.layers.42.eh_proj.weight": "model-00008.safetensors",
                    "model.layers.42.enorm.weight": "model-00008.safetensors",
                    "model.visual.patch_embed.proj.weight": "model-00008.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    # Create empty placeholder shard filenames matching index so supplemental check skips
    (bundle / "model-00001.safetensors").write_bytes(b"")
    (bundle / "model-00008.safetensors").write_bytes(b"")

    status = inspect_native_mtp_bundle(bundle)
    assert status["status"] == "native_runtime_ready"
    assert status["artifact_available"] is True
    assert status["runtime_supported"] is True
    assert status["runtime_available"] is True
    assert status["vl_runtime_available"] is True
    assert status["runtime_scope"] == "text+vl"
    assert status["index_mtp_layer_count"] == 1
    assert status["effective_depth"] == 1
    assert status["adaptive_ceiling"] == native_mtp_max_depth()


def test_ling32_kda_cache_companion_disk_roundtrip_and_eviction(tmp_path: Path):
    disk_dir = tmp_path / "ssm_l2"
    disk_store = SSMCompanionDiskStore(directory=disk_dir, budget_bytes=256 * 1024)
    companion = SSMCompanionCache(
        max_entries=2,
        max_bytes=512 * 1024,
        disk_store=disk_store,
        model_key="ling32-test",
    )

    def _make_states(seed: float):
        s = Ling32KDACache()
        s.cache = [
            mx.full((1, 4, 3), seed, dtype=mx.bfloat16),
            mx.full((1, 4, 3), seed + 1.0, dtype=mx.bfloat16),
            mx.full((1, 4, 3), seed + 2.0, dtype=mx.bfloat16),
            mx.full((1, 2, 4, 4), seed + 3.0, dtype=mx.float32),
        ]
        mx.eval(*s.cache)
        return [s]

    ok, reason = _validate_glm5_typed_state(
        "Ling32KDACache",
        _make_states(1.0)[0].state,
        ("ling32_native_v1", "kda"),
        label="test",
    )
    assert ok, reason

    # Store 3 distinct conversation prefixes (exceeds RAM max_entries=2, triggering L1 eviction + L2 SSD)
    tokens_a = list(range(1, 33))
    tokens_b = list(range(101, 133))
    tokens_c = list(range(201, 233))
    companion.store(tokens_a, len(tokens_a), _make_states(1.0))
    companion.store(tokens_b, len(tokens_b), _make_states(2.0))
    companion.store(tokens_c, len(tokens_c), _make_states(3.0))
    disk_store.flush_for_test() if hasattr(disk_store, "flush_for_test") else None

    # Wait briefly for async disk writer if queued
    drain = getattr(disk_store, "drain", None)
    if callable(drain):
        drain(timeout=5.0)

    # tokens_a was evicted from RAM L1 (max_entries=2) and must refault from L2 SSD as Ling32KDACache!
    entry_a = companion.fetch(tokens_a, len(tokens_a))
    assert entry_a is not None
    restored_a, is_complete_a = entry_a
    assert is_complete_a is True
    assert len(restored_a) == 1
    assert isinstance(restored_a[0], Ling32KDACache)
    assert abs(float(restored_a[0].cache[3][0, 0, 0, 0].item()) - 4.0) < 1e-4

    # Mutating restored_a in place must NOT mutate stored copy
    restored_a[0].cache[3] = mx.zeros_like(restored_a[0].cache[3])
    mx.eval(restored_a[0].cache[3])
    entry_a_again = companion.fetch(tokens_a, len(tokens_a))
    assert entry_a_again is not None
    restored_a_again, _ = entry_a_again
    assert abs(float(restored_a_again[0].cache[3][0, 0, 0, 0].item()) - 4.0) < 1e-4

    # Tight budget eviction test on L2 SSD
    tight_dir = tmp_path / "ssm_tight"
    tight_disk = SSMCompanionDiskStore(directory=tight_dir, budget_bytes=2048)
    tight_comp = SSMCompanionCache(
        max_entries=1, max_bytes=64 * 1024, disk_store=tight_disk, model_key="ling32-tight"
    )
    for idx in range(8):
        toks = [1000 + idx, 2000 + idx]
        tight_comp.store(toks, len(toks), _make_states(float(idx)))
    if callable(getattr(tight_disk, "drain", None)):
        tight_disk.drain(timeout=5.0)
    if callable(getattr(tight_disk, "close", None)):
        tight_disk.close()
    total_disk_bytes = 0
    for p in list(tight_dir.rglob("*")):
        try:
            if p.is_file():
                total_disk_bytes += p.stat().st_size
        except FileNotFoundError:
            continue
    assert total_disk_bytes <= 4096


def _mini_model_config() -> ModelConfig:
    tcfg = TextConfig(
        num_hidden_layers=6,
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
        vocab_size=256,
        mrope_section=[4, 6, 6],
        layer_group_size=6,
        first_k_dense_replace=1,
        num_experts=8,
        num_experts_per_tok=2,
        num_shared_experts=1,
        moe_intermediate_size=64,
        moe_shared_expert_intermediate_size=64,
        n_group=2,
        topk_group=1,
        kv_lora_rank=64,
        qk_nope_head_dim=16,
        qk_rope_head_dim=32,
        v_head_dim=16,
        num_nextn_predict_layers=1,
        expert_swiglu_limit_list=[0.0, 0.0, 0.0, 0.0, 0.0, 4.0],
        share_expert_swiglu_limit_list=[0.0, 5.0, 5.0, 5.0, 5.0, 7.0],
        image_token_id=250,
        video_token_id=251,
        vision_start_token_id=252,
        vision_end_token_id=253,
        video_start_token_id=254,
        video_end_token_id=255,
    )
    vcfg = VisionConfig(
        depth=2,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        patch_size=4,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=256,
        num_position_embeddings=64,
        disable_merger_proj=True,
    )
    return ModelConfig(
        text_config=tcfg,
        vision_config=vcfg,
        image_token_id=250,
        video_token_id=251,
        vision_start_token_id=252,
        vision_end_token_id=253,
        video_start_token_id=254,
        video_end_token_id=255,
    )


def test_tiny_bailing_moe_v3_vl_prefill_mtp_rollback_and_vl():
    mcfg = _mini_model_config()
    model = Model(mcfg)
    model.eval()
    stats = model.prepare_acceleration()
    assert stats["mla_absorbed_layers"] == 2  # Layer 5 + Layer 6 (MTP)

    # 1. Text prefill + MTP draft + 3-row verify + O(1) rollback_to_confirmed (no replay!)
    cache = model.make_cache()
    prompt = mx.array([[10, 11, 12, 13, 14]], dtype=mx.int32)
    out = model.language_model(prompt, cache=cache, return_hidden=True)
    mx.eval(out.logits, out.hidden_states[0])
    assert out.logits.shape == (1, 5, 256)

    mtp_cache = model.make_mtp_cache()
    mtp_logits, mtp_h = model.mtp_forward(
        out.hidden_states[0][:, -1:, :],
        mx.array([[15]], dtype=mx.int32),
        mtp_cache=mtp_cache,
        return_hidden=True,
    )
    mx.eval(mtp_logits, mtp_h)
    assert mtp_logits.shape == (1, 1, 256)

    # Snapshot state after single-step token 15 + token 16 (expected state if 1 draft accepted, 1 rejected)
    ref_cache = [clone_ling32_layer_cache(c) for c in cache]
    out_step1 = model.language_model(mx.array([[15]], dtype=mx.int32), cache=ref_cache)
    out_step2 = model.language_model(mx.array([[16]], dtype=mx.int32), cache=ref_cache)
    mx.eval(out_step1.logits, out_step2.logits)

    # Run 3-token speculative verify [15, 16, 17] on live cache, then reject 1 token (keep [15, 16])
    verify_out = model.language_model(
        mx.array([[15, 16, 17]], dtype=mx.int32),
        cache=cache,
        return_hidden=True,
        n_confirmed=1,
    )
    mx.eval(verify_out.logits, verify_out.hidden_states[0])
    rolled_back = _native_mtp_rollback_to_confirmed(cache, reject_tokens=1, accepted_drafts=1)
    assert rolled_back is True
    assert cache[5].offset == 7  # 5 prompt + 2 confirmed ([15, 16])
    for idx in range(5):
        diff = float(mx.max(mx.abs(cache[idx].cache[3] - ref_cache[idx].cache[3])).item())
        assert diff < 1e-4, f"layer {idx} KDA state drift after rollback: {diff}"

    # 2. VL image prefill + M-RoPE state
    # 1x4x4 patches -> merged 1x2x2 = 4 image placeholder tokens
    vl_cache = model.make_cache()
    vl_ids = mx.array([[10, 252, 250, 250, 250, 250, 253, 20]], dtype=mx.int32)
    pixels = mx.zeros((16, 3 * 2 * 4 * 4), dtype=mx.bfloat16)
    grid = mx.array([[1, 4, 4]], dtype=mx.int32)
    vl_out = model(vl_ids, pixel_values=pixels, image_grid_thw=grid, cache=vl_cache)
    mx.eval(vl_out.logits)
    assert vl_out.logits.shape == (1, 8, 256)
    assert model.language_model._rope_deltas is not None


def test_terminal_wait_ssd_generation_end_cache_reuse_and_restart_persistence(tmp_path, monkeypatch):
    """Verify default per-tool-call terminal-wait SSD caching persists prompt +
    assistant tool-call KV + Ling32KDACache checkpoints with zero RAM retention
    and hits both in-process (exact partial) and across restart (64-aligned)."""
    import types
    from vmlx_engine.mllm_scheduler import MLLMScheduler, _terminal_wait_ssd_cache_enabled
    from vmlx_engine.paged_cache import PagedCacheManager
    from vmlx_engine.prefix_cache import BlockAwarePrefixCache
    from vmlx_engine.block_disk_store import BlockDiskStore
    from vmlx_engine.utils.ssm_companion_cache import SSMCompanionCache
    from vmlx_engine.utils.ssm_companion_disk_store import SSMCompanionDiskStore

    monkeypatch.delenv("VMLX_TERMINAL_WAIT_SSD_CACHE", raising=False)
    monkeypatch.delenv("VMLINUX_TERMINAL_WAIT_SSD_CACHE", raising=False)
    assert _terminal_wait_ssd_cache_enabled() is True
    monkeypatch.setenv("VMLX_TERMINAL_WAIT_SSD_CACHE", "0")
    assert _terminal_wait_ssd_cache_enabled() is False
    monkeypatch.delenv("VMLX_TERMINAL_WAIT_SSD_CACHE", raising=False)

    cfg = _mini_model_config()
    model = Model(cfg)
    model.language_model.prepare_acceleration()
    mx.eval(model.parameters())

    # Simulate a 45-token prompt + 35-token assistant <think>...<tool_call>...</tool_call>
    # crossing the 64-token block boundary (pos = 80, aligned_pos = 64; or pos = 78 > 64).
    prompt_tokens = [(i % 200) + 1 for i in range(45)]
    assistant_tokens = [((i + 77) % 200) + 1 for i in range(33)]  # pos = 78
    full_turn1 = prompt_tokens + assistant_tokens

    live_cache = model.make_cache()
    # Step 1: forward first 64 tokens so we can capture the exact 64-aligned SSM state
    out64 = model.language_model(mx.array([full_turn1[:64]], dtype=mx.int32), cache=live_cache)
    mx.eval(out64)
    aligned_ssm = [clone_ling32_layer_cache(live_cache[idx]) for idx in range(5)]
    # Step 2: forward remaining 14 tokens to reach pos = 78
    out78 = model.language_model(mx.array([full_turn1[64:]], dtype=mx.int32), cache=live_cache)
    mx.eval(out78)
    assert live_cache[5].offset == 78

    ssd_dir = tmp_path / "ssd_cache"
    ssd_dir.mkdir(parents=True, exist_ok=True)
    model_id = str(tmp_path / "mini_ling32_model")

    def _build_ssd_only_scheduler():
        bds = BlockDiskStore(cache_dir=str(ssd_dir / "blocks"), max_size_gb=1.0, model_id=model_id)
        pcm = PagedCacheManager(block_size=64, max_blocks=128, disk_store=bds, disk_only=True)
        bac = BlockAwarePrefixCache(model.language_model, pcm, model_path=model_id)
        ssm_ds = SSMCompanionDiskStore(directory=ssd_dir / "ssm", budget_bytes=1024**3)
        ssm_cache = SSMCompanionCache(max_entries=0, max_bytes=0, model_key=model_id, disk_store=ssm_ds)
        assert ssm_cache.ram_enabled is False

        sched = MLLMScheduler.__new__(MLLMScheduler)
        sched.block_aware_cache = bac
        sched.paged_cache_manager = pcm
        sched._is_hybrid = True
        sched._uses_zaya_cache = False
        sched._mixed_attention_cache_model = False
        sched._kv_cache_bits = 0
        sched.model = model
        sched.batch_generator = types.SimpleNamespace(
            _hybrid_kv_positions=[5],
            _ssm_state_cache=ssm_cache,
        )
        return sched, bac, pcm, bds, ssm_cache, ssm_ds

    sched1, bac1, pcm1, bds1, ssm1, ssm_ds1 = _build_ssd_only_scheduler()
    req1 = types.SimpleNamespace(
        _bypass_prefix_cache=False,
        _string_stop_truncated=False,
        _generation_end_cache=lambda: live_cache,
        _generation_end_tokens=list(full_turn1),
        _last_block_aligned_ssm=(64, aligned_ssm),
        _cache_extra_keys=None,
    )
    payload = sched1._prepare_terminal_wait_generation_end_payload(
        "req-tool-1",
        req1,
        truncated_len=len(prompt_tokens) - 1,
        media_context=False,
        media_cache_allowed=False,
        uses_zaya_cache=False,
        uses_mixed_attention_cache=False,
    )
    assert payload is not None
    assert payload["pos"] == 78
    sched1._publish_terminal_wait_generation_end_payload("req-tool-1", req1, payload)
    ssm_ds1.wait_for_pending(timeout=5.0)

    # Zero active refs and zero RAM companion entries retained!
    assert len(ssm1._store) == 0
    for blk in pcm1.allocated_blocks.values():
        if not blk.is_null:
            assert blk.ref_count == 0
            assert blk.cache_data is None

    # Turn 2 arrives after terminal wait with a 90-token tool result (> 1 block!)
    tool_response_tokens = [((i + 130) % 200) + 1 for i in range(90)]
    turn2_tokens = full_turn1 + tool_response_tokens

    bt2, rem2 = bac1.fetch_cache("req-tool-2", turn2_tokens)
    assert bt2 is not None
    assert bt2.num_tokens == 78, f"Expected full 78-token prompt+assistant hit, got {bt2.num_tokens}"
    assert rem2 == tool_response_tokens
    ssm_hit2 = ssm1.fetch(turn2_tokens, 78)
    assert ssm_hit2 is not None and ssm_hit2[1] is True
    for idx in range(5):
        diff = float(mx.max(mx.abs(ssm_hit2[0][idx].cache[3] - live_cache[idx].cache[3])).item())
        assert diff < 1e-5
    bac1.release_cache("req-tool-2")
    ssm_ds1.shutdown(timeout=5.0)
    bds1.shutdown()

    # Simulate full server restart pointing at the same SSD directory:
    # fresh process restores the full 78-token generation-end chain AND the
    # 64-token block-aligned checkpoint directly from SSD!
    sched2, bac2, pcm2, bds2, ssm2, ssm_ds2 = _build_ssd_only_scheduler()
    bt_restart, rem_restart = bac2.fetch_cache("req-after-restart", turn2_tokens)
    assert bt_restart is not None
    assert bt_restart.num_tokens == 78
    assert rem_restart == tool_response_tokens
    ssm_restart = ssm2.fetch(turn2_tokens, 78)
    assert ssm_restart is not None and ssm_restart[1] is True
    for idx in range(5):
        diff = float(mx.max(mx.abs(ssm_restart[0][idx].cache[3] - live_cache[idx].cache[3])).item())
        assert diff < 1e-5
    ssm_aligned_restart = ssm2.fetch(turn2_tokens, 64)
    assert ssm_aligned_restart is not None and ssm_aligned_restart[1] is True
    for idx in range(5):
        diff = float(mx.max(mx.abs(ssm_aligned_restart[0][idx].cache[3] - aligned_ssm[idx].cache[3])).item())
        assert diff < 1e-5
    ssm_ds2.shutdown(timeout=5.0)
    bds2.shutdown()


def test_terminal_wait_ssd_generation_end_qsa_sparse_cache(tmp_path):
    """Verify MiniMaxM3SparseCache (Qwen4 QSA / MiniMax-M3) is captured by
    _prepare_terminal_wait_generation_end_payload with exact keys/values/idx_keys
    slicing, zero RAM retention, and full SSD round-trip across restart."""
    import types
    from mlx_lm.models.cache import ArraysCache
    from vmlx_engine.mllm_scheduler import MLLMScheduler
    from vmlx_engine.models.minimax_m3.cache import MiniMaxM3SparseCache
    from vmlx_engine.paged_cache import PagedCacheManager
    from vmlx_engine.prefix_cache import BlockAwarePrefixCache
    from vmlx_engine.block_disk_store import BlockDiskStore
    from vmlx_engine.utils.ssm_companion_cache import SSMCompanionCache
    from vmlx_engine.utils.ssm_companion_disk_store import SSMCompanionDiskStore

    pos = 78
    prompt_tokens = [(i % 200) + 1 for i in range(45)]
    assistant_tokens = [((i + 77) % 200) + 1 for i in range(33)]
    full_turn1 = prompt_tokens + assistant_tokens

    # Layer 0: hybrid SSM ArraysCache; Layer 1: QSA MiniMaxM3SparseCache with over-allocated capacity (256 > 78)
    ssm_layer = ArraysCache(size=2)
    ssm_layer.cache = [
        mx.ones((1, 4, 8), dtype=mx.float16),
        mx.arange(16, dtype=mx.float32).reshape(1, 2, 2, 4),
    ]
    qsa_layer = MiniMaxM3SparseCache()
    k = mx.arange(1 * 2 * pos * 16, dtype=mx.float16).reshape(1, 2, pos, 16)
    v = (mx.arange(1 * 2 * pos * 16, dtype=mx.float16) + 1).reshape(1, 2, pos, 16)
    idx_k = mx.arange(1 * 1 * pos * 8, dtype=mx.float16).reshape(1, 1, pos, 8)
    qsa_layer.update_and_fetch(k, v)
    qsa_layer.update_index(idx_k)
    qsa_layer.derived["ephemeral"] = mx.zeros((1, 4), dtype=mx.float16)
    assert qsa_layer.offset == pos
    assert qsa_layer._idx_offset == pos
    assert int(qsa_layer._keys.shape[2]) >= 256
    live_cache = [ssm_layer, qsa_layer]

    ssd_dir = tmp_path / "qsa_ssd"
    ssd_dir.mkdir(parents=True, exist_ok=True)
    model_id = str(tmp_path / "mini_qsa_model")
    dummy_lm = types.SimpleNamespace(
        args=types.SimpleNamespace(num_key_value_heads=2),
        layers=[types.SimpleNamespace(), types.SimpleNamespace()],
    )
    dummy_model = types.SimpleNamespace(language_model=dummy_lm)

    def _build_sched():
        bds = BlockDiskStore(cache_dir=str(ssd_dir / "blocks"), max_size_gb=1.0, model_id=model_id)
        pcm = PagedCacheManager(block_size=64, max_blocks=128, disk_store=bds, disk_only=True)
        bac = BlockAwarePrefixCache(dummy_lm, pcm, model_path=model_id)
        ssm_ds = SSMCompanionDiskStore(directory=ssd_dir / "ssm", budget_bytes=1024**3)
        ssm_cache = SSMCompanionCache(max_entries=0, max_bytes=0, model_key=model_id, disk_store=ssm_ds)
        sched = MLLMScheduler.__new__(MLLMScheduler)
        sched.block_aware_cache = bac
        sched.paged_cache_manager = pcm
        sched._is_hybrid = True
        sched._uses_zaya_cache = False
        sched._mixed_attention_cache_model = False
        sched._kv_cache_bits = 0
        sched.model = dummy_model
        sched.batch_generator = types.SimpleNamespace(
            _hybrid_kv_positions=[1],
            _ssm_state_cache=ssm_cache,
        )
        return sched, bac, pcm, bds, ssm_cache, ssm_ds

    sched1, bac1, pcm1, bds1, ssm1, ssm_ds1 = _build_sched()
    req1 = types.SimpleNamespace(
        _bypass_prefix_cache=False,
        _string_stop_truncated=False,
        _generation_end_cache=lambda: live_cache,
        _generation_end_tokens=list(full_turn1),
        _last_block_aligned_ssm=None,
        _cache_extra_keys=None,
    )
    payload = sched1._prepare_terminal_wait_generation_end_payload(
        "req-qsa-1",
        req1,
        truncated_len=len(prompt_tokens) - 1,
        media_context=False,
        media_cache_allowed=False,
        uses_zaya_cache=False,
        uses_mixed_attention_cache=False,
    )
    assert payload is not None
    assert payload["pos"] == pos
    qsa_view = payload["gen_views"][1]
    assert type(qsa_view).__name__ == "MiniMaxM3SparseCache"
    assert qsa_view.offset == pos
    assert qsa_view._idx_offset == pos
    assert qsa_view.derived == {}
    assert qsa_view._lane_excl == [False, False, False]
    assert qsa_layer._lane_excl == [False, False, False]
    assert int(qsa_view._keys.shape[2]) == pos
    assert int(qsa_view._idx_keys.shape[2]) == pos

    sched1._publish_terminal_wait_generation_end_payload("req-qsa-1", req1, payload)
    ssm_ds1.wait_for_pending(timeout=5.0)
    assert len(ssm1._store) == 0
    for blk in pcm1.allocated_blocks.values():
        if not blk.is_null:
            assert blk.ref_count == 0
            assert blk.cache_data is None
    ssm_ds1.shutdown(timeout=5.0)
    bds1.shutdown()

    # Fresh scheduler after restart restores all 78 tokens including idx_keys from SSD!
    sched2, bac2, pcm2, bds2, ssm2, ssm_ds2 = _build_sched()
    tool_resp = [((i + 150) % 200) + 1 for i in range(40)]
    turn2_tokens = full_turn1 + tool_resp
    bt2, rem2 = bac2.fetch_cache("req-qsa-2", turn2_tokens)
    assert bt2 is not None
    assert bt2.num_tokens == pos
    assert rem2 == tool_resp
    reconstructed = bac2.reconstruct_cache(bt2)
    assert reconstructed is not None and len(reconstructed) == 1
    assert type(reconstructed[0]).__name__ == "MiniMaxM3SparseCache"
    rk, rv, ridx = reconstructed[0].state
    mx.eval(rk, rv, ridx)
    assert float(mx.max(mx.abs(rk - k)).item()) == 0.0
    assert float(mx.max(mx.abs(rv - v)).item()) == 0.0
    assert ridx is not None
    assert float(mx.max(mx.abs(ridx - idx_k)).item()) == 0.0
    ssm_hit = ssm2.fetch(turn2_tokens, pos)
    assert ssm_hit is not None and ssm_hit[1] is True
    bac2.release_cache("req-qsa-2")
    ssm_ds2.shutdown(timeout=5.0)
    bds2.shutdown()

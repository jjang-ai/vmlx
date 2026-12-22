# SPDX-License-Identifier: Apache-2.0
"""Targeted v1.6.103 regression suite:
  1. Image gen / edit JSON + multipart parameter parity & SSRF guards
  2. Video gen / edit / list_jobs API parity
  3. NaN / Inf poisoned disk cache guard (vmlx-swift#440)
  4. Metal 3 MLX >= 0.33 QMM routing & DSpark zero-copy drafter projection packing
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import mlx.core as mx
import mlx.nn as nn
import pytest
from fastapi.testclient import TestClient


def _tiny_png_b64() -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=(120, 180, 240)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------------------
# 1. Image Generation & Edit API / Multipart Parity
# ---------------------------------------------------------------------------


def test_image_generations_aliases_aspect_ratio_ssrf_and_multiref(monkeypatch):
    from vmlx_engine import server

    captured = {}

    class _FakeImgGen:
        is_loaded = True
        model_name = "minimax-h3-image-turbo"
        _model_path = "/tmp/fake-h3"
        _mflux_class = "MiniMaxH3Image"

        def capabilities(self):
            return {"guidance": True, "negative_prompt": True}

        def generate(self, **kwargs):
            captured.clear()
            captured.update(kwargs)
            return SimpleNamespace(
                b64_json=_tiny_png_b64(),
                seed=kwargs.get("seed") or 7,
                width=kwargs["width"],
                height=kwargs["height"],
                job_id="img_test_1",
            )

    monkeypatch.setattr(server, "_image_gen", _FakeImgGen())
    monkeypatch.setattr(server, "_api_key", None)
    monkeypatch.setattr(server, "_standby_state", None)

    b64 = _tiny_png_b64()
    with TestClient(server.app, raise_server_exceptions=False) as client:
        # SSRF guard on /v1/images/generations
        bad = client.post(
            "/v1/images/generations",
            json={"prompt": "test", "image": "file:///etc/passwd"},
        )
        assert bad.status_code == 400
        assert "base64" in bad.json()["detail"].lower()

        # Aspect ratio + alias params + multi-reference images + default img2img strength
        ok = client.post(
            "/v1/images/generations",
            json={
                "model": "minimax-h3-image-turbo",
                "prompt": "editorial portrait",
                "aspect_ratio": "16:9",
                "num_inference_steps": 6,
                "guidance_scale": 2.5,
                "turbo": True,
                "teacache_ratio": 0.2,
                "output_format": "webp",
                "images": [b64, b64],
            },
        )
        assert ok.status_code == 200, ok.text
        data = ok.json()["data"][0]
        assert data["width"] == 1344
        assert data["height"] == 768
        assert data["output_format"] == "webp"
        assert captured["steps"] == 6
        assert captured["guidance"] == 2.5
        assert captured["image_strength"] == 0.7
        assert captured["turbo"] is True
        assert captured["teacache_ratio"] == 0.2
        assert len(captured["image_paths"]) == 2

        # Explicit uppercase size "512X768" works cleanly
        ok2 = client.post(
            "/v1/images/generations",
            json={"model": "minimax-h3-image-turbo", "prompt": "tower", "size": "512X768"},
        )
        assert ok2.status_code == 200, ok2.text
        assert captured["width"] == 512 and captured["height"] == 768


def test_image_edits_multipart_extended_fields(monkeypatch):
    from vmlx_engine import server

    captured = {}

    class _FakeEditGen:
        is_loaded = True
        model_name = "minimax-h3-image-turbo"
        _model_path = "/tmp/fake-h3"
        _mflux_class = "MiniMaxH3Image"

        def edit(self, **kwargs):
            captured.clear()
            captured.update(kwargs)
            return SimpleNamespace(
                b64_json=_tiny_png_b64(),
                seed=kwargs.get("seed") or 9,
                width=kwargs["width"],
                height=kwargs["height"],
                job_id="edit_test_1",
            )

    monkeypatch.setattr(server, "_image_gen", _FakeEditGen())
    monkeypatch.setattr(server, "_api_key", None)
    monkeypatch.setattr(server, "_standby_state", None)

    png_bytes = base64.b64decode(_tiny_png_b64())
    with TestClient(server.app, raise_server_exceptions=False) as client:
        resp = client.post(
            "/v1/images/edits",
            data={
                "model": "minimax-h3-image-turbo",
                "prompt": "make it twilight",
                "width": "768",
                "height": "512",
                "num_inference_steps": "8",
                "cfg_scale": "3.0",
                "image_strength": "0.65",
                "shift": "3.2",
                "teacache_ratio": "0.15",
                "conditioning_sigma": "0.25",
                "turbo": "true",
                "pid_decode": "true",
                "output_format": "jpeg",
            },
            files={"image": ("src.png", png_bytes, "image/png")},
        )
        assert resp.status_code == 200, resp.text
        item = resp.json()["data"][0]
        assert item["width"] == 768
        assert item["height"] == 512
        assert item["output_format"] == "jpeg"
        assert captured["steps"] == 8
        assert captured["guidance"] == 3.0
        assert captured["strength"] == 0.65
        assert captured["shift"] == 3.2
        assert captured["teacache_ratio"] == 0.15
        assert captured["conditioning_sigma"] == 0.25
        assert captured["turbo"] is True
        assert captured["pid_decode"] is True


# ---------------------------------------------------------------------------
# 2. Video Gen / Edit / List Jobs API Parity
# ---------------------------------------------------------------------------


def test_video_list_edits_and_advanced_controls(monkeypatch, tmp_path):
    from vmlx_engine import server
    from vmlx_engine.video_gen import VideoGenEngine, VideoGenResult, VideoJobRecord

    eng = VideoGenEngine(output_root=tmp_path)
    captured = {}

    def fake_generate(prompt, **kwargs):
        captured.clear()
        captured["prompt"] = prompt
        captured.update(kwargs)
        mp4 = tmp_path / "out.mp4"
        mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42")
        rec = VideoJobRecord(
            video_id="vid_test_123",
            status="completed",
            model=kwargs.get("model") or "minimax-h3-turbo",
            family="minimax_h3",
            created_at=1000.0,
            width=kwargs.get("width") or 1280,
            height=kwargs.get("height") or 736,
            num_frames=kwargs.get("num_frames") or 81,
            fps=kwargs.get("fps") or 24,
            has_audio=True,
            seed=42,
            steps=kwargs.get("steps") or 8,
            elapsed_seconds=1.2,
            video_path=str(mp4),
        )
        eng._register_job(rec)
        return VideoGenResult(
            video_id=rec.video_id,
            video_path=str(mp4),
            width=rec.width,
            height=rec.height,
            num_frames=rec.num_frames,
            fps=rec.fps,
            model=rec.model,
            family=rec.family,
            seed=rec.seed,
            steps=rec.steps,
            elapsed_seconds=rec.elapsed_seconds,
            has_audio=True,
        )

    monkeypatch.setattr(eng, "generate", fake_generate)
    monkeypatch.setattr(server, "_video_gen", eng)
    monkeypatch.setattr(server, "_api_key", None)

    with TestClient(server.app, raise_server_exceptions=False) as client:
        # Invalid response_format rejected
        bad_fmt = client.post(
            "/v1/videos/generations",
            json={"prompt": "ocean waves", "response_format": "mpeg"},
        )
        assert bad_fmt.status_code == 400

        # /v1/videos/edits requires source media
        no_src = client.post(
            "/v1/videos/edits",
            json={"prompt": "animate this"},
        )
        assert no_src.status_code == 400

        # /v1/videos/edits with image + aspect_ratio + TeaCache / StepCache / CFG-End
        edit_res = client.post(
            "/v1/videos/edits",
            json={
                "model": "minimax-h3-turbo",
                "prompt": "camera orbits slowly",
                "image": _tiny_png_b64(),
                "aspect_ratio": "9:16",
                "num_inference_steps": 8,
                "strength": 0.8,
                "teacache_ratio": 0.25,
                "step_cache_ratio": 0.15,
                "cfg_end": 0.75,
                "response_format": "url",
            },
        )
        assert edit_res.status_code == 200, edit_res.text
        payload = edit_res.json()
        assert payload["object"] == "video.edit"
        assert "b64_json" not in payload["data"][0]
        assert captured["width"] == 736 and captured["height"] == 1280
        assert captured["steps"] == 8
        assert captured["image_strength"] == 0.8
        assert captured["teacache_ratio"] == 0.25
        assert captured["step_cache_ratio"] == 0.15
        assert captured["cfg_end"] == 0.75

        # GET /v1/videos lists the completed job
        listed = client.get("/v1/videos")
        assert listed.status_code == 200, listed.text
        assert listed.json()["object"] == "list"
        assert listed.json()["data"][0]["id"] == "vid_test_123"


# ---------------------------------------------------------------------------
# 3. NaN / Inf Disk Cache Poisoning Guard (vmlx-swift#440)
# ---------------------------------------------------------------------------


def test_finite_guard_detects_nan_inf_and_skips_packed_ints():
    from vmlx_engine.utils.finite_guard import find_non_finite_key, has_non_finite_arrays

    clean = {
        "k": mx.ones((1, 2, 4, 8), dtype=mx.bfloat16),
        "v": mx.zeros((1, 2, 4, 8), dtype=mx.float16),
        "packed_q4": mx.array([0xFFFFFFFF, 0x7FC00000], dtype=mx.uint32),
    }
    assert find_non_finite_key(clean) is None
    assert not has_non_finite_arrays(clean)

    nan_payload = {
        "layer0": mx.ones((4,), dtype=mx.bfloat16),
        "layer1": mx.array([1.0, float("nan"), 2.0], dtype=mx.bfloat16),
    }
    assert find_non_finite_key(nan_payload) == "layer1"
    assert has_non_finite_arrays(nan_payload)

    inf_payload = [mx.ones((4,), dtype=mx.float32), mx.array([float("-inf")], dtype=mx.float16)]
    assert find_non_finite_key(inf_payload) == "[1]"


def test_disk_prompt_cache_refuses_nan_store_and_evicts_poisoned_file(tmp_path):
    from mlx_lm.models.cache import KVCache
    from vmlx_engine.disk_cache import DiskCacheManager

    cache_dir = tmp_path / "l2"
    disk = DiskCacheManager(cache_dir=str(cache_dir), max_size_gb=1.0)
    try:
        bad_kv = KVCache()
        bad_kv.update_and_fetch(
            mx.array([[[[1.0, float("nan"), 0.5, 0.25]]]], dtype=mx.bfloat16),
            mx.ones((1, 1, 1, 4), dtype=mx.bfloat16),
        )
        assert disk.store([10, 20, 30], [bad_kv]) is False

        # Clean entry stores and restores cleanly
        good_kv = KVCache()
        good_kv.update_and_fetch(
            mx.ones((1, 1, 2, 4), dtype=mx.bfloat16),
            mx.ones((1, 1, 2, 4), dtype=mx.bfloat16),
        )
        assert disk.store([10, 20, 30], [good_kv]) is True
        disk.flush_pending_writes()
        restored = disk.fetch([10, 20, 30])
        assert restored is not None and len(restored) == 1
    finally:
        disk.shutdown()


# ---------------------------------------------------------------------------
# 4. Metal 3 MLX 0.33 Fastpath & DSpark Zero-Copy Drafter Fusion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_metal3_quantized_linear_and_swiglu_parity(bits, dtype):
    from vmlx_engine.metal import metal3_lane_qmm as M3

    class _Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = nn.QuantizedLinear.from_linear(nn.Linear(256, 512, bias=False), group_size=64, bits=bits)
            self.up = nn.QuantizedLinear.from_linear(nn.Linear(256, 512, bias=False), group_size=64, bits=bits)
            self.gate.scales = self.gate.scales.astype(dtype)
            self.gate.biases = self.gate.biases.astype(dtype)
            self.up.scales = self.up.scales.astype(dtype)
            self.up.biases = self.up.biases.astype(dtype)

    toy = _Toy()
    x = (mx.random.normal((1, 6, 256)) * 0.2).astype(dtype)
    ref_g = toy.gate(x)
    ref_u = toy.up(x)
    ref_swiglu = nn.silu(ref_g) * ref_u
    mx.eval(ref_g, ref_u, ref_swiglu)

    counts = M3.install(toy)
    assert counts["metal3"] == 2
    assert isinstance(toy.gate, M3.Metal3QuantizedLinear)

    got_g = toy.gate(x)
    got_u = toy.up(x)
    mx.eval(got_g, got_u)
    assert float(mx.max(mx.abs(got_g.astype(mx.float32) - ref_g.astype(mx.float32))).item()) < 0.05
    if dtype == mx.bfloat16:
        got_sw = M3.fused_gate_up_swiglu(x, toy.gate, toy.up)
        got_d0, got_d1 = M3.fused_dual(x, toy.gate, toy.up)
        mx.eval(got_sw, got_d0, got_d1)
        assert float(mx.max(mx.abs(got_sw.astype(mx.float32) - ref_swiglu.astype(mx.float32))).item()) < 0.05
        assert float(mx.max(mx.abs(got_d0.astype(mx.float32) - ref_g.astype(mx.float32))).item()) < 0.05
        assert float(mx.max(mx.abs(got_d1.astype(mx.float32) - ref_u.astype(mx.float32))).item()) < 0.05


def test_dspark_drafter_pack_fast_projections_matches_unfused():
    from vmlx_engine.dspark.drafter import DSparkDrafter

    cfg = {
        "hidden_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "rms_norm_eps": 1e-6,
        "vocab_size": 256,
        "intermediate_size": 256,
        "block_size": 4,
        "rope_parameters": {"rope_theta": 1e6, "rope_dim": 32},
        "enable_confidence_head": True,
        "dflash_config": {
            "projector_type": "dspark",
            "attention_mode": "gqa",
            "markov_head_type": "vanilla",
            "mask_token_id": 0,
            "target_layer_ids": [0, 1],
            "markov_rank": 32,
        },
    }
    drafter = DSparkDrafter(cfg)
    nn.quantize(
        drafter,
        group_size=64,
        bits=4,
        class_predicate=lambda p, m: isinstance(m, nn.Linear) and not p.startswith(("markov_head", "confidence_head")),
    )
    mx.eval(drafter.parameters())

    feats = (mx.random.normal((1, 6, 256)) * 0.2).astype(mx.bfloat16)
    embeds = (mx.random.normal((1, 4, 128)) * 0.2).astype(mx.bfloat16)
    mx.eval(feats, embeds)

    drafter.reset()
    drafter.add_context(feats)
    ref_out = drafter(embeds)
    mx.eval(ref_out)

    counts = drafter.pack_fast_projections()
    assert counts == {"kv_groups": 2, "gu_groups": 2}
    # Original split weights must be released (zero extra RAM)
    assert drafter.layers[0].self_attn.k_proj is None
    assert drafter.layers[0].mlp.gate_proj is None

    drafter.reset()
    drafter.add_context(feats)
    got_out = drafter(embeds)
    mx.eval(got_out)
    max_err = float(mx.max(mx.abs(got_out.astype(mx.float32) - ref_out.astype(mx.float32))).item())
    assert max_err < 0.05, f"packed DSpark drafter drifted: max_err={max_err}"


def test_muse_glimmer_get_input_embeddings_returns_features_contract():
    from vmlx_engine.models.muse_glimmer_register import register_muse_glimmer_runtime

    register_muse_glimmer_runtime()
    from mlx_vlm.models.muse_glimmer.muse_glimmer import Model as MuseModel

    fake = SimpleNamespace(
        vision_tower=None,
        language_model=SimpleNamespace(
            model=SimpleNamespace(embed=lambda ids: mx.zeros((*ids.shape, 8), dtype=mx.bfloat16))
        ),
    )
    out = MuseModel.get_input_embeddings(fake, input_ids=mx.array([[1, 2, 3]]))
    assert hasattr(out, "inputs_embeds")
    assert tuple(out.inputs_embeds.shape) == (1, 3, 8)


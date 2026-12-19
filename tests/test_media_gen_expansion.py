"""Tests for the vMLX image & video generation expansion:
- mflux 0.24.0 26 adapters + pure-MLX MiniMax H3 Image adapter (27 total)
- Multi-reference /v1/images/edits (JSON & multipart, fixes mlxstudio#139)
- Output format encoding (PNG/JPEG/WebP) & optional runtime params
- VideoGenEngine & /v1/videos/* (Wan 2.1/2.2, LTX-2/2.3/2.5, MiniMax H3/Turbo, Seedance)
"""

from __future__ import annotations

import base64
import io
import json
import struct
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from vmlx_engine.image_gen import (
    DEFAULT_GUIDANCE,
    DEFAULT_STEPS,
    EDIT_MODELS,
    MAX_REFERENCE_IMAGES,
    MODEL_CLASS_MAP,
    SUPPORTED_MODELS,
    TURBO_PRESETS,
    ImageGenEngine,
    _NAME_TO_CLASS,
    _detect_class_from_model_index,
    _encode_pil_image,
)
from vmlx_engine.image_minimax_h3 import (
    MINIMAX_H3_IMAGE_MAX_REFS,
    MiniMaxH3ImageAdapter,
    detect_minimax_h3_image_variant,
    is_minimax_h3_image_bundle,
)
from vmlx_engine.video_gen import (
    VIDEO_MODELS,
    VideoGenEngine,
    detect_video_family_from_path,
    resolve_video_model_spec,
)


def _write_fake_safetensors(path: Path, header: dict) -> None:
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _tiny_png_b64(color=(255, 0, 0)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class TestExpandedImageRegistry:
    def test_all_27_image_adapters_registered_and_consistent(self):
        expected_classes = {
            "Flux1", "Flux2Klein", "Flux2KleinEdit", "Flux3Klein", "Flux3KleinEdit",
            "ZImage", "FIBO", "FIBOEdit", "Fibo2", "Fibo2Edit",
            "QwenImage", "QwenImageEdit", "QwenImage21", "QwenImage21Edit",
            "Flux1Kontext", "Flux1Fill", "Ideogram4", "Krea2", "ErnieImage",
            "Anima", "Iris", "MOSSImage", "MingImage", "BooguImage", "LensImage",
            "SeedVR2", "MiniMaxH3Image",
        }
        assert expected_classes.issubset(set(MODEL_CLASS_MAP.keys()))
        for canonical in _NAME_TO_CLASS:
            assert canonical in DEFAULT_STEPS, f"{canonical} missing from DEFAULT_STEPS"
            assert canonical in DEFAULT_GUIDANCE, f"{canonical} missing from DEFAULT_GUIDANCE"
            assert _NAME_TO_CLASS[canonical] in MODEL_CLASS_MAP

    def test_minimax_h3_config_detection_uses_metadata_not_name(self, tmp_path):
        # Arbitrary folder name with zero "minimax" or "h3" text
        bundle = tmp_path / "opaque_folder_xyz"
        bundle.mkdir()
        (bundle / "config.json").write_text(json.dumps({
            "model_type": "minimax_h3_image",
            "partition": "image",
            "quantization": {"bits": 4, "group_size": 64},
        }))
        assert is_minimax_h3_image_bundle(bundle) is True
        assert _detect_class_from_model_index(str(bundle)) == ("MiniMaxH3Image", "minimax-h3-image")

    def test_minimax_h3_max_reference_images_enforced(self, tmp_path):
        bundle = tmp_path / "opaque_h3_bundle"
        bundle.mkdir()
        (bundle / "config.json").write_text(json.dumps({"model_type": "minimax_h3_image"}))
        fake_mod = types.ModuleType("h3_image_mlx")
        fake_mod.generate_image = MagicMock(return_value=Image.new("RGB", (64, 64), "red"))
        with patch.dict(sys.modules, {"h3_image_mlx": fake_mod}):
            adapter = MiniMaxH3ImageAdapter(model_path=str(bundle))
            with pytest.raises(ValueError, match="at most 16"):
                adapter.generate_image(prompt="combine", image_paths=[f"/tmp/r{i}.png" for i in range(17)])
        assert MINIMAX_H3_IMAGE_MAX_REFS == 16
        assert MAX_REFERENCE_IMAGES["MiniMaxH3Image"] == 16
        assert MAX_REFERENCE_IMAGES["Flux3KleinEdit"] == 10

    def test_minimax_h3_image_turbo_zero_regex_detection_and_forwarding(self, tmp_path):
        # 1. Detect Turbo image variant from config.json with an opaque folder name
        turbo_bundle = tmp_path / "bundle_001"
        turbo_bundle.mkdir()
        (turbo_bundle / "config.json").write_text(json.dumps({
            "model_type": "minimax_h3_image",
            "variant": "turbo",
            "num_inference_steps": 8,
        }))
        assert is_minimax_h3_image_bundle(turbo_bundle) is True
        assert detect_minimax_h3_image_variant(turbo_bundle) == "minimax-h3-image-turbo"
        assert _detect_class_from_model_index(str(turbo_bundle)) == ("MiniMaxH3Image", "minimax-h3-image-turbo")
        # Must NOT be misclassified as a video model
        assert detect_video_family_from_path(turbo_bundle) is None

        # 2. Detect base image variant purely from safetensors header metadata (no config.json, opaque name)
        st_bundle = tmp_path / "bundle_002"
        st_bundle.mkdir()
        _write_fake_safetensors(
            st_bundle / "weights.safetensors",
            {
                "__metadata__": {"architecture": "minimax_h3_image", "partition": "image"},
                "dit.blocks.0.weight": {"dtype": "BF16", "shape": [4, 4], "data_offsets": [0, 32]},
            },
        )
        assert is_minimax_h3_image_bundle(st_bundle) is True
        assert detect_minimax_h3_image_variant(st_bundle) == "minimax-h3-image"

        # 3. Verify MiniMaxH3ImageAdapter forwards turbo, precision, dit_mode, backend, steps, guidance, shift
        captured: dict = {}

        def fake_gen(
            prompt,
            model="h3",
            turbo=False,
            steps=20,
            guidance=4.0,
            negative_prompt=None,
            shift=None,
            precision=None,
            dit_mode=None,
            backend=None,
            width=1024,
            height=1024,
            seed=42,
            model_dir=None,
            **kwargs,
        ):
            captured.update(
                prompt=prompt,
                model=model,
                turbo=turbo,
                steps=steps,
                guidance=guidance,
                negative_prompt=negative_prompt,
                shift=shift,
                precision=precision,
                dit_mode=dit_mode,
                backend=backend,
                width=width,
                height=height,
                seed=seed,
                model_dir=model_dir,
            )
            return Image.new("RGB", (width, height), "blue")

        fake_pkg = types.ModuleType("h3_image_mlx")
        fake_api = types.ModuleType("h3_image_mlx.api")
        fake_api.generate_result = fake_gen
        fake_pkg.api = fake_api
        with patch.dict(sys.modules, {"h3_image_mlx": fake_pkg, "h3_image_mlx.api": fake_api}):
            adapter = MiniMaxH3ImageAdapter(
                model_path=str(turbo_bundle),
                turbo=True,
                precision="int8",
                dit_mode="resident",
                backend="w8a8",
            )
            res = adapter.generate_image(
                prompt="studio shot",
                width=512,
                height=512,
                num_inference_steps=8,
                guidance=1.0,
                negative_prompt="blurry",
                shift=3.0,
                seed=7,
            )
            assert res.image.size == (512, 512)
        assert captured["model"] == "h3-turbo"
        assert captured["turbo"] is True
        assert captured["steps"] == 8
        assert captured["guidance"] == 1.0
        assert captured["negative_prompt"] == "blurry"
        assert captured["shift"] == 3.0
        assert captured["precision"] == "int8"
        assert captured["dit_mode"] == "resident"
        assert captured["backend"] == "w8a8"
        assert "MiniMaxH3Image" in TURBO_PRESETS

    def test_output_format_encoding_png_jpeg_webp(self):
        img = Image.new("RGBA", (32, 32), (10, 20, 30, 128))
        png_bytes = _encode_pil_image(img, output_format="png")
        jpg_bytes = _encode_pil_image(img, output_format="jpeg", output_compression=85)
        webp_bytes = _encode_pil_image(img, output_format="webp", output_compression=80)
        assert png_bytes[:4] == b"\x89PNG"
        assert jpg_bytes[:2] == b"\xff\xd8"
        assert webp_bytes[:4] == b"RIFF"
        with pytest.raises(ValueError):
            _encode_pil_image(img, output_format="bmp")

    def test_multi_reference_edit_passes_all_image_paths(self, tmp_path):
        engine = ImageGenEngine()
        mock_model = MagicMock()
        mock_model.generate_image.return_value = MagicMock(image=Image.new("RGB", (64, 64), "blue"))
        engine._model = mock_model
        engine._model_name = "qwen-image-2.1"
        engine._mflux_class = "QwenImage21Edit"
        engine._loaded = True

        r1, r2, r3 = tmp_path / "r1.png", tmp_path / "r2.png", tmp_path / "r3.png"
        for rp in (r1, r2, r3):
            Image.new("RGB", (16, 16), "red").save(rp)

        res = engine.edit(
            prompt="Merge subjects",
            image_path=str(r1),
            image_paths=[str(r1), str(r2), str(r3)],
            width=64,
            height=64,
            steps=4,
        )
        assert res.image_bytes[:4] == b"\x89PNG"
        kwargs = mock_model.generate_image.call_args.kwargs
        assert kwargs["image_paths"] == [str(r1), str(r2), str(r3)]
        assert engine.capabilities()["max_reference_images"] == 8
        assert engine.capabilities()["multi_reference"] is True


class TestMultiRefEditEndpoint:
    def test_json_and_multipart_multi_reference_edits(self):
        import vmlx_engine.server as srv

        captured: list[dict] = []

        def fake_edit(**kwargs):
            captured.append(kwargs)
            buf = io.BytesIO()
            Image.new("RGB", (64, 64), "green").save(buf, format="PNG")
            return MagicMock(
                b64_json=base64.b64encode(buf.getvalue()).decode("ascii"),
                seed=42,
                job_id="job_multi",
                width=64,
                height=64,
            )

        fake_engine = MagicMock()
        fake_engine.is_loaded = True
        fake_engine.model_name = "qwen-image-2.1"
        fake_engine._model_path = None
        fake_engine._mflux_class = "QwenImage21Edit"
        fake_engine.edit.side_effect = fake_edit

        client = TestClient(srv.app)
        with patch.object(srv, "_image_gen", fake_engine), \
             patch.object(srv, "_model_name", "qwen-image-2.1"), \
             patch.object(srv, "_model_path", None):
            # 1. JSON multi-reference via `images` array
            resp = client.post("/v1/images/edits", json={
                "model": "qwen-image-2.1",
                "prompt": "Combine the red and blue squares",
                "images": [_tiny_png_b64((255, 0, 0)), _tiny_png_b64((0, 0, 255))],
                "size": "64x64",
                "steps": 4,
            })
            assert resp.status_code == 200, resp.text
            assert len(captured[-1]["image_paths"]) == 2

            # 2. Multipart multi-reference via repeated `image[]` fields (OpenAI style, mlxstudio#139)
            png1 = base64.b64decode(_tiny_png_b64((255, 0, 0)))
            png2 = base64.b64decode(_tiny_png_b64((0, 255, 0)))
            png3 = base64.b64decode(_tiny_png_b64((0, 0, 255)))
            resp2 = client.post(
                "/v1/images/edits",
                data={"model": "qwen-image-2.1", "prompt": "Blend three refs", "size": "64x64", "steps": "4"},
                files=[
                    ("image[]", ("a.png", png1, "image/png")),
                    ("image[]", ("b.png", png2, "image/png")),
                    ("image[]", ("c.png", png3, "image/png")),
                ],
            )
            assert resp2.status_code == 200, resp2.text
            assert len(captured[-1]["image_paths"]) == 3


class TestVideoGenEngineAndEndpoints:
    def test_video_model_registry_and_config_detection(self, tmp_path):
        assert {"wan2.2-ti2v-5b", "wan2.2-t2v-a14b", "wan2.2-i2v-a14b", "ltx-2", "ltx-2.3", "ltx-2.5", "minimax-h3", "minimax-h3-turbo", "seedance-2.0"}.issubset(set(VIDEO_MODELS))
        assert resolve_video_model_spec("h3-turbo").id == "minimax-h3-turbo"
        assert resolve_video_model_spec("wan2.2").id == "wan2.2-ti2v-5b"
        assert resolve_video_model_spec("seedance").id == "seedance-2.0"

        # Strictly config-based detection with opaque directory names
        for sub, payload, expected in [
            ("dir_a", {"_class_name": "WanPipeline"}, ("wan", "wan2.2-ti2v-5b")),
            ("dir_b", {"_class_name": "LTX2Pipeline"}, ("ltx2", "ltx-2.5")),
            ("dir_c", {"model_type": "minimax_h3", "partition": "video"}, ("minimax_h3", "minimax-h3")),
            ("dir_d", {"_class_name": "SeedancePipeline"}, ("seedance", "seedance-2.0")),
        ]:
            d = tmp_path / sub
            d.mkdir()
            (d / "model_index.json").write_text(json.dumps(payload))
            assert detect_video_family_from_path(d) == expected

    def test_video_endpoints_end_to_end_and_cleanup(self, tmp_path):
        import vmlx_engine.server as srv

        engine = VideoGenEngine(output_root=tmp_path / "vid_out")

        def fake_wan(**kwargs):
            Path(kwargs["out_mp4"]).write_bytes(b"\x00\x00\x00\x18ftypmp42FAKEVIDEO")

        client = TestClient(srv.app)
        with patch.object(srv, "_video_gen", engine), \
             patch.object(engine, "_generate_wan", side_effect=fake_wan):
            # 1. List models
            r_list = client.get("/v1/videos/models")
            assert r_list.status_code == 200
            body = r_list.json()
            assert body["object"] == "list"
            assert any(m["id"] == "wan2.2-ti2v-5b" for m in body["data"])
            assert any(m["id"] == "minimax-h3-turbo" for m in body["data"])
            assert any(m["id"] == "seedance-2.0" for m in body["data"])

            # 2. Generate video
            r_gen = client.post("/v1/videos/generations", json={
                "model": "wan2.2-ti2v-5b",
                "prompt": "A slow pan across alpine mountains at dawn",
                "size": "640x384",
                "num_frames": 25,
                "fps": 24,
                "steps": 10,
                "seed": 7,
            })
            assert r_gen.status_code == 200, r_gen.text
            g = r_gen.json()
            vid_id = g["id"]
            assert g["data"][0]["b64_json"]
            assert g["data"][0]["content_url"] == f"/v1/videos/{vid_id}/content"

            # 3. Get job metadata & stream MP4 content
            r_meta = client.get(f"/v1/videos/{vid_id}")
            assert r_meta.status_code == 200
            assert r_meta.json()["status"] == "completed"

            r_mp4 = client.get(f"/v1/videos/{vid_id}/content")
            assert r_mp4.status_code == 200
            assert r_mp4.headers["content-type"] == "video/mp4"
            assert b"ftypmp42" in r_mp4.content

            # 4. Delete job and verify temp files removed from disk
            rec = engine.get_job(vid_id)
            temp_dir = Path(rec._temp_dir)
            assert temp_dir.exists()
            r_del = client.delete(f"/v1/videos/{vid_id}")
            assert r_del.status_code == 200
            assert not temp_dir.exists()

    def test_video_zero_regex_safetensors_and_turbo_detection(self, tmp_path):
        # 1. MiniMax H3 Video Turbo (4-step) detected from config.json in an opaque folder
        h3_4 = tmp_path / "opaque_vid_1"
        h3_4.mkdir()
        (h3_4 / "config.json").write_text(json.dumps({
            "model_type": "minimax_h3",
            "partition": "video",
            "turbo": True,
            "num_inference_steps": 4,
        }))
        assert detect_video_family_from_path(h3_4) == ("minimax_h3", "minimax-h3-turbo-4step")

        # 2. MiniMax H3 Video detected from safetensors header + audio_vae/ without config.json
        h3_st = tmp_path / "opaque_vid_2"
        h3_st.mkdir()
        (h3_st / "audio_vae").mkdir()
        _write_fake_safetensors(
            h3_st / "model.safetensors",
            {
                "__metadata__": {"model_type": "minimax_h3_video"},
                "audio_dit.blocks.0.weight": {"dtype": "BF16", "shape": [4, 4], "data_offsets": [0, 32]},
            },
        )
        assert detect_video_family_from_path(h3_st) == ("minimax_h3", "minimax-h3")

        # 3. VideoGenEngine Ref2VA limits & parameter forwarding for MiniMax H3 Turbo
        h3_dir = tmp_path / "opaque_h3_run"
        h3_dir.mkdir()
        (h3_dir / "config.json").write_text(json.dumps({"model_type": "minimax_h3", "partition": "video"}))
        eng = VideoGenEngine(output_root=tmp_path / "h3_out")
        eng.load("minimax-h3-turbo", model_path=str(h3_dir), turbo=True, precision="int8", dit_mode="stream", backend="w8a8")
        with pytest.raises(ValueError, match="at most 9 reference image"):
            eng.generate("test", reference_image_paths=[f"/tmp/i{i}.png" for i in range(10)])
        with pytest.raises(ValueError, match="at most 3 reference video"):
            eng.generate("test", reference_video_paths=[f"/tmp/v{i}.mp4" for i in range(4)])
        with pytest.raises(ValueError, match="at most 3 reference audio"):
            eng.generate("test", reference_audio_paths=[f"/tmp/a{i}.wav" for i in range(4)])

        captured: dict = {}

        def fake_h3(**kwargs):
            captured.update(kwargs)
            Path(kwargs["out_mp4"]).write_bytes(b"\x00\x00\x00\x18ftypmp42H3VID")

        with patch.object(eng, "_generate_minimax_h3", side_effect=fake_h3):
            res = eng.generate(
                "A futuristic train crossing an arched bridge at dusk",
                turbo=True,
                reference_image_paths=["/tmp/r1.png"],
                reference_video_paths=["/tmp/rv1.mp4"],
                reference_audio_paths=["/tmp/ra1.wav"],
                precision="int8",
                dit_mode="stream",
                backend="w8a8",
                shift=4.0,
                seed=11,
            )
            assert res.family == "minimax_h3"
            assert captured["turbo"] is True
            assert captured["steps"] == 8
            assert captured["precision"] == "int8"
            assert captured["dit_mode"] == "stream"
            assert captured["backend"] == "w8a8"
            assert captured["shift"] == 4.0
            assert captured["reference_video_paths"] == ["/tmp/rv1.mp4"]
            assert captured["reference_audio_paths"] == ["/tmp/ra1.wav"]
            eng.delete_job(res.video_id)


class TestMediaApiFiniteFloatValidation:
    """PR #436 follow-up: reject non-finite floats & out-of-range params with HTTP 400."""

    def test_video_generations_rejects_nan_inf_and_invalid_ranges(self, tmp_path):
        import vmlx_engine.server as srv

        engine = VideoGenEngine(output_root=tmp_path / "vid_val")
        client = TestClient(srv.app)

        with patch.object(srv, "_video_gen", engine):
            # Non-finite JSON raw payloads (NaN / Infinity)
            for bad_raw in [
                '{"model":"wan2.2-ti2v-5b","prompt":"hi","guidance_scale":NaN}',
                '{"model":"wan2.2-ti2v-5b","prompt":"hi","shift":Infinity}',
                '{"model":"wan2.2-ti2v-5b","prompt":"hi","duration":-Infinity}',
                '{"model":"wan2.2-ti2v-5b","prompt":"hi","image_strength":NaN}',
                '{"model":"wan2.2-ti2v-5b","prompt":"hi","lora_scales":[1.0, NaN]}',
            ]:
                resp = client.post(
                    "/v1/videos/generations",
                    content=bad_raw,
                    headers={"content-type": "application/json"},
                )
                assert resp.status_code == 400, f"Expected 400 for {bad_raw}, got {resp.status_code}: {resp.text}"

            # Out-of-range numeric parameters
            for bad_body in [
                {"model": "wan2.2-ti2v-5b", "prompt": "hi", "duration": -2.0},
                {"model": "wan2.2-ti2v-5b", "prompt": "hi", "guidance_scale": -1.0},
                {"model": "wan2.2-ti2v-5b", "prompt": "hi", "steps": 0},
                {"model": "wan2.2-ti2v-5b", "prompt": "hi", "fps": 0},
                {"model": "wan2.2-ti2v-5b", "prompt": "hi", "quantize": 7},
                {"model": "wan2.2-ti2v-5b", "prompt": "hi", "image_strength": 1.5},
            ]:
                resp = client.post("/v1/videos/generations", json=bad_body)
                assert resp.status_code == 400, f"Expected 400 for {bad_body}, got {resp.status_code}: {resp.text}"

    def test_image_generations_rejects_extended_non_finite_and_invalid_params(self):
        import vmlx_engine.server as srv

        fake_engine = MagicMock()
        fake_engine.is_loaded = True
        fake_engine.model_name = "schnell"
        fake_engine._model_path = None
        fake_engine._mflux_class = "Flux1"

        client = TestClient(srv.app)
        with patch.object(srv, "_image_gen", fake_engine), \
             patch.object(srv, "_model_name", "schnell"), \
             patch.object(srv, "_model_path", None):
            for bad_raw in [
                '{"prompt":"hi","step_cache_ratio":NaN}',
                '{"prompt":"hi","teacache_ratio":Infinity}',
                '{"prompt":"hi","cfg_end":NaN}',
                '{"prompt":"hi","conditioning_sigma":Infinity}',
                '{"prompt":"hi","shift":NaN}',
                '{"prompt":"hi","lora_scales":[0.5, Infinity]}',
            ]:
                resp = client.post(
                    "/v1/images/generations",
                    content=bad_raw,
                    headers={"content-type": "application/json"},
                )
                assert resp.status_code == 400, f"Expected 400 for {bad_raw}, got {resp.status_code}: {resp.text}"

            for bad_body in [
                {"prompt": "hi", "output_compression": 0},
                {"prompt": "hi", "output_compression": 101},
                {"prompt": "hi", "precision": "fp99"},
                {"prompt": "hi", "dit_mode": "invalid_mode"},
                {"prompt": "hi", "backend": "unknown_backend"},
                {"prompt": "hi", "turbo": "maybe"},
            ]:
                resp = client.post("/v1/images/generations", json=bad_body)
                assert resp.status_code == 400, f"Expected 400 for {bad_body}, got {resp.status_code}: {resp.text}"


class TestDiffusionFastpathKernels:
    """Verify M1-M5 universal diffusion fastpath kernels, linear fusion, and precision wrappers."""

    def test_fused_split_swiglu_numerical_parity_bf16_fp16_fp32(self):
        import mlx.core as mx
        import mlx.nn as nn
        from vmlx_engine.metal.diffusion_fastpath import fused_split_swiglu

        mx.random.seed(0)
        for dt, atol in [(mx.float32, 1e-5), (mx.float16, 1e-2), (mx.bfloat16, 4e-2)]:
            x = mx.random.normal((2, 17, 256)).astype(dt)
            g, u = mx.split(x, 2, axis=-1)
            ref = (nn.silu(g.astype(mx.float32)) * u.astype(mx.float32)).astype(dt)
            out = fused_split_swiglu(x)
            mx.eval(ref, out)
            assert out.shape == (2, 17, 128)
            assert out.dtype == dt
            max_err = float(mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item())
            assert max_err < atol, f"fused_split_swiglu {dt} max_err={max_err} >= {atol}"

    def test_fuse_linears_dense_and_quantized_exact_parity(self):
        import mlx.core as mx
        import mlx.nn as nn
        from vmlx_engine.metal.diffusion_fastpath import fuse_linears

        mx.random.seed(42)
        x = mx.random.normal((1, 8, 128)).astype(mx.bfloat16)

        # Dense nn.Linear fusion
        l1 = nn.Linear(128, 64, bias=True)
        l2 = nn.Linear(128, 96, bias=True)
        l3 = nn.Linear(128, 64, bias=True)
        for l in (l1, l2, l3):
            l.weight = l.weight.astype(mx.bfloat16)
            l.bias = l.bias.astype(mx.bfloat16)
        ref = mx.concatenate([l1(x), l2(x), l3(x)], axis=-1)
        fused, sizes = fuse_linears([l1, l2, l3])
        assert sizes == [64, 96, 64]
        out = fused(x)
        mx.eval(ref, out)
        assert float(mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item()) < 2e-2

        # QuantizedLinear fusion (6-bit affine)
        ql1 = nn.QuantizedLinear.from_linear(l1, group_size=64, bits=6)
        ql2 = nn.QuantizedLinear.from_linear(l2, group_size=64, bits=6)
        ql3 = nn.QuantizedLinear.from_linear(l3, group_size=64, bits=6)
        qref = mx.concatenate([ql1(x), ql2(x), ql3(x)], axis=-1)
        qfused, qsizes = fuse_linears([ql1, ql2, ql3])
        assert qsizes == [64, 96, 64]
        qout = qfused(x)
        mx.eval(qref, qout)
        assert float(mx.max(mx.abs(qout.astype(mx.float32) - qref.astype(mx.float32))).item()) < 2e-2

    def test_optimize_diffusion_model_fuses_swiglu_and_both_ideogram_transformers(self):
        import mlx.core as mx
        import mlx.nn as nn
        from vmlx_engine.metal.diffusion_fastpath import optimize_diffusion_model

        class Ideogram4MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.w1 = nn.Linear(64, 128, bias=False)
                self.w3 = nn.Linear(64, 128, bias=False)
                self.w2 = nn.Linear(128, 64, bias=False)

            def __call__(self, x):
                return self.w2(nn.silu(self.w1(x)) * self.w3(x))

        class _Root(nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = Ideogram4MLP()

            def __call__(self, x):
                return self.mlp(x)

        class _Wrapper:
            def __init__(self):
                self.conditional_transformer = _Root()
                self.unconditional_transformer = _Root()

        mx.random.seed(7)
        w = _Wrapper()
        x = mx.random.normal((1, 4, 64)).astype(mx.bfloat16)
        for root in (w.conditional_transformer, w.unconditional_transformer):
            for attr in ("w1", "w2", "w3"):
                lin = getattr(root.mlp, attr)
                lin.weight = lin.weight.astype(mx.bfloat16)
        ref_c = w.conditional_transformer(x)
        ref_u = w.unconditional_transformer(x)
        mx.eval(ref_c, ref_u)

        stats = optimize_diffusion_model(w, model_class="Ideogram4")
        assert stats["swiglu_fused"] == 2
        assert w.conditional_transformer.mlp.w1 is None
        assert w.unconditional_transformer.mlp.w3 is None

        out_c = w.conditional_transformer(x)
        out_u = w.unconditional_transformer(x)
        mx.eval(out_c, out_u)
        assert float(mx.max(mx.abs(out_c.astype(mx.float32) - ref_c.astype(mx.float32))).item()) < 3e-2
        assert float(mx.max(mx.abs(out_u.astype(mx.float32) - ref_u.astype(mx.float32))).item()) < 3e-2
        # Idempotent second call
        assert optimize_diffusion_model(w, model_class="Ideogram4")["swiglu_fused"] == 0

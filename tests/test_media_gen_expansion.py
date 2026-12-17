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
    ImageGenEngine,
    _NAME_TO_CLASS,
    _detect_class_from_model_index,
    _encode_pil_image,
)
from vmlx_engine.image_minimax_h3 import (
    MINIMAX_H3_IMAGE_MAX_REFS,
    MiniMaxH3ImageAdapter,
    is_minimax_h3_image_bundle,
)
from vmlx_engine.video_gen import (
    VIDEO_MODELS,
    VideoGenEngine,
    detect_video_family_from_path,
    resolve_video_model_spec,
)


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
        bundle = tmp_path / "h3_bundle"
        bundle.mkdir()
        (bundle / "config.json").write_text(json.dumps({"model_type": "minimax_h3_image"}))
        adapter = MiniMaxH3ImageAdapter(model_path=str(bundle))
        with pytest.raises(ValueError, match="at most 16"):
            adapter.generate_image(prompt="combine", image_paths=[f"/tmp/r{i}.png" for i in range(17)])
        assert MINIMAX_H3_IMAGE_MAX_REFS == 16
        assert MAX_REFERENCE_IMAGES["MiniMaxH3Image"] == 16
        assert MAX_REFERENCE_IMAGES["Flux3KleinEdit"] == 10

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

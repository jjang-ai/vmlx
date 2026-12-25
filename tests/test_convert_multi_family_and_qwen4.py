# SPDX-License-Identifier: Apache-2.0
"""Tests for multi-family JANG/JANGH/JANGHT conversion, Qwen4 auto-routing,
calibration targets + Hessian capture, and per-projection / modality / drafter CLI flags.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from vmlx_engine import cli as vmlx_cli
from vmlx_engine.commands.convert import (
    _is_qwen4_model_dir,
    _needs_unified_jang_pipeline,
    convert_command,
)
from vmlx_engine.commands.plan import build_model_plan


def _write_cfg(d: Path, cfg: dict) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(cfg))
    return d


def _parse_via_main(argv: list[str], target_fn_path: str) -> argparse.Namespace:
    captured: list[argparse.Namespace] = []

    def _capture(ns: argparse.Namespace) -> None:
        captured.append(ns)

    with patch.object(sys, "argv", ["vmlx-engine", *argv]), patch(target_fn_path, side_effect=_capture):
        vmlx_cli.main()
    assert len(captured) == 1
    return captured[0]


def test_cli_parses_all_projection_hessian_modality_and_drafter_flags():
    args = _parse_via_main(
        [
            "convert",
            "/tmp/fake-model",
            "--jang-profile",
            "JANGHT2.3",
            "--jang-pipeline",
            "janght",
            "--target-bpw",
            "2.3",
            "--hessians",
            "/tmp/hess",
            "--smoothquant-stats",
            "/tmp/stats.safetensors",
            "--smoothquant-mode",
            "hybrid",
            "--smoothquant-alpha",
            "0.6",
            "--up-down-fold-alpha",
            "0.4",
            "--v-o-fold-alpha",
            "0.3",
            "--no-mse-clip",
            "--no-unit-gain",
            "--preserve-fp4-int8",
            "--gate-up-spec",
            "jangt:2.0",
            "--gate-spec",
            "affine:4",
            "--up-spec",
            "jangh:3",
            "--down-spec",
            "jangh:2",
            "--attn-bits",
            "8",
            "--shared-expert-bits",
            "6",
            "--embed-bits",
            "8",
            "--lm-head-bits",
            "8",
            "--vision-mode",
            "q6",
            "--mtp-mode",
            "q8",
            "--ple-mode",
            "q4",
            "--dflash-mode",
            "q4",
            "--dflash-path",
            "/tmp/dflash2",
            "--dfly-mode",
            "q4",
            "--dfly-path",
            "/tmp/dfly2",
            "--dspark-mode",
            "jangt",
            "--dspark-path",
            "/tmp/dspark",
            "--dspark-kbits",
            "1.5",
        ],
        "vmlx_engine.commands.convert.convert_command",
    )
    assert args.jang_pipeline == "janght"
    assert args.hessians == "/tmp/hess"
    assert args.smoothquant_mode == "hybrid"
    assert args.up_down_fold_alpha == pytest.approx(0.4)
    assert args.v_o_fold_alpha == pytest.approx(0.3)
    assert args.no_mse_clip is True
    assert args.no_unit_gain is True
    assert args.preserve_fp4_int8 is True
    assert args.gate_up_spec == "jangt:2.0"
    assert args.gate_spec == "affine:4"
    assert args.up_spec == "jangh:3"
    assert args.down_spec == "jangh:2"
    assert args.attn_bits == 8
    assert args.shared_expert_bits == 6
    assert args.embed_bits == 8
    assert args.lm_head_bits == 8
    assert args.vision_mode == "q6"
    assert args.mtp_mode == "q8"
    assert args.ple_mode == "q4"
    assert args.dflash_mode == "q4"
    assert args.dflash_path == "/tmp/dflash2"
    assert args.dfly_mode == "q4"
    assert args.dfly_path == "/tmp/dfly2"
    assert args.dspark_mode == "jangt"
    assert args.dspark_path == "/tmp/dspark"
    assert args.dspark_kbits == pytest.approx(1.5)

    cal_args = _parse_via_main(
        [
            "calibrate",
            "/tmp/fake-model",
            "--mode",
            "activations",
            "--targets",
            "up_down",
            "--capture-hessians",
            "--hessians-out",
            "/tmp/hess_out",
        ],
        "vmlx_engine.commands.calibrate.calibrate_command",
    )
    assert cal_args.mode == "activations"
    assert cal_args.targets == "up_down"
    assert cal_args.capture_hessians is True
    assert cal_args.hessians_out == "/tmp/hess_out"


def test_qwen4_detection_is_strictly_metadata_driven(tmp_path: Path):
    q4_dir = _write_cfg(
        tmp_path / "opaque_bundle_alpha",
        {
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": {
                "model_type": "qwen4_moe_text",
                "num_hidden_layers": 40,
                "num_experts": 256,
            },
        },
    )
    assert _is_qwen4_model_dir(q4_dir) is True
    assert _needs_unified_jang_pipeline(q4_dir) is True

    # Folder literally named Qwen4-35B-A3B with Llama config.json must NOT match Qwen4.
    fake_q4_dir = _write_cfg(
        tmp_path / "Qwen4-35B-A3B-fake-name",
        {"model_type": "llama", "architectures": ["LlamaForCausalLM"]},
    )
    assert _is_qwen4_model_dir(fake_q4_dir) is False


def test_qwen4_mlx_uniform_and_jang_profile_both_route_to_unified_pipeline(tmp_path: Path):
    q4_dir = _write_cfg(
        tmp_path / "src_qwen4",
        {
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": {"model_type": "qwen4_moe_text", "num_hidden_layers": 2},
        },
    )

    # 1. Even MLX uniform `--bits 4` routes Qwen4 cleanly through unified affine pipeline.
    args_mlx = _parse_via_main(
        ["convert", str(q4_dir), "--bits", "4", "--skip-verify"],
        "vmlx_engine.commands.convert.convert_command",
    )
    with patch("vmlx_engine.commands.convert._run_modern_jang_pipeline") as mock_modern:
        convert_command(args_mlx)
        mock_modern.assert_called_once()
        _, kwargs = mock_modern.call_args
        assert kwargs["pipeline_mode"] == "affine"
        assert kwargs["raw_profile"] == "JANG_4M"

    # 2. `--jang-profile JANG_4M` routes Qwen4 through unified affine pipeline (never legacy jang_tools.convert).
    args_jang = _parse_via_main(
        ["convert", str(q4_dir), "--jang-profile", "JANG_4M", "--skip-verify"],
        "vmlx_engine.commands.convert.convert_command",
    )
    with patch("vmlx_engine.commands.convert._run_modern_jang_pipeline") as mock_modern:
        convert_command(args_jang)
        mock_modern.assert_called_once()
        _, kwargs = mock_modern.call_args
        assert kwargs["pipeline_mode"] == "affine"
        assert kwargs["raw_profile"] == "JANG_4M"


def test_plan_command_detects_drafters_and_modalities(tmp_path: Path):
    hy_dir = _write_cfg(
        tmp_path / "bundle_hy4",
        {
            "model_type": "lyber_hy4",
            "architectures": ["Hy4MoeForCausalLM"],
            "num_hidden_layers": 4,
            "hidden_size": 256,
            "num_experts": 16,
            "num_experts_per_tok": 2,
            "vocab_size": 1024,
        },
    )
    (hy_dir / "dfly2").mkdir()
    plan_data = build_model_plan(str(hy_dir), mode="janght", target_bpw=2.3)
    if plan_data["jang_tools_available"]:
        fam = plan_data["family"]
        assert fam["family"] == "hy_v4_flash"
        assert fam["has_dfly2"] is True
        caps = plan_data["capabilities"]
        assert caps["reasoning_parser"] == "hy4"

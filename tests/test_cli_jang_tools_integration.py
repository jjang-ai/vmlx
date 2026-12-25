"""Tests for vmlx-engine Tools CLI integration (plan, calibrate, audit-int8, convert modern JANG pipelines)."""
from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file


def _make_mini_model(tmp_path: Path) -> Path:
    d = tmp_path / "mini_qwen"
    d.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "qwen3_5",
        "architectures": ["Qwen3_5ForCausalLM"],
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 64,
        "tie_word_embeddings": False,
    }
    (d / "config.json").write_text(json.dumps(cfg))
    rng = np.random.default_rng(42)
    tensors = {
        "model.embed_tokens.weight": rng.standard_normal((64, 128)).astype(np.float16),
        "model.layers.0.self_attn.q_proj.weight": rng.standard_normal((128, 128)).astype(np.float16),
        "model.layers.0.self_attn.k_proj.weight": rng.standard_normal((64, 128)).astype(np.float16),
        "model.layers.0.self_attn.v_proj.weight": rng.standard_normal((64, 128)).astype(np.float16),
        "model.layers.0.self_attn.o_proj.weight": rng.standard_normal((128, 128)).astype(np.float16),
        "model.layers.0.mlp.gate_proj.weight": rng.standard_normal((256, 128)).astype(np.float16),
        "model.layers.0.mlp.up_proj.weight": rng.standard_normal((256, 128)).astype(np.float16),
        "model.layers.0.mlp.down_proj.weight": rng.standard_normal((128, 256)).astype(np.float16),
        "lm_head.weight": rng.standard_normal((64, 128)).astype(np.float16),
    }
    save_file(tensors, str(d / "model.safetensors"))
    return d


def test_cli_plan_and_audit_int8_json(tmp_path):
    src = _make_mini_model(tmp_path)

    r_plan = subprocess.run(
        [sys.executable, "-m", "vmlx_engine.cli", "plan", str(src), "--mode", "affine", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    plan_data = json.loads(r_plan.stdout)
    assert plan_data["model_type"] == "qwen3_5"
    assert plan_data["num_layers"] == 1
    assert plan_data["hidden_size"] == 128

    r_audit = subprocess.run(
        [sys.executable, "-m", "vmlx_engine.cli", "audit-int8", str(src), "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    audit_data = json.loads(r_audit.stdout)
    assert audit_data["alignment"]["total_shards"] == 1


def test_cli_convert_accepts_modern_jang_pipeline_flags():
    # Verify CLI argparse accepts all new JANGHT/JANGH/Affine/Mac-INT8 flags without error
    r = subprocess.run(
        [sys.executable, "-m", "vmlx_engine.cli", "convert", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for flag in (
        "--jang-pipeline",
        "--target-bpw",
        "--target-gib",
        "--v2-fractional",
        "--jangh-bits",
        "--hadamard",
        "--smoothquant",
        "--smoothquant-stats",
        "--hessians",
        "--mac-int8",
        "--no-mac-int8",
        "--page-align",
        "--block-size",
    ):
        assert flag in r.stdout

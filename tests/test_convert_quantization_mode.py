# SPDX-License-Identifier: Apache-2.0
"""Contract tests for MLX uniform conversion quantization modes (issue #231).

Verifies the real kwargs forwarded from `vmlx-engine convert` through
`_run_conversion` into `mlx_lm.convert.convert` (without monkeypatching
`_run_conversion`), and validates the resulting `(q_mode, q_group_size, q_bits)`
combinations against real `mlx_lm.utils.quantize_model`.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.nn as nn
import pytest

_REAL_MLX_CONVERT_SIG = inspect.signature(
    importlib.import_module("mlx_lm.convert").convert
)


class _TinyLinearModel(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)


def _write_dummy_hf_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "vocab_size": 128,
                "intermediate_size": 128,
            }
        )
    )
    (path / "model.safetensors").write_bytes(b"\x00" * 64)
    return path


def _invoke_convert_capturing_mlx_lm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    bits: int = 4,
    group_size: int | None = None,
    mode: str = "default",
    dtype: str | None = None,
) -> dict[str, object]:
    """Run convert_command() through the real _run_conversion() and capture kwargs
    passed directly to mlx_lm.convert.convert()."""
    from vmlx_engine.commands import convert as convert_mod
    import vmlx_engine.utils.model_inspector as inspector

    model_dir = _write_dummy_hf_dir(tmp_path / "src_model")
    out_dir = tmp_path / "out_model"

    captured: dict[str, object] = {}
    mlx_convert_mod = importlib.import_module("mlx_lm.convert")

    def _fake_mlx_convert(*args, **kwargs):
        # Validate against the real mlx_lm.convert.convert signature.
        _REAL_MLX_CONVERT_SIG.bind(*args, **kwargs)
        captured["args"] = args
        captured["kwargs"] = kwargs
        out_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(mlx_convert_mod, "convert", _fake_mlx_convert)
    monkeypatch.setattr(inspector, "resolve_model_path", lambda _m: str(model_dir))
    monkeypatch.setattr(
        inspector,
        "inspect_model",
        lambda _p: SimpleNamespace(
            architecture="LlamaForCausalLM",
            needs_latent_moe=False,
        ),
    )
    monkeypatch.setattr(inspector, "format_model_info", lambda _info: "Llama info")
    monkeypatch.setattr(convert_mod, "_preflight_check", lambda _info, _bits: None)

    args = argparse.Namespace(
        model=str(model_dir),
        output=str(out_dir),
        bits=bits,
        group_size=group_size,
        mode=mode,
        dtype=dtype,
        force=False,
        skip_verify=True,
        trust_remote_code=False,
        jang_profile=None,
    )
    convert_mod.convert_command(args)
    return captured["kwargs"]


def _run_real_quantize_model(captured_kwargs: dict[str, object]) -> dict:
    """Exercise real mlx_lm.utils.quantize_model using the exact defaults
    mlx_lm.convert.convert applies for the captured kwargs."""
    from mlx_lm.utils import quantize_model

    bound = _REAL_MLX_CONVERT_SIG.bind(**captured_kwargs)
    bound.apply_defaults()
    model = _TinyLinearModel(dim=64)
    _, q_cfg = quantize_model(
        model,
        {"model_type": "llama"},
        bound.arguments["q_group_size"],
        bound.arguments["q_bits"],
        mode=bound.arguments["q_mode"],
    )
    return q_cfg["quantization"]


def test_default_mode_omits_q_mode_and_quantizes_with_backend_default(
    tmp_path, monkeypatch
):
    kwargs = _invoke_convert_capturing_mlx_lm(
        tmp_path, monkeypatch, bits=4, group_size=None, mode="default"
    )
    # Must succeed against real mlx_lm.utils.quantize_model (pre-fix raised KeyError(None)).
    q_meta = _run_real_quantize_model(kwargs)
    assert q_meta == {"group_size": 64, "bits": 4, "mode": "affine"}
    assert "q_mode" not in kwargs
    assert kwargs["q_bits"] == 4
    assert kwargs["q_group_size"] == 64


@pytest.mark.parametrize(
    ("mode", "bits", "expected_group_size"),
    [
        ("affine", 4, 64),
        ("mxfp4", 4, 32),
        ("nvfp4", 4, 16),
        ("mxfp8", 8, 32),
    ],
)
def test_explicit_mlx_modes_resolve_mode_aware_group_size_and_quantize(
    tmp_path, monkeypatch, mode, bits, expected_group_size
):
    kwargs = _invoke_convert_capturing_mlx_lm(
        tmp_path, monkeypatch, bits=bits, group_size=None, mode=mode
    )
    assert kwargs["q_mode"] == mode
    assert kwargs["q_bits"] == bits
    assert kwargs["q_group_size"] == expected_group_size

    q_meta = _run_real_quantize_model(kwargs)
    assert q_meta == {
        "group_size": expected_group_size,
        "bits": bits,
        "mode": mode,
    }


def test_explicit_group_size_overrides_mode_default(tmp_path, monkeypatch):
    kwargs = _invoke_convert_capturing_mlx_lm(
        tmp_path, monkeypatch, bits=4, group_size=32, mode="affine"
    )
    assert kwargs["q_mode"] == "affine"
    assert kwargs["q_group_size"] == 32

    q_meta = _run_real_quantize_model(kwargs)
    assert q_meta == {"group_size": 32, "bits": 4, "mode": "affine"}


def test_cli_accepts_valid_mlx_modes_and_rejects_nf4():
    from vmlx_engine.cli import main

    # NF4 is not a valid MLX quantization mode and must be rejected.
    with pytest.raises(SystemExit) as exc_info:
        with patch(
            "sys.argv",
            ["vmlx-engine", "convert", "some-model", "--bits", "4", "--mode", "NF4"],
        ):
            main()
    assert exc_info.value.code == 2

    # Valid MLX modes parse cleanly with mode-aware None group_size default.
    for mode, bits in [
        ("default", "4"),
        ("affine", "4"),
        ("mxfp4", "4"),
        ("nvfp4", "4"),
        ("mxfp8", "8"),
    ]:
        seen = {}

        def _capture_args(parsed_args):
            seen["args"] = parsed_args

        with patch("vmlx_engine.commands.convert.convert_command", _capture_args):
            with patch(
                "sys.argv",
                ["vmlx-engine", "convert", "some-model", "--bits", bits, "--mode", mode],
            ):
                main()
        assert seen["args"].mode == mode
        assert seen["args"].group_size is None


def test_zaya_jang_convert_defaults_group_size_when_omitted(tmp_path, monkeypatch):
    from vmlx_engine.commands import convert as convert_mod
    import vmlx_engine.utils.model_inspector as inspector

    model_dir = tmp_path / "ZAYA1-8B"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "zaya", "architectures": ["ZayaForCausalLM"]})
    )
    out_dir = tmp_path / "out"
    calls = {}

    monkeypatch.setattr(inspector, "resolve_model_path", lambda _m: str(model_dir))
    monkeypatch.setattr(
        inspector,
        "inspect_model",
        lambda _p: SimpleNamespace(param_count_billions=1.8),
    )
    monkeypatch.setattr(inspector, "available_memory_gb", lambda: 128.0)
    monkeypatch.setattr(inspector, "total_memory_gb", lambda: 128.0)
    monkeypatch.setattr(
        convert_mod,
        "_run_zaya_converter_subprocess",
        lambda **kwargs: calls.setdefault("converter", kwargs),
    )
    monkeypatch.setattr(
        convert_mod,
        "_finish_zaya_conversion",
        lambda output_dir, skip_verify: calls.setdefault("finish", (output_dir, skip_verify)),
    )

    fake_allocate = types.ModuleType("jang_tools.allocate")
    fake_allocate.JANG_PROFILES = {"JANG_4L": (8, 6, 4)}
    fake_allocate.profile_for_bits = lambda _b: "JANG_4L"
    fake_pkg = types.ModuleType("jang_tools")
    fake_pkg.allocate = fake_allocate
    monkeypatch.setitem(sys.modules, "jang_tools", fake_pkg)
    monkeypatch.setitem(sys.modules, "jang_tools.allocate", fake_allocate)

    args = argparse.Namespace(
        model="Zyphra/ZAYA1-8B",
        output=str(out_dir),
        force=False,
        jang_profile="JANG_4L",
        jang_method="rtn",
        group_size=None,
        calibration_method="weights",
        imatrix_path=None,
        use_awq=False,
        awq_alpha=0.25,
        skip_verify=True,
    )
    convert_mod._jang_convert_command(args)
    assert calls["converter"]["extra_args"] == ["JANGTQ4", "--group-size", "64"]


@pytest.mark.parametrize(
    ("mode", "bits", "group_size"),
    [
        ("mxfp4", 8, 32),
        ("mxfp4", 4, 64),
        ("nvfp4", 4, 32),
        ("nvfp4", 8, 16),
        ("mxfp8", 4, 32),
        ("mxfp8", 8, 64),
        ("affine", 4, 16),
        ("default", 4, 16),
    ],
)
def test_convert_fails_fast_on_incompatible_mode_bits_or_group_size(
    mode: str, bits: int, group_size: int
):
    from vmlx_engine.commands import convert as convert_mod

    args = argparse.Namespace(
        model="nonexistent-model-should-not-be-loaded",
        output=None,
        bits=bits,
        group_size=group_size,
        mode=mode,
        dtype=None,
        force=False,
        skip_verify=True,
        trust_remote_code=False,
        jang_profile=None,
    )
    with pytest.raises(SystemExit) as exc_info:
        convert_mod.convert_command(args)
    assert exc_info.value.code == 1

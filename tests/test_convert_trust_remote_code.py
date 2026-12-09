# SPDX-License-Identifier: Apache-2.0
"""Regression tests for explicit --trust-remote-code propagation across convert & JANG loaders (issue #232)."""

import argparse
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest


def _write_minimal_model_dir(path: Path, config: dict) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(config))
    return path


class _FakeTokenizer:
    def encode(self, _text: str):
        return [1, 2, 3]

    def decode(self, _tokens):
        return " Paris."


def _install_fake_mlx_lm_for_smoke(monkeypatch, load_fn):
    fake_mlx_lm = types.ModuleType("mlx_lm")
    fake_mlx_lm.load = load_fn

    fake_sample_utils = types.ModuleType("mlx_lm.sample_utils")
    fake_sample_utils.make_sampler = lambda temp=0.0: (lambda _logits: 0)

    fake_generate = types.ModuleType("mlx_lm.generate")
    fake_generate.generate_step = lambda **kwargs: iter([(42, None)])

    fake_mlx_lm.sample_utils = fake_sample_utils
    fake_mlx_lm.generate = fake_generate

    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", fake_sample_utils)
    monkeypatch.setitem(sys.modules, "mlx_lm.generate", fake_generate)


def test_ordinary_smoke_omits_extra_kwargs_by_default(tmp_path, monkeypatch):
    from vmlx_engine.commands import convert as convert_mod
    import vmlx_engine.utils.nemotron_latent_moe as latent_moe

    monkeypatch.setattr(latent_moe, "ensure_latent_moe_support", lambda _p: None)
    calls = []

    def fake_load(model_path, **kwargs):
        calls.append((model_path, dict(kwargs)))
        return object(), _FakeTokenizer()

    _install_fake_mlx_lm_for_smoke(monkeypatch, fake_load)

    ok_default, msg_default = convert_mod._smoke_test(str(tmp_path))
    ok_false, msg_false = convert_mod._smoke_test(str(tmp_path), trust_remote_code=False)

    assert ok_default is True, msg_default
    assert ok_false is True, msg_false
    assert calls == [(str(tmp_path), {}), (str(tmp_path), {})]


def test_ordinary_smoke_forwards_explicit_trust_to_mlx_lm_load(tmp_path, monkeypatch):
    from vmlx_engine.commands import convert as convert_mod
    import vmlx_engine.utils.nemotron_latent_moe as latent_moe

    monkeypatch.setattr(latent_moe, "ensure_latent_moe_support", lambda _p: None)

    # 1. mlx-lm 0.31-style load(path, tokenizer_config=None) (no trust_remote_code param)
    calls_v31 = []

    def fake_load_v31(model_path, tokenizer_config=None):
        calls_v31.append((model_path, tokenizer_config))
        return object(), _FakeTokenizer()

    _install_fake_mlx_lm_for_smoke(monkeypatch, fake_load_v31)
    ok_v31, msg_v31 = convert_mod._smoke_test(str(tmp_path), trust_remote_code=True)
    assert ok_v31 is True, msg_v31
    assert calls_v31 == [(str(tmp_path), {"trust_remote_code": True})]

    # 2. mlx-lm 0.32-style load(path, tokenizer_config=None, trust_remote_code=False)
    calls_v32 = []

    def fake_load_v32(model_path, tokenizer_config=None, trust_remote_code=False):
        calls_v32.append((model_path, tokenizer_config, trust_remote_code))
        return object(), _FakeTokenizer()

    _install_fake_mlx_lm_for_smoke(monkeypatch, fake_load_v32)
    ok_v32, msg_v32 = convert_mod._smoke_test(str(tmp_path), trust_remote_code=True)
    assert ok_v32 is True, msg_v32
    assert calls_v32 == [(str(tmp_path), {"trust_remote_code": True}, True)]


def test_ordinary_smoke_is_fail_closed_without_implicit_retry(tmp_path, monkeypatch):
    from vmlx_engine.commands import convert as convert_mod
    import vmlx_engine.utils.nemotron_latent_moe as latent_moe

    monkeypatch.setattr(latent_moe, "ensure_latent_moe_support", lambda _p: None)
    calls = []

    def failing_load(model_path, **kwargs):
        calls.append((model_path, dict(kwargs)))
        raise ValueError("Loading this model requires trust_remote_code=True")

    _install_fake_mlx_lm_for_smoke(monkeypatch, failing_load)

    ok, msg = convert_mod._smoke_test(str(tmp_path), trust_remote_code=False)
    assert ok is False
    assert "trust_remote_code" in msg
    assert calls == [(str(tmp_path), {})]


@pytest.mark.parametrize("trust_remote_code", [False, True])
def test_convert_command_threads_trust_to_ordinary_smoke(
    tmp_path, monkeypatch, trust_remote_code
):
    from vmlx_engine.commands import convert as convert_mod
    import vmlx_engine.utils.model_inspector as inspector
    import vmlx_engine.utils.nemotron_latent_moe as latent_moe

    model_dir = _write_minimal_model_dir(
        tmp_path / "MiniCPM4-0.5B",
        {"model_type": "minicpm", "architectures": ["MiniCPMForCausalLM"]},
    )
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    captured = {}

    monkeypatch.setattr(inspector, "resolve_model_path", lambda _m: str(model_dir))
    monkeypatch.setattr(
        inspector,
        "inspect_model",
        lambda _p: SimpleNamespace(
            architecture="MiniCPMForCausalLM",
            needs_latent_moe=False,
        ),
    )
    monkeypatch.setattr(inspector, "format_model_info", lambda _info: "info")
    monkeypatch.setattr(convert_mod, "_preflight_check", lambda _info, _bits: None)
    monkeypatch.setattr(latent_moe, "ensure_latent_moe_support", lambda _p: None)
    monkeypatch.setattr(
        convert_mod,
        "_run_conversion",
        lambda **kwargs: captured.setdefault("convert", kwargs),
    )
    monkeypatch.setattr(
        convert_mod,
        "_smoke_test",
        lambda model_path, **kwargs: (
            captured.setdefault("smoke", (model_path, dict(kwargs))),
            (True, "Generated: 'The capital of France is Paris.'"),
        )[1],
    )

    args = argparse.Namespace(
        model=str(model_dir),
        output=str(out_dir),
        bits=4,
        group_size=64,
        mode="default",
        dtype=None,
        force=True,
        skip_verify=False,
        trust_remote_code=trust_remote_code,
        jang_profile=None,
    )
    convert_mod.convert_command(args)

    assert captured["convert"]["trust_remote_code"] is trust_remote_code
    expected_smoke_kwargs = {"trust_remote_code": True} if trust_remote_code else {}
    assert captured["smoke"] == (str(out_dir), expected_smoke_kwargs)


def test_jang_smoke_test_omits_extra_kwargs_by_default_and_forwards_explicit_trust(
    tmp_path, monkeypatch
):
    from vmlx_engine.commands import convert as convert_mod
    from vmlx_engine.utils import jang_loader

    calls = []

    def fake_load_jang_model(model_path, **kwargs):
        calls.append((model_path, dict(kwargs)))
        return object(), _FakeTokenizer()

    monkeypatch.setattr(jang_loader, "load_jang_model", fake_load_jang_model)
    _install_fake_mlx_lm_for_smoke(monkeypatch, lambda *_a, **_kw: None)

    ok_default, msg_default = convert_mod._jang_smoke_test(str(tmp_path))
    ok_false, msg_false = convert_mod._jang_smoke_test(
        str(tmp_path), trust_remote_code=False
    )
    ok_true, msg_true = convert_mod._jang_smoke_test(
        str(tmp_path), trust_remote_code=True
    )

    assert ok_default is True, msg_default
    assert ok_false is True, msg_false
    assert ok_true is True, msg_true
    assert calls == [
        (str(tmp_path), {}),
        (str(tmp_path), {}),
        (str(tmp_path), {"trust_remote_code": True}),
    ]


def _setup_jang_convert_fakes(tmp_path, monkeypatch, convert_model_fn):
    from vmlx_engine.commands import convert as convert_mod
    import vmlx_engine.utils.model_inspector as inspector

    model_dir = _write_minimal_model_dir(
        tmp_path / "MiniCPM4-0.5B",
        {"model_type": "minicpm", "architectures": ["MiniCPMForCausalLM"]},
    )
    out_dir = tmp_path / "out"
    smoke_calls = []

    monkeypatch.setattr(inspector, "resolve_model_path", lambda _m: str(model_dir))
    monkeypatch.setattr(
        inspector,
        "inspect_model",
        lambda _p: SimpleNamespace(param_count_billions=0.5),
    )
    monkeypatch.setattr(inspector, "available_memory_gb", lambda: 128.0)
    monkeypatch.setattr(inspector, "total_memory_gb", lambda: 128.0)
    monkeypatch.setattr(
        convert_mod,
        "_jang_smoke_test",
        lambda model_path, **kwargs: (
            smoke_calls.append((model_path, dict(kwargs))),
            (True, "Generated: 'The capital of France is Paris.'"),
        )[1],
    )

    fake_allocate = types.ModuleType("jang_tools.allocate")
    fake_allocate.JANG_PROFILES = {"JANG_4L": (8, 6, 4)}
    fake_allocate.profile_for_bits = lambda _b: "JANG_4L"
    fake_allocate.estimate_size_gb = lambda _p, _prof: {
        "total_gb": 0.4,
        "avg_bits_approx": 4.0,
    }
    fake_convert = types.ModuleType("jang_tools.convert")
    fake_convert.convert_model = convert_model_fn
    fake_pkg = types.ModuleType("jang_tools")
    fake_pkg.allocate = fake_allocate
    fake_pkg.convert = fake_convert
    monkeypatch.setitem(sys.modules, "jang_tools", fake_pkg)
    monkeypatch.setitem(sys.modules, "jang_tools.allocate", fake_allocate)
    monkeypatch.setitem(sys.modules, "jang_tools.convert", fake_convert)

    return convert_mod, model_dir, out_dir, smoke_calls


@pytest.mark.parametrize("trust_remote_code", [False, True])
def test_jang_convert_command_threads_trust_when_convert_model_accepts_it(
    tmp_path, monkeypatch, trust_remote_code
):
    seen_convert = {}

    def fake_convert_model(
        model_path,
        output_path,
        target_bits=2.5,
        profile=None,
        quantization_method="mse",
        calibration_method="weights",
        imatrix_path=None,
        use_awq=False,
        awq_alpha=0.25,
        trust_remote_code=False,
    ):
        seen_convert["trust_remote_code"] = trust_remote_code
        Path(output_path).mkdir(parents=True, exist_ok=True)
        return {"actual_bits": 4.0, "total_weight_gb": 0.4}

    convert_mod, model_dir, out_dir, smoke_calls = _setup_jang_convert_fakes(
        tmp_path, monkeypatch, fake_convert_model
    )

    args = argparse.Namespace(
        model=str(model_dir),
        output=str(out_dir),
        force=False,
        jang_profile="JANG_4L",
        jang_method="rtn",
        group_size=None,
        calibration_method="weights",
        imatrix_path=None,
        use_awq=False,
        awq_alpha=0.25,
        skip_verify=False,
        trust_remote_code=trust_remote_code,
    )
    convert_mod._jang_convert_command(args)

    assert seen_convert["trust_remote_code"] is trust_remote_code
    expected_smoke_kwargs = {"trust_remote_code": True} if trust_remote_code else {}
    assert smoke_calls == [(str(out_dir), expected_smoke_kwargs)]


def test_jang_convert_command_warns_when_convert_model_lacks_trust_param_and_still_verifies_with_trust(
    tmp_path, monkeypatch, capsys
):
    seen_convert = {}

    # Exact current jang_tools.convert.convert_model shape without trust_remote_code
    def legacy_convert_model(
        model_path,
        output_path,
        target_bits=2.5,
        profile=None,
        quantization_method="mse",
        calibration_method="weights",
        imatrix_path=None,
        use_awq=False,
        awq_alpha=0.25,
    ):
        seen_convert["called"] = True
        Path(output_path).mkdir(parents=True, exist_ok=True)
        return {"actual_bits": 4.0, "total_weight_gb": 0.4}

    convert_mod, model_dir, out_dir, smoke_calls = _setup_jang_convert_fakes(
        tmp_path, monkeypatch, legacy_convert_model
    )

    args = argparse.Namespace(
        model=str(model_dir),
        output=str(out_dir),
        force=False,
        jang_profile="JANG_4L",
        jang_method="rtn",
        group_size=None,
        calibration_method="activations",
        imatrix_path=None,
        use_awq=False,
        awq_alpha=0.25,
        skip_verify=False,
        trust_remote_code=True,
    )
    convert_mod._jang_convert_command(args)

    out = capsys.readouterr().out
    assert seen_convert["called"] is True
    assert "does not accept trust_remote_code" in out
    assert "activation" in out.lower()
    assert smoke_calls == [(str(out_dir), {"trust_remote_code": True})]


def test_finish_zaya_conversion_threads_trust_to_jang_smoke(tmp_path, monkeypatch):
    from vmlx_engine.commands import convert as convert_mod

    smoke_calls = []
    monkeypatch.setattr(
        convert_mod,
        "_jang_smoke_test",
        lambda model_path, **kwargs: (
            smoke_calls.append((model_path, dict(kwargs))),
            (True, "Generated: 'ok'"),
        )[1],
    )

    convert_mod._finish_zaya_conversion(tmp_path, skip_verify=False)
    convert_mod._finish_zaya_conversion(
        tmp_path, skip_verify=False, trust_remote_code=False
    )
    convert_mod._finish_zaya_conversion(
        tmp_path, skip_verify=False, trust_remote_code=True
    )

    assert smoke_calls == [
        (str(tmp_path), {}),
        (str(tmp_path), {}),
        (str(tmp_path), {"trust_remote_code": True}),
    ]


@pytest.mark.parametrize("supports_cli_flag", [False, True])
def test_zaya_routes_propagate_trust_remote_code(
    tmp_path, monkeypatch, capsys, supports_cli_flag
):
    from vmlx_engine.commands import convert as convert_mod
    import vmlx_engine.utils.model_inspector as inspector

    model_dir = _write_minimal_model_dir(
        tmp_path / "ZAYA1-8B",
        {"model_type": "zaya", "architectures": ["ZayaForCausalLM"]},
    )
    out_uniform = tmp_path / "out-uniform"
    out_jang = tmp_path / "out-jang"
    calls = []

    monkeypatch.setattr(inspector, "resolve_model_path", lambda _m: str(model_dir))
    monkeypatch.setattr(
        inspector,
        "inspect_model",
        lambda _p: SimpleNamespace(
            architecture="ZayaForCausalLM",
            needs_latent_moe=False,
            param_count_billions=1.8,
        ),
    )
    monkeypatch.setattr(inspector, "format_model_info", lambda _info: "ZAYA info")
    monkeypatch.setattr(inspector, "available_memory_gb", lambda: 128.0)
    monkeypatch.setattr(inspector, "total_memory_gb", lambda: 128.0)
    monkeypatch.setattr(convert_mod, "_preflight_check", lambda _info, _bits: None)
    monkeypatch.setattr(
        convert_mod,
        "_zaya_converter_supports_trust_remote_code",
        lambda _module: supports_cli_flag,
    )
    monkeypatch.setattr(
        convert_mod,
        "_run_zaya_converter_subprocess",
        lambda **kwargs: calls.append(("subproc", kwargs)),
    )
    monkeypatch.setattr(
        convert_mod,
        "_finish_zaya_conversion",
        lambda output_dir, **kwargs: calls.append(("finish", output_dir, dict(kwargs))),
    )

    fake_allocate = types.ModuleType("jang_tools.allocate")
    fake_allocate.JANG_PROFILES = {"JANG_4L": (8, 6, 4)}
    fake_allocate.profile_for_bits = lambda _b: "JANG_4L"
    fake_pkg = types.ModuleType("jang_tools")
    fake_pkg.allocate = fake_allocate
    monkeypatch.setitem(sys.modules, "jang_tools", fake_pkg)
    monkeypatch.setitem(sys.modules, "jang_tools.allocate", fake_allocate)

    # Uniform ZAYA route
    convert_mod.convert_command(
        argparse.Namespace(
            model=str(model_dir),
            output=str(out_uniform),
            bits=4,
            group_size=32,
            mode="default",
            dtype=None,
            force=False,
            skip_verify=False,
            trust_remote_code=True,
            jang_profile=None,
        )
    )

    # JANG ZAYA route
    convert_mod._jang_convert_command(
        argparse.Namespace(
            model=str(model_dir),
            output=str(out_jang),
            force=False,
            jang_profile="JANG_4L",
            jang_method="rtn",
            group_size=32,
            calibration_method="weights",
            imatrix_path=None,
            use_awq=False,
            awq_alpha=0.25,
            skip_verify=False,
            trust_remote_code=True,
        )
    )

    out = capsys.readouterr().out
    subprocs = [c[1] for c in calls if c[0] == "subproc"]
    finishes = [(c[1], c[2]) for c in calls if c[0] == "finish"]

    assert len(subprocs) == 2
    if supports_cli_flag:
        assert "--trust-remote-code" in subprocs[0]["extra_args"]
        assert "--trust-remote-code" in subprocs[1]["extra_args"]
    else:
        assert "--trust-remote-code" not in subprocs[0]["extra_args"]
        assert "--trust-remote-code" not in subprocs[1]["extra_args"]
        assert "does not accept --trust-remote-code" in out

    assert finishes == [
        (out_uniform, {"skip_verify": False, "trust_remote_code": True}),
        (out_jang, {"skip_verify": False, "trust_remote_code": True}),
    ]


@pytest.mark.parametrize("route", ["v2", "v1", "codebook"])
@pytest.mark.parametrize("trust_remote_code", [False, True])
def test_load_jang_model_forwards_trust_only_when_true(
    tmp_path, monkeypatch, route, trust_remote_code
):
    from vmlx_engine.utils import jang_loader

    (tmp_path / "config.json").write_text('{"model_type":"test"}')
    (tmp_path / "jang_config.json").write_text(
        json.dumps(
            {
                "version": 2 if route != "v1" else 1,
                "format": "jang",
                "weight_format": "affine",
                "quantization": {},
            }
        )
    )
    expected = (object(), object())
    captured = {}

    monkeypatch.setattr(
        "vmlx_engine.model_bundle_integrity.prepare_model_bundle_for_load",
        lambda p, allow_download=True: (str(p), None),
    )

    monkeypatch.setattr(
        jang_loader, "_is_codebook_vq_model", lambda _p: route == "codebook"
    )
    monkeypatch.setattr(jang_loader, "_is_v2_model", lambda _p: route == "v2")
    monkeypatch.setattr(
        jang_loader, "_ensure_jang_family_runtime_supported", lambda _p, _c: None
    )
    monkeypatch.setattr(
        "vmlx_engine.models.ernie4_5.register.finalize_ernie4_5_runtime",
        lambda _m, _p: None,
    )
    monkeypatch.setattr(
        "vmlx_engine.utils.nanbeige_runtime.validate_nanbeige_loop_cache_contract",
        lambda *_a, **_kw: None,
    )

    if route == "v2":
        monkeypatch.setattr(
            jang_loader,
            "_load_jang_v2",
            lambda path, jang_cfg, **kwargs: (
                captured.update(kwargs),
                expected,
            )[1],
        )
    elif route == "v1":
        monkeypatch.setattr(
            jang_loader,
            "_load_jang_v1",
            lambda path, jang_cfg, config_path, **kwargs: (
                captured.update(kwargs),
                expected,
            )[1],
        )
    else:
        monkeypatch.setattr(
            jang_loader,
            "_load_codebook_vq_model",
            lambda path, jang_cfg, **kwargs: (
                captured.update(kwargs),
                expected,
            )[1],
        )

    if trust_remote_code:
        res = jang_loader.load_jang_model(
            tmp_path, config_manager=object(), trust_remote_code=True
        )
        assert captured.get("trust_remote_code") is True
    else:
        res = jang_loader.load_jang_model(tmp_path, config_manager=object())
        assert "trust_remote_code" not in captured

    assert res is expected


def test_load_jang_v2_tokenizer_options_preserve_default_and_honor_explicit_trust(
    tmp_path, monkeypatch
):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import utils as mlx_lm_utils
    from vmlx_engine.utils import jang_loader

    class _DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 4, bias=False)

        def sanitize(self, weights):
            return weights

    def _run_case(model_type: str, trust_remote_code: bool):
        case_dir = tmp_path / f"v2_{model_type}_{trust_remote_code}"
        case_dir.mkdir()
        cfg = {"model_type": model_type, "eos_token_id": 2}
        (case_dir / "config.json").write_text(json.dumps(cfg))
        jang_cfg = {
            "version": 2,
            "format": "jang",
            "weight_format": "affine",
            "quantization": {"actual_bits": 4.0},
        }
        (case_dir / "jang_config.json").write_text(json.dumps(jang_cfg))
        mx.save_safetensors(
            str(case_dir / "model.safetensors"),
            {"linear.weight": mx.zeros((4, 4), dtype=mx.float16)},
        )

        tok_calls = []

        def fake_load_tokenizer(path, **kwargs):
            tok_calls.append((path, dict(kwargs)))
            return _FakeTokenizer()

        monkeypatch.setattr(mlx_lm_utils, "load_config", lambda _p: dict(cfg))
        monkeypatch.setattr(
            mlx_lm_utils,
            "load_model",
            lambda _p, lazy=True, strict=False, model_config=None: (
                _DummyModel(),
                dict(model_config or cfg),
            ),
        )
        monkeypatch.setattr(mlx_lm_utils, "load_tokenizer", fake_load_tokenizer)

        if trust_remote_code:
            jang_loader._load_jang_v2(
                case_dir, jang_cfg, skip_eval=True, trust_remote_code=True
            )
        else:
            jang_loader._load_jang_v2(case_dir, jang_cfg, skip_eval=True)
        return tok_calls

    # Non-MiniCPM default: NO tokenizer_config_extra
    calls_llama_false = _run_case("llama", False)
    assert calls_llama_false == [(tmp_path / "v2_llama_False", {"eos_token_ids": 2})]

    # Non-MiniCPM explicit trust: exact tokenizer_config_extra={"trust_remote_code": True}
    calls_llama_true = _run_case("llama", True)
    assert calls_llama_true == [
        (
            tmp_path / "v2_llama_True",
            {
                "eos_token_ids": 2,
                "tokenizer_config_extra": {"trust_remote_code": True},
            },
        )
    ]

    # MiniCPM default: preserves existing PreTrainedConfig + trust_remote_code=False fallback
    calls_minicpm_false = _run_case("minicpm", False)
    assert len(calls_minicpm_false) == 1
    assert calls_minicpm_false[0][1]["tokenizer_config_extra"]["trust_remote_code"] is False
    assert "config" in calls_minicpm_false[0][1]["tokenizer_config_extra"]

    # MiniCPM explicit trust: honors explicit opt-in trust_remote_code=True
    calls_minicpm_true = _run_case("minicpm", True)
    assert calls_minicpm_true == [
        (
            tmp_path / "v2_minicpm_True",
            {
                "eos_token_ids": 2,
                "tokenizer_config_extra": {"trust_remote_code": True},
            },
        )
    ]


def test_load_jang_v1_tokenizer_trust_propagation(tmp_path, monkeypatch):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import utils as mlx_lm_utils
    from vmlx_engine.utils import jang_loader

    class _DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 4, bias=False)

        def sanitize(self, weights):
            return weights

    cfg = {"model_type": "llama", "eos_token_id": 2}
    jang_cfg = {"format": "jang", "format_version": "1.0", "quantization": {"block_size": 64}}
    config_path = tmp_path / "jang_config.json"
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    config_path.write_text(json.dumps(jang_cfg))

    tok_calls = []

    def fake_load_tokenizer(path, **kwargs):
        tok_calls.append((path, dict(kwargs)))
        return _FakeTokenizer()

    monkeypatch.setattr(mlx_lm_utils, "load_config", lambda _p: dict(cfg))
    monkeypatch.setattr(
        mlx_lm_utils,
        "load_model",
        lambda _p, lazy=True, strict=False, **_kw: (_DummyModel(), dict(cfg)),
    )
    monkeypatch.setattr(mlx_lm_utils, "load_tokenizer", fake_load_tokenizer)
    monkeypatch.setattr(
        jang_loader,
        "_repack_jang_to_mlx",
        lambda _p, _bs, _cfg: ({"linear.weight": mx.zeros((4, 4), dtype=mx.float16)}, None),
    )

    jang_loader._load_jang_v1(tmp_path, jang_cfg, config_path)
    jang_loader._load_jang_v1(
        tmp_path, jang_cfg, config_path, trust_remote_code=True
    )

    assert tok_calls == [
        (tmp_path, {"eos_token_ids": 2}),
        (
            tmp_path,
            {
                "tokenizer_config_extra": {"trust_remote_code": True},
                "eos_token_ids": 2,
            },
        ),
    ]


@pytest.mark.parametrize("route", ["v2", "v1"])
@pytest.mark.parametrize("trust_remote_code", [False, True])
def test_load_jang_vlm_model_forwards_trust_only_when_true(
    tmp_path, monkeypatch, route, trust_remote_code
):
    from vmlx_engine.utils import jang_loader

    (tmp_path / "config.json").write_text('{"model_type":"qwen3_vl"}')
    (tmp_path / "jang_config.json").write_text(
        json.dumps(
            {
                "version": 2 if route == "v2" else 1,
                "format": "jang",
                "weight_format": "affine",
                "quantization": {},
            }
        )
    )
    expected = (object(), object())
    captured = {}

    monkeypatch.setattr(
        "vmlx_engine.model_bundle_integrity.prepare_model_bundle_for_load",
        lambda p, allow_download=True: (str(p), None),
    )

    monkeypatch.setattr(jang_loader, "_is_v2_model", lambda _p: route == "v2")
    monkeypatch.setattr(
        jang_loader, "_ensure_jang_family_runtime_supported", lambda _p, _c: None
    )

    if route == "v2":
        monkeypatch.setattr(
            jang_loader,
            "_load_jang_v2_vlm",
            lambda path, jang_cfg, **kwargs: (captured.update(kwargs), expected)[1],
        )
    else:
        monkeypatch.setattr(
            jang_loader,
            "_load_jang_v1_vlm",
            lambda path, jang_cfg, config_path, **kwargs: (
                captured.update(kwargs),
                expected,
            )[1],
        )

    if trust_remote_code:
        res = jang_loader.load_jang_vlm_model(tmp_path, trust_remote_code=True)
        assert captured.get("trust_remote_code") is True
    else:
        res = jang_loader.load_jang_vlm_model(tmp_path)
        assert "trust_remote_code" not in captured

    assert res is expected


def test_jang_vlm_processor_and_build_vlm_processor_propagate_trust(
    tmp_path, monkeypatch
):
    from vmlx_engine.utils import jang_loader

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "custom_vl"}))

    # 1. _load_jang_vlm_processor -> load_image_processor, load_processor, and _build_vlm_processor fallback
    ip_calls = []
    lp_calls = []
    fallback_calls = []

    fake_vlm_utils = types.ModuleType("mlx_vlm.utils")
    fake_vlm_utils.load_image_processor = lambda p, **kw: (
        ip_calls.append((p, dict(kw))),
        None,
    )[1]

    def fake_load_processor(p, add_detokenizer=True, eos_token_ids=None, **kw):
        lp_calls.append((p, add_detokenizer, eos_token_ids, dict(kw)))
        raise ValueError("force fallback to _build_vlm_processor")

    fake_vlm_utils.load_processor = fake_load_processor
    fake_vlm_utils.StoppingCriteria = lambda eos, tok: ("stop", eos)
    fake_vlm_tok = types.ModuleType("mlx_vlm.tokenizer_utils")
    fake_vlm_tok.load_tokenizer = lambda _p, return_tokenizer=False: (lambda tok: ("detok", tok))
    fake_vlm_pkg = types.ModuleType("mlx_vlm")
    fake_vlm_pkg.utils = fake_vlm_utils
    fake_vlm_pkg.tokenizer_utils = fake_vlm_tok

    monkeypatch.setitem(sys.modules, "mlx_vlm", fake_vlm_pkg)
    monkeypatch.setitem(sys.modules, "mlx_vlm.utils", fake_vlm_utils)
    monkeypatch.setitem(sys.modules, "mlx_vlm.tokenizer_utils", fake_vlm_tok)

    orig_build = jang_loader._build_vlm_processor
    monkeypatch.setattr(
        jang_loader,
        "_build_vlm_processor",
        lambda path, eos=None, **kw: (
            fallback_calls.append((path, eos, dict(kw))),
            SimpleNamespace(),
        )[1],
    )

    dummy_model = SimpleNamespace(config=SimpleNamespace(model_type="custom_vl", eos_token_id=2))
    jang_loader._load_jang_vlm_processor(tmp_path, dummy_model)
    jang_loader._load_jang_vlm_processor(
        tmp_path, dummy_model, trust_remote_code=True
    )

    assert ip_calls == [
        (tmp_path, {}),
        (tmp_path, {"trust_remote_code": True}),
    ]
    assert lp_calls == [
        (tmp_path, True, 2, {}),
        (tmp_path, True, 2, {"trust_remote_code": True}),
    ]
    assert fallback_calls == [
        (tmp_path, 2, {}),
        (tmp_path, 2, {"trust_remote_code": True}),
    ]

    # 2. _build_vlm_processor directly -> AutoTokenizer.from_pretrained & AutoImageProcessor.from_pretrained
    monkeypatch.setattr(jang_loader, "_build_vlm_processor", orig_build)
    from transformers import AutoImageProcessor, AutoTokenizer

    auto_tok_calls = []
    auto_ip_calls = []

    monkeypatch.setattr(
        AutoTokenizer,
        "from_pretrained",
        staticmethod(
            lambda model_path, **kw: (
                auto_tok_calls.append((model_path, dict(kw))),
                SimpleNamespace(eos_token_ids=[2]),
            )[1]
        ),
    )
    monkeypatch.setattr(
        AutoImageProcessor,
        "from_pretrained",
        staticmethod(
            lambda model_path, **kw: (
                auto_ip_calls.append((model_path, dict(kw))),
                SimpleNamespace(),
            )[1]
        ),
    )

    jang_loader._build_vlm_processor(tmp_path, eos_token_id=2)
    jang_loader._build_vlm_processor(
        tmp_path, eos_token_id=2, trust_remote_code=True
    )

    assert auto_tok_calls == [
        (tmp_path, {}),
        (tmp_path, {"trust_remote_code": True}),
    ]
    assert auto_ip_calls == [
        (tmp_path, {}),
        (tmp_path, {"trust_remote_code": True}),
    ]

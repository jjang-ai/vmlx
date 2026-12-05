"""Stamped reasoning-effort clamp — out-of-set effort must never be silent.

Field-failure class this pins (2026-08-15 directive): a client sends a
generic OpenAI tier ("high") to a bundle stamped low/medium/xhigh; the chat
template ignores the unknown value and silently renders its default tier,
so the user believes they got "high" while the model ran something else.
The policy coerces to the NEAREST stamped tier and logs the substitution.
DSV4 keeps its strict 400 encoder and Hy3 its own normalizer — both are
skipped by the policy.
"""

from __future__ import annotations

import logging

import pytest

import vmlx_engine.server as server


@pytest.fixture()
def stamped(monkeypatch):
    def fake_contract(bundle_path):
        return ("low", "medium", "xhigh"), "medium"

    monkeypatch.setattr(
        server, "_stamped_reasoning_effort_contract", fake_contract
    )
    monkeypatch.setattr(server, "_is_hy3_model", lambda _k: False)
    monkeypatch.setattr(
        server, "_model_family_for_defaults", lambda _k="": "qwen3_8"
    )
    return None


def test_in_set_effort_passes_through_unchanged(stamped):
    chat, ct = {}, {"reasoning_effort": "medium"}
    server._apply_stamped_effort_policy(chat, ct, model_key="/tmp/bundle")
    assert ct["reasoning_effort"] == "medium"
    assert "reasoning_effort" not in chat


def test_out_of_set_high_coerces_to_nearest_stamped_tier(stamped, caplog):
    chat, ct = {}, {"reasoning_effort": "high"}
    with caplog.at_level(logging.WARNING):
        server._apply_stamped_effort_policy(chat, ct, model_key="/tmp/bundle")
    # "high" sits between medium and xhigh on the ladder. At equal distance,
    # the high-tier API intent resolves upward to Qwen4Exp's xhigh spelling.
    assert ct["reasoning_effort"] == "xhigh"
    assert chat["reasoning_effort"] == ct["reasoning_effort"]
    assert any(
        "not in this bundle's stamped set" in rec.message for rec in caplog.records
    )


def test_unknown_token_falls_to_stamped_default_with_notice(stamped, caplog):
    chat, ct = {}, {"reasoning_effort": "turbo"}
    with caplog.at_level(logging.WARNING):
        server._apply_stamped_effort_policy(chat, ct, model_key="/tmp/bundle")
    assert ct["reasoning_effort"] == "medium"
    assert any(
        "not in this bundle's stamped set" in rec.message for rec in caplog.records
    )


def test_dsv4_family_is_skipped(monkeypatch):
    monkeypatch.setattr(
        server,
        "_stamped_reasoning_effort_contract",
        lambda _p: (("low", "high"), "low"),
    )
    monkeypatch.setattr(server, "_is_hy3_model", lambda _k: False)
    monkeypatch.setattr(
        server, "_model_family_for_defaults", lambda _k="": "deepseek_v4"
    )
    chat, ct = {}, {"reasoning_effort": "medium"}
    server._apply_stamped_effort_policy(chat, ct, model_key="/tmp/bundle")
    # untouched — DSV4's own encoder must keep rejecting loudly
    assert ct["reasoning_effort"] == "medium"
    assert "reasoning_effort" not in chat


def test_hy3_family_is_skipped(monkeypatch):
    monkeypatch.setattr(
        server,
        "_stamped_reasoning_effort_contract",
        lambda _p: (("low", "high"), "low"),
    )
    monkeypatch.setattr(server, "_is_hy3_model", lambda _k: True)
    chat, ct = {}, {"reasoning_effort": "no_think"}
    server._apply_stamped_effort_policy(chat, ct, model_key="/tmp/bundle")
    assert ct["reasoning_effort"] == "no_think"


def test_unstamped_bundle_is_untouched(monkeypatch):
    monkeypatch.setattr(
        server, "_stamped_reasoning_effort_contract", lambda _p: ((), None)
    )
    monkeypatch.setattr(server, "_is_hy3_model", lambda _k: False)
    monkeypatch.setattr(
        server, "_model_family_for_defaults", lambda _k="": "qwen3_6"
    )
    chat, ct = {}, {"reasoning_effort": "high"}
    server._apply_stamped_effort_policy(chat, ct, model_key="/tmp/bundle")
    assert ct["reasoning_effort"] == "high"
    assert "reasoning_effort" not in chat


def test_embedded_qwen38_effort_stamp_is_authoritative(tmp_path):
    import json

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_exp",
                "jang_config": {
                    "reasoning": {
                        "supported_reasoning_efforts": ["low", "medium", "xhigh"],
                        "default_reasoning_effort": "xhigh",
                    }
                },
            }
        )
    )

    assert server._stamped_reasoning_effort_contract(str(tmp_path)) == (
        ("low", "medium", "xhigh"),
        "xhigh",
    )


# ---------------------------------------------------------------------------
# Responses-route surface (#175): the non-stream door serializes through
# pydantic, so the additive records must survive model validation. The
# nested-incomplete_details pin is a regression test — dict[str, str]
# rejected the length terminal's context_exhaustion record on the
# NON-stream door only (the stream terminal snapshot is a raw dict).
# ---------------------------------------------------------------------------


def test_responses_object_accepts_nested_context_exhaustion():
    from vmlx_engine.api.models import ResponsesObject

    obj = ResponsesObject(
        model="m",
        status="incomplete",
        incomplete_details={
            "reason": "max_output_tokens",
            "context_exhaustion": {
                "prompt_tokens": 5,
                "requested_max_tokens": 100,
                "clamped_max_tokens": 50,
                "declared_context_tokens": 55,
            },
        },
    )
    dumped = obj.model_dump()
    assert (
        dumped["incomplete_details"]["context_exhaustion"]["clamped_max_tokens"]
        == 50
    )


def test_responses_object_carries_effort_substitution_additively():
    from vmlx_engine.api.models import ResponsesObject

    record = {
        "requested_effort": "high",
        "effective_effort": "xhigh",
        "stamped_levels": ["low", "medium", "xhigh"],
    }
    obj = ResponsesObject(model="m", effort_substitution=record)
    assert obj.model_dump()["effort_substitution"] == record
    # default stays None so unaffected responses are byte-stable
    assert ResponsesObject(model="m").effort_substitution is None


def test_policy_with_request_id_feeds_responses_finalize_pop(monkeypatch):
    from vmlx_engine.context_limits import pop_effort_substitution

    monkeypatch.setattr(
        server,
        "_stamped_reasoning_effort_contract",
        lambda _p: (("low", "medium", "xhigh"), "medium"),
    )
    monkeypatch.setattr(server, "_is_hy3_model", lambda _k: False)
    monkeypatch.setattr(
        server, "_model_family_for_defaults", lambda _k="": "qwen3_8"
    )
    chat, ct = {}, {"reasoning_effort": "high"}
    server._apply_stamped_effort_policy(
        chat, ct, model_key="/tmp/bundle", request_id="resp_deadbeef0001"
    )
    assert ct["reasoning_effort"] == "xhigh"
    record = pop_effort_substitution("resp_deadbeef0001")
    assert record == {
        "requested_effort": "high",
        "effective_effort": "xhigh",
        "stamped_levels": ["low", "medium", "xhigh"],
    }
    # pop cleared it — the finalize surface consumes exactly once
    assert pop_effort_substitution("resp_deadbeef0001") is None


@pytest.mark.parametrize("family", ["glm5_next", "naive_n05_flash"])
@pytest.mark.parametrize("effort", ["LOW", " low ", "High", " MAX "])
@pytest.mark.parametrize("placement", ["generation", "template", "both"])
def test_native_literal_effort_is_canonicalized(monkeypatch, family, effort, placement):
    monkeypatch.setattr(server, "_stamped_reasoning_effort_contract",
                        lambda _p: (("low", "high", "max"), "max"))
    monkeypatch.setattr(server, "_is_hy3_model", lambda _k: False)
    monkeypatch.setattr(server, "_model_family_for_defaults", lambda _k: family)
    chat = {"reasoning_effort": effort} if placement != "template" else {}
    ct = {"reasoning_effort": effort} if placement != "generation" else {}
    server._apply_stamped_effort_policy(chat, ct, model_key="/tmp/bundle")
    expected = effort.strip().lower()
    assert ct["reasoning_effort"] == expected
    if placement != "template":
        assert chat["reasoning_effort"] == expected
    else:
        assert "reasoning_effort" not in chat


@pytest.mark.parametrize("family", ["glm5_next", "naive_n05_flash"])
@pytest.mark.parametrize("top,nested,expected", [("high", "low", "low"),
    ("low", "high", "high"), ("max", " low ", "low"),
    ("max", " HIGH ", "high"), ("max", "medium", "high")])
def test_native_nested_effort_selection_reaches_engine(monkeypatch, family, top, nested, expected):
    monkeypatch.setattr(server, "_stamped_reasoning_effort_contract",
                        lambda _p: (("low", "high", "max"), "max"))
    monkeypatch.setattr(server, "_is_hy3_model", lambda _k: False)
    monkeypatch.setattr(server, "_model_family_for_defaults", lambda _k: family)
    chat, ct = {}, {"reasoning_effort": nested}
    server._forward_reasoning_effort_kwargs(chat, ct, top)
    server._apply_stamped_effort_policy(chat, ct, model_key="/tmp/bundle")
    assert ct["reasoning_effort"] == expected
    assert chat["reasoning_effort"] == expected


def test_qwen4_moe_off_effort_is_never_coerced_to_high(monkeypatch, tmp_path):
    """reasoning_effort='off' on a low/high/xhigh bundle must stay off, not coerce to 'high'."""
    import json
    from types import SimpleNamespace

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    (tmp_path / "jang_config.json").write_text(
        json.dumps(
            {
                "reasoning": {
                    "supported": True,
                    "default": "on",
                    "supported_reasoning_efforts": ["low", "high", "xhigh"],
                    "default_reasoning_effort": "high",
                    "off_effort": "off",
                },
                "chat": {
                    "sampling_modes": {
                        "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
                        "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5},
                    }
                },
            }
        )
    )
    monkeypatch.setattr(server, "_model_path", str(tmp_path))
    monkeypatch.setattr(server, "_is_hy3_model", lambda _k: False)
    monkeypatch.setattr(server, "_is_hy4_model", lambda _k: False)
    monkeypatch.setattr(server, "_model_family_for_defaults", lambda _k="": "qwen4_moe")
    server._jang_sampling_modes_cache.pop(str(tmp_path), None)

    chat, ct = {}, {"reasoning_effort": "off"}
    server._apply_stamped_effort_policy(chat, ct, model_key=str(tmp_path))
    assert chat["enable_thinking"] is False
    assert ct["enable_thinking"] is False
    assert ct["reasoning_effort"] == "off"

    req = SimpleNamespace(
        model=str(tmp_path),
        reasoning_effort="off",
        temperature=None,
        top_p=None,
        top_k=None,
        min_p=None,
        repetition_penalty=None,
        presence_penalty=None,
        frequency_penalty=None,
    )
    server._apply_bundle_sampling_mode(chat, req)
    assert chat["temperature"] == pytest.approx(0.7)
    assert chat["top_p"] == pytest.approx(0.8)
    assert chat["presence_penalty"] == pytest.approx(1.5)


def test_qwen4_moe_explicit_thinking_false_drops_conflicting_effort(monkeypatch):
    monkeypatch.setattr(
        server, "_stamped_reasoning_effort_contract", lambda _p: (("low", "high", "xhigh"), "high")
    )
    monkeypatch.setattr(server, "_is_hy3_model", lambda _k: False)
    monkeypatch.setattr(server, "_is_hy4_model", lambda _k: False)
    monkeypatch.setattr(server, "_model_family_for_defaults", lambda _k="": "qwen4_moe")

    chat = {"enable_thinking": False, "reasoning_effort": "high"}
    ct = {"enable_thinking": False, "reasoning_effort": "high"}
    server._apply_stamped_effort_policy(chat, ct, model_key="/tmp/bundle")
    assert "reasoning_effort" not in chat
    assert "reasoning_effort" not in ct


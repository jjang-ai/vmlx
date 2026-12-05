"""Regression tests for folding system/developer roles on strict chat templates (#311).

Templates such as ``mlx-community/Mistral-7B-Instruct-v0.3-4bit`` and Gemma 2
require strictly alternating ``user``/``assistant`` roles and raise a Jinja
``TemplateError`` when a ``system`` or ``developer`` message is present.
"""

from __future__ import annotations

import asyncio
import copy
from types import SimpleNamespace

import pytest
from jinja2 import Environment, TemplateError

from vmlx_engine.api.tool_calling import check_and_inject_fallback_tools
from vmlx_engine.distributed.engine import DistributedEngine
from vmlx_engine.engine.batched import BatchedEngine
from vmlx_engine.engine.simple import SimpleEngine
from vmlx_engine.utils.chat_template_kwargs import (
    fold_system_messages_for_template,
    has_system_role_messages,
    render_chat_template_with_fallback,
)

# Exact default chat_template shipped in mlx-community/Mistral-7B-Instruct-v0.3-4bit.
MISTRAL_V03_DEFAULT_TEMPLATE = (
    "{{bos_token}}"
    "{% for message in messages %}"
    "{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}"
    "{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}"
    "{% endif %}"
    "{% if message['role'] == 'user' %}"
    "{{ ' [INST] ' + message['content'] + ' [/INST]' }}"
    "{% elif message['role'] == 'assistant' %}"
    "{{ ' ' + message['content'] + ' ' + eos_token}}"
    "{% else %}"
    "{{ raise_exception('Only user and assistant roles are supported!') }}"
    "{% endif %}"
    "{% endfor %}"
)

GEMMA2_TEMPLATE = (
    "{{bos_token}}"
    "{% if messages[0]['role'] == 'system' %}"
    "{{ raise_exception('System role not supported') }}"
    "{% endif %}"
    "{% for message in messages %}"
    "{% if message['role'] == 'system' or message['role'] == 'developer' %}"
    "{{ raise_exception('System role not supported') }}"
    "{% endif %}"
    "<start_of_turn>{{ message['role'] }}\n{{ message['content'] }}<end_of_turn>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}"
)


class _JinjaTokenizer:
    bos_token = "<s>"
    eos_token = "</s>"

    def __init__(self, template_str: str, *, reject_kwarg: str | None = None):
        env = Environment()

        def raise_exception(msg: str) -> str:
            raise TemplateError(msg)

        env.globals["raise_exception"] = raise_exception
        self._tmpl = env.from_string(template_str)
        self._reject_kwarg = reject_kwarg
        self.calls: list[tuple[list[dict], dict]] = []

    def apply_chat_template(
        self,
        messages,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs,
    ):
        self.calls.append((copy.deepcopy(messages), dict(kwargs)))
        if self._reject_kwarg and self._reject_kwarg in kwargs:
            raise TypeError(f"unexpected keyword argument {self._reject_kwarg!r}")
        return self._tmpl.render(
            messages=messages,
            bos_token=self.bos_token,
            eos_token=self.eos_token,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )

    def encode(self, text: str, add_special_tokens: bool = True):
        return list(range(len(text.split())))


def test_fold_system_messages_shapes_and_immutability():
    # Leading system + developer into first user without mutating inputs
    original = [
        {"role": "system", "content": "Rule 1"},
        {"role": "developer", "content": [{"type": "text", "text": "Rule 2"}]},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
        {"role": "user", "content": "Next"},
    ]
    snapshot = copy.deepcopy(original)
    folded = fold_system_messages_for_template(original)
    assert original == snapshot
    assert folded == [
        {"role": "user", "content": "Rule 1\n\nRule 2\n\nHello"},
        {"role": "assistant", "content": "Hi there"},
        {"role": "user", "content": "Next"},
    ]

    # Empty/whitespace system message is dropped cleanly
    assert fold_system_messages_for_template(
        [{"role": "system", "content": "   "}, {"role": "user", "content": "Hi"}]
    ) == [{"role": "user", "content": "Hi"}]

    # System-only conversation becomes a single user turn
    assert fold_system_messages_for_template(
        [{"role": "system", "content": "Standalone instruction"}]
    ) == [{"role": "user", "content": "Standalone instruction"}]

    # Leading system before assistant preserves user-first alternation
    assert fold_system_messages_for_template(
        [
            {"role": "system", "content": "System"},
            {"role": "assistant", "content": "Ready"},
            {"role": "user", "content": "Go"},
        ]
    ) == [
        {"role": "user", "content": "System"},
        {"role": "assistant", "content": "Ready"},
        {"role": "user", "content": "Go"},
    ]

    # Mid-conversation and trailing system messages preserve alternation
    assert fold_system_messages_for_template(
        [
            {"role": "user", "content": "U1"},
            {"role": "assistant", "content": "A1"},
            {"role": "system", "content": "Mid"},
            {"role": "user", "content": "U2"},
        ]
    ) == [
        {"role": "user", "content": "U1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "Mid\n\nU2"},
    ]
    assert fold_system_messages_for_template(
        [{"role": "user", "content": "U1"}, {"role": "system", "content": "Tail"}]
    ) == [{"role": "user", "content": "U1\n\nTail"}]
    assert fold_system_messages_for_template(
        [
            {"role": "user", "content": "U1"},
            {"role": "assistant", "content": "A1"},
            {"role": "system", "content": "Tail"},
        ]
    ) == [
        {"role": "user", "content": "U1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "Tail"},
    ]


def test_fold_system_messages_preserves_multimodal_user_parts():
    original = [
        {"role": "system", "content": "Be concise."},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                {"type": "text", "text": "Describe this image."},
            ],
        },
    ]
    snapshot = copy.deepcopy(original)
    folded = fold_system_messages_for_template(original)
    assert original == snapshot
    assert folded[0]["role"] == "user"
    assert folded[0]["content"] == [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
        {"type": "text", "text": "Be concise.\n\nDescribe this image."},
    ]

    # Image-only user content gets a prepended text part
    image_only = [
        {"role": "system", "content": "Count objects."},
        {"role": "user", "content": [{"type": "image"}]},
    ]
    assert fold_system_messages_for_template(image_only) == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Count objects."},
                {"type": "image"},
            ],
        }
    ]
    assert has_system_role_messages(original) is True
    assert has_system_role_messages(folded) is False


def test_batched_engine_folds_system_role_for_mistral_v03_template():
    tokenizer = _JinjaTokenizer(MISTRAL_V03_DEFAULT_TEMPLATE)
    engine = object.__new__(BatchedEngine)
    engine._tokenizer = tokenizer
    engine._processor = None
    engine._is_mllm = False
    engine._model = SimpleNamespace(config={"model_type": "mistral"})
    engine._model_name = "mlx-community/Mistral-7B-Instruct-v0.3-4bit"

    messages = [
        {"role": "system", "content": "Always reply in French."},
        {"role": "user", "content": "Hello!"},
        {"role": "assistant", "content": "Bonjour !"},
        {"role": "user", "content": "How are you?"},
    ]
    prompt = engine._apply_chat_template(messages)
    assert prompt == (
        "<s> [INST] Always reply in French.\n\nHello! [/INST]"
        " Bonjour ! </s>"
        " [INST] How are you? [/INST]"
    )
    # Original caller messages are untouched
    assert messages[0]["role"] == "system"


def test_simple_engine_chat_and_stream_chat_fold_system_role():
    messages = [
        {"role": "system", "content": "Always reply in French."},
        {"role": "user", "content": "Hello!"},
    ]
    expected = "<s> [INST] Always reply in French.\n\nHello! [/INST]"

    # 1. Non-streaming SimpleEngine.chat()
    chat_prompts: list[str] = []
    se_chat = object.__new__(SimpleEngine)
    se_chat._loaded = True
    se_chat._is_mllm = False
    se_chat._model_name = "mlx-community/Mistral-7B-Instruct-v0.3-4bit"
    se_chat._generation_lock = asyncio.Lock()
    se_chat._cancel_events = {}
    se_chat._model = SimpleNamespace(
        tokenizer=_JinjaTokenizer(MISTRAL_V03_DEFAULT_TEMPLATE),
        config={"model_type": "mistral"},
        generate=lambda prompt, **kw: (
            chat_prompts.append(prompt)
            or SimpleNamespace(
                text="Bonjour !",
                prompt_tokens=10,
                completion_tokens=2,
                finish_reason="stop",
            )
        ),
    )

    async def _run_call(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    se_chat._run_model_call = _run_call
    result = asyncio.run(se_chat.chat(messages))
    assert result.text == "Bonjour !"
    assert chat_prompts == [expected]

    # 2. Streaming SimpleEngine.stream_chat()
    stream_prompts: list[str] = []
    se_stream = object.__new__(SimpleEngine)
    se_stream._loaded = True
    se_stream._is_mllm = False
    se_stream._model_name = "mlx-community/Mistral-7B-Instruct-v0.3-4bit"
    se_stream._generation_lock = asyncio.Lock()
    se_stream._cancel_events = {}

    async def _fake_stream_generate(prompt, **kw):
        stream_prompts.append(prompt)
        yield SimpleNamespace(
            text="Bonjour !",
            new_text="Bonjour !",
            finished=True,
            finish_reason="stop",
            prompt_tokens=10,
            completion_tokens=2,
        )

    se_stream.stream_generate = _fake_stream_generate
    se_stream._model = SimpleNamespace(
        tokenizer=_JinjaTokenizer(MISTRAL_V03_DEFAULT_TEMPLATE),
        config={"model_type": "mistral"},
    )

    async def _collect():
        return [chunk async for chunk in se_stream.stream_chat(messages)]

    chunks = asyncio.run(_collect())
    assert chunks[-1].text == "Bonjour !"
    assert stream_prompts == [expected]


def test_distributed_engine_folds_system_role():
    de = object.__new__(DistributedEngine)
    tok = _JinjaTokenizer(MISTRAL_V03_DEFAULT_TEMPLATE)
    de._mesh = SimpleNamespace(get_tokenizer=lambda: tok)
    prompt = de._apply_chat_template(
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Ping"},
        ]
    )
    assert prompt == "<s> [INST] Be brief.\n\nPing [/INST]"


def test_native_system_template_keeps_system_role_even_when_kwarg_stripped():
    class NativeSystemTokenizer:
        def __init__(self):
            self.calls = []

        def apply_chat_template(self, messages, **kwargs):
            self.calls.append((copy.deepcopy(messages), dict(kwargs)))
            if "reasoning_effort" in kwargs:
                raise AssertionError("unsupported reasoning_effort")
            return "|".join(f"{m['role']}:{m['content']}" for m in messages)

    tok = NativeSystemTokenizer()
    msgs = [
        {"role": "system", "content": "Native system"},
        {"role": "user", "content": "Hi"},
    ]
    prompt, rendered_msgs, effective_kwargs = render_chat_template_with_fallback(
        tok,
        msgs,
        {
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": True,
            "reasoning_effort": "medium",
        },
    )
    assert prompt == "system:Native system|user:Hi"
    assert rendered_msgs == msgs
    assert "reasoning_effort" not in effective_kwargs
    assert effective_kwargs["enable_thinking"] is True


def test_folded_retry_restores_kwargs_and_strips_bad_kwarg_if_needed():
    tok = _JinjaTokenizer(GEMMA2_TEMPLATE, reject_kwarg="thinking_budget")
    msgs = [
        {"role": "system", "content": "Answer in one word."},
        {"role": "user", "content": "Sky color?"},
    ]
    prompt, rendered_msgs, effective_kwargs = render_chat_template_with_fallback(
        tok,
        msgs,
        {
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": False,
            "thinking_budget": 1024,
        },
    )
    assert prompt == (
        "<s><start_of_turn>user\n"
        "Answer in one word.\n\nSky color?<end_of_turn>\n"
        "<start_of_turn>model\n"
    )
    assert rendered_msgs == [
        {"role": "user", "content": "Answer in one word.\n\nSky color?"}
    ]
    assert "thinking_budget" not in effective_kwargs
    assert effective_kwargs["enable_thinking"] is False


def test_unrelated_template_error_is_not_masked():
    class BrokenTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            raise RuntimeError("corrupt jinja template")

    with pytest.raises(RuntimeError, match="corrupt jinja template"):
        render_chat_template_with_fallback(
            BrokenTokenizer(),
            [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}],
            {"tokenize": False, "add_generation_prompt": True},
        )


def test_check_and_inject_fallback_tools_handles_strict_user_assistant_template():
    tokenizer = _JinjaTokenizer(MISTRAL_V03_DEFAULT_TEMPLATE)
    messages = [{"role": "user", "content": "Always reply in French.\n\nWhat is the weather?"}]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    base_prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    updated = check_and_inject_fallback_tools(
        base_prompt,
        messages,
        tools,
        tokenizer,
        {"tokenize": False, "add_generation_prompt": True},
        tool_parser_id="mistral",
    )
    assert updated.startswith("<s> [INST] ")
    assert updated.endswith(" [/INST]")
    assert "get_weather" in updated
    assert "Always reply in French." in updated
    assert "What is the weather?" in updated

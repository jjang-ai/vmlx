# SPDX-License-Identifier: Apache-2.0
"""
Tests for Pydantic API models.

Tests all request/response models in vmlx_engine/api/models.py.
These are pure Pydantic models with no MLX dependency.
"""

import time

import pytest

from vmlx_engine.api.models import (
    AssistantMessage,
    AudioSpeechRequest,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionChunkDelta,
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    CompletionChoice,
    CompletionRequest,
    CompletionResponse,
    ContentPart,
    EmbeddingData,
    EmbeddingRequest,
    EmbeddingResponse,
    EmbeddingUsage,
    FunctionCall,
    ImageUrl,
    MCPExecuteRequest,
    MCPExecuteResponse,
    MCPServerInfo,
    MCPToolInfo,
    MCPToolsResponse,
    Message,
    ModelInfo,
    ModelsResponse,
    ResponseFormat,
    ResponseFormatJsonSchema,
    ResponsesRequest,
    StreamOptions,
    ToolCall,
    ToolDefinition,
    Usage,
    VideoUrl,
    AudioUrl,
)


class TestContentTypes:
    """Tests for multimodal content type models."""

    def test_image_url_basic(self):
        img = ImageUrl(url="https://example.com/img.png")
        assert img.url == "https://example.com/img.png"
        assert img.detail is None

    def test_image_url_with_detail(self):
        img = ImageUrl(url="https://example.com/img.png", detail="high")
        assert img.detail == "high"

    def test_video_url(self):
        vid = VideoUrl(url="https://example.com/vid.mp4")
        assert vid.url == "https://example.com/vid.mp4"

    def test_audio_url(self):
        audio = AudioUrl(url="https://example.com/audio.wav")
        assert audio.url == "https://example.com/audio.wav"

    def test_content_part_text(self):
        part = ContentPart(type="text", text="Hello world")
        assert part.type == "text"
        assert part.text == "Hello world"
        assert part.image_url is None

    def test_content_part_image(self):
        part = ContentPart(
            type="image_url",
            image_url=ImageUrl(url="data:image/png;base64,abc123"),
        )
        assert part.type == "image_url"
        assert part.image_url.url == "data:image/png;base64,abc123"

    def test_content_part_video(self):
        part = ContentPart(type="video", video="/path/to/video.mp4")
        assert part.type == "video"
        assert part.video == "/path/to/video.mp4"

    def test_content_part_video_url(self):
        part = ContentPart(
            type="video_url",
            video_url=VideoUrl(url="https://example.com/vid.mp4"),
        )
        assert part.type == "video_url"
        assert part.video_url.url == "https://example.com/vid.mp4"

    def test_content_part_audio_url(self):
        part = ContentPart(
            type="audio_url",
            audio_url=AudioUrl(url="https://example.com/audio.wav"),
        )
        assert part.type == "audio_url"


class TestMessage:
    """Tests for Message model."""

    def test_simple_text_message(self):
        msg = Message(role="user", content="Hello")
        assert msg.role == "user"
        assert msg.content == "Hello"
        assert msg.tool_calls is None
        assert msg.tool_call_id is None

    def test_assistant_reasoning_content_is_accepted_and_serialized_for_history(self):
        msg = Message(
            role="assistant",
            content="visible answer",
            reasoning_content="private reasoning",
        )

        assert msg.reasoning_content == "private reasoning"
        assert msg.model_dump(exclude_none=True) == {
            "role": "assistant",
            "content": "visible answer",
            "reasoning_content": "private reasoning",
        }

    def test_system_message(self):
        msg = Message(role="system", content="You are helpful.")
        assert msg.role == "system"

    def test_assistant_message_with_tool_calls(self):
        msg = Message(
            role="assistant",
            content=None,
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather"},
                }
            ],
        )
        assert msg.tool_calls is not None
        assert len(msg.tool_calls) == 1

    def test_tool_response_message(self):
        msg = Message(role="tool", content="72F and sunny", tool_call_id="call_1")
        assert msg.role == "tool"
        assert msg.tool_call_id == "call_1"

    def test_multimodal_message(self):
        msg = Message(
            role="user",
            content=[
                ContentPart(type="text", text="What is this?"),
                ContentPart(
                    type="image_url",
                    image_url=ImageUrl(url="https://example.com/img.png"),
                ),
            ],
        )
        assert isinstance(msg.content, list)
        assert len(msg.content) == 2

    def test_none_content(self):
        msg = Message(role="assistant", content=None)
        assert msg.content is None


class TestToolCalling:
    """Tests for tool calling models."""

    def test_function_call(self):
        fc = FunctionCall(name="get_weather", arguments='{"city": "NYC"}')
        assert fc.name == "get_weather"
        assert fc.arguments == '{"city": "NYC"}'

    def test_tool_call(self):
        tc = ToolCall(
            id="call_abc123",
            type="function",
            function=FunctionCall(name="get_weather", arguments='{"city": "NYC"}'),
        )
        assert tc.id == "call_abc123"
        assert tc.type == "function"
        assert tc.function.name == "get_weather"

    def test_tool_call_default_type(self):
        tc = ToolCall(
            id="call_1",
            function=FunctionCall(name="test", arguments="{}"),
        )
        assert tc.type == "function"

    def test_tool_definition(self):
        td = ToolDefinition(
            function={
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            }
        )
        assert td.type == "function"
        assert td.function["name"] == "get_weather"


class TestResponseFormat:
    """Tests for structured output models."""

    def test_default_text_format(self):
        rf = ResponseFormat()
        assert rf.type == "text"
        assert rf.json_schema is None

    def test_json_object_format(self):
        rf = ResponseFormat(type="json_object")
        assert rf.type == "json_object"

    def test_json_schema_format(self):
        schema = ResponseFormatJsonSchema(
            name="person",
            description="A person",
            schema={"type": "object", "properties": {"name": {"type": "string"}}},
        )
        rf = ResponseFormat(type="json_schema", json_schema=schema)
        assert rf.type == "json_schema"
        assert rf.json_schema.name == "person"
        assert rf.json_schema.schema_ == {
            "type": "object",
            "properties": {"name": {"type": "string"}},
        }

    def test_json_schema_strict(self):
        schema = ResponseFormatJsonSchema(
            name="test",
            schema={"type": "object"},
            strict=True,
        )
        assert schema.strict is True

    def test_json_schema_default_strict(self):
        schema = ResponseFormatJsonSchema(
            name="test",
            schema={"type": "object"},
        )
        assert schema.strict is False


class TestChatCompletion:
    """Tests for chat completion request/response models."""

    def test_minimal_request(self):
        req = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hello")],
        )
        assert req.model == "test-model"
        assert len(req.messages) == 1
        assert req.stream is False
        assert req.temperature is None
        assert req.tools is None

    def test_full_request(self):
        req = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hello")],
            temperature=0.5,
            top_p=0.9,
            max_tokens=100,
            stream=True,
            stream_options=StreamOptions(include_usage=True),
            stop=["END"],
            tools=[ToolDefinition(function={"name": "test", "description": "test"})],
            tool_choice="auto",
            response_format=ResponseFormat(type="json_object"),
            timeout=30.0,
        )
        assert req.temperature == 0.5
        assert req.stream is True
        assert req.stream_options.include_usage is True
        assert req.tools is not None
        assert req.timeout == 30.0

    def test_mllm_request_params(self):
        req = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hello")],
            video_fps=1.0,
            video_max_frames=16,
            image_token_budget=1120,
        )
        assert req.video_fps == 1.0
        assert req.video_max_frames == 16
        assert req.image_token_budget == 1120

    def test_assistant_message_reasoning(self):
        msg = AssistantMessage(
            content="The answer is 42.",
            reasoning="I thought about it carefully.",
        )
        assert msg.content == "The answer is 42."
        assert msg.reasoning == "I thought about it carefully."
        assert msg.reasoning_content == "I thought about it carefully."

    def test_assistant_message_no_reasoning(self):
        msg = AssistantMessage(content="Hello")
        assert msg.reasoning is None
        assert msg.reasoning_content is None

    def test_assistant_message_with_tool_calls(self):
        msg = AssistantMessage(
            tool_calls=[
                ToolCall(
                    id="call_1",
                    function=FunctionCall(
                        name="get_weather", arguments='{"city": "NYC"}'
                    ),
                )
            ]
        )
        assert msg.content is None
        assert len(msg.tool_calls) == 1

    def test_chat_completion_choice(self):
        choice = ChatCompletionChoice(
            index=0,
            message=AssistantMessage(content="Hello!"),
            finish_reason="stop",
        )
        assert choice.index == 0
        assert choice.message.content == "Hello!"
        assert choice.finish_reason == "stop"

    def test_usage(self):
        usage = Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30)
        assert usage.prompt_tokens == 10
        assert usage.total_tokens == 30

    def test_usage_defaults(self):
        usage = Usage()
        assert usage.prompt_tokens == 0
        assert usage.completion_tokens == 0
        assert usage.total_tokens == 0

    def test_chat_completion_response(self):
        resp = ChatCompletionResponse(
            model="test-model",
            choices=[
                ChatCompletionChoice(
                    message=AssistantMessage(content="Hi!"),
                )
            ],
        )
        assert resp.object == "chat.completion"
        assert resp.model == "test-model"
        assert resp.id.startswith("chatcmpl-")
        assert resp.created > 0
        assert len(resp.choices) == 1

    def test_chat_completion_response_auto_fields(self):
        before = int(time.time())
        resp = ChatCompletionResponse(
            model="test",
            choices=[ChatCompletionChoice(message=AssistantMessage(content="x"))],
        )
        after = int(time.time())
        assert before <= resp.created <= after
        assert resp.usage.prompt_tokens == 0

    def test_chat_completion_response_supports_warnings_field(self):
        resp = ChatCompletionResponse(
            model="test",
            choices=[
                ChatCompletionChoice(
                    message=AssistantMessage(content=None, reasoning="thinking")
                )
            ],
            warnings=["reasoning-only output"],
        )
        data = resp.model_dump(exclude_none=True)

        assert resp.warnings == ["reasoning-only output"]
        assert data["warnings"] == ["reasoning-only output"]

    def test_chat_completion_response_warnings_default_none(self):
        resp = ChatCompletionResponse(
            model="test",
            choices=[ChatCompletionChoice(message=AssistantMessage(content="x"))],
        )

        assert resp.warnings is None
        assert "warnings" not in resp.model_dump(exclude_none=True)


class TestTextCompletion:
    """Tests for text completion models."""

    def test_completion_request_string_prompt(self):
        req = CompletionRequest(model="test-model", prompt="Once upon a time")
        assert req.prompt == "Once upon a time"
        assert req.stream is False

    def test_completion_request_list_prompt(self):
        req = CompletionRequest(model="test-model", prompt=["Hello", "World"])
        assert isinstance(req.prompt, list)
        assert len(req.prompt) == 2

    def test_completion_choice(self):
        choice = CompletionChoice(text="the end.", finish_reason="stop")
        assert choice.text == "the end."
        assert choice.index == 0

    def test_completion_response(self):
        resp = CompletionResponse(
            model="test-model",
            choices=[CompletionChoice(text="Hello!")],
        )
        assert resp.object == "text_completion"
        assert resp.id.startswith("cmpl-")
        assert len(resp.choices) == 1


class TestLogprobsRequestModels:
    """OpenAI logprobs request fields must be accepted and bounded."""

    def test_chat_logprobs_and_top_logprobs_are_accepted(self):
        req = ChatCompletionRequest(
            model="test",
            messages=[Message(role="user", content="hi")],
            logprobs=True,
            top_logprobs=7,
        )
        assert req.logprobs is True
        assert req.top_logprobs == 7

    def test_chat_top_logprobs_auto_enables_logprobs(self):
        req = ChatCompletionRequest(
            model="test",
            messages=[Message(role="user", content="hi")],
            top_logprobs=3,
        )
        assert req.logprobs is True
        assert req.top_logprobs == 3

    def test_chat_top_logprobs_rejects_explicit_logprobs_false(self):
        with pytest.raises(ValueError):
            ChatCompletionRequest(
                model="test",
                messages=[Message(role="user", content="hi")],
                logprobs=False,
                top_logprobs=3,
            )

    @pytest.mark.parametrize("value", [-1, 21])
    def test_chat_top_logprobs_is_capped_to_openai_limit(self, value):
        with pytest.raises(ValueError):
            ChatCompletionRequest(
                model="test",
                messages=[Message(role="user", content="hi")],
                logprobs=True,
                top_logprobs=value,
            )

    def test_completion_logprobs_count_is_accepted(self):
        req = CompletionRequest(model="test", prompt="hi", logprobs=20)
        assert req.logprobs == 20

    @pytest.mark.parametrize("value", [-1, 21])
    def test_completion_logprobs_count_is_capped(self, value):
        with pytest.raises(ValueError):
            CompletionRequest(model="test", prompt="hi", logprobs=value)


class TestModelsEndpoint:
    """Tests for models list models."""

    def test_model_info(self):
        info = ModelInfo(id="mlx-community/Llama-3.2-3B-Instruct-4bit")
        assert info.id == "mlx-community/Llama-3.2-3B-Instruct-4bit"
        assert info.object == "model"
        assert info.owned_by == "vmlx-engine"

    def test_models_response(self):
        resp = ModelsResponse(
            data=[
                ModelInfo(id="model-1"),
                ModelInfo(id="model-2"),
            ]
        )
        assert resp.object == "list"
        assert len(resp.data) == 2


class TestMCPModels:
    """Tests for MCP models."""

    def test_mcp_tool_info(self):
        tool = MCPToolInfo(
            name="search",
            description="Search the web",
            server="brave-search",
            parameters={"query": {"type": "string"}},
        )
        assert tool.name == "search"
        assert tool.server == "brave-search"

    def test_mcp_tools_response(self):
        resp = MCPToolsResponse(
            tools=[MCPToolInfo(name="t1", description="d1", server="s1")],
            count=1,
        )
        assert resp.count == 1

    def test_mcp_server_info(self):
        info = MCPServerInfo(
            name="test-server",
            state="connected",
            transport="stdio",
            tools_count=3,
        )
        assert info.state == "connected"
        assert info.error is None

    def test_mcp_server_info_with_error(self):
        info = MCPServerInfo(
            name="broken",
            state="error",
            transport="sse",
            tools_count=0,
            error="Connection refused",
        )
        assert info.error == "Connection refused"

    def test_mcp_execute_request(self):
        req = MCPExecuteRequest(
            tool_name="search",
            arguments={"query": "python"},
        )
        assert req.tool_name == "search"

    def test_mcp_execute_request_default_args(self):
        req = MCPExecuteRequest(tool_name="ping")
        assert req.arguments == {}

    def test_mcp_execute_response(self):
        resp = MCPExecuteResponse(
            tool_name="search",
            content="Results here",
            is_error=False,
        )
        assert resp.content == "Results here"
        assert resp.is_error is False

    def test_mcp_execute_response_error(self):
        resp = MCPExecuteResponse(
            tool_name="search",
            is_error=True,
            error_message="Not found",
        )
        assert resp.is_error is True
        assert resp.error_message == "Not found"


class TestAudioModels:
    """Tests for audio API models."""

    def test_speech_request_defaults(self):
        req = AudioSpeechRequest(input="Hello world")
        assert req.model == "kokoro"
        assert req.voice == "af_heart"
        assert req.speed == 1.0
        assert req.response_format == "wav"

    def test_speech_request_custom(self):
        req = AudioSpeechRequest(
            model="chatterbox",
            input="Test speech",
            voice="custom_voice",
            speed=1.5,
        )
        assert req.speed == 1.5


class TestEmbeddingModels:
    """Tests for embedding API models."""

    def test_embedding_request_string(self):
        req = EmbeddingRequest(input="Hello world", model="bert-base")
        assert req.input == "Hello world"
        assert req.encoding_format == "float"

    def test_embedding_request_list(self):
        req = EmbeddingRequest(input=["Hello", "World"], model="bert-base")
        assert isinstance(req.input, list)
        assert len(req.input) == 2

    def test_embedding_data(self):
        data = EmbeddingData(index=0, embedding=[0.1, 0.2, 0.3])
        assert data.object == "embedding"
        assert len(data.embedding) == 3

    def test_embedding_usage(self):
        usage = EmbeddingUsage(prompt_tokens=5, total_tokens=5)
        assert usage.prompt_tokens == 5

    def test_embedding_response(self):
        resp = EmbeddingResponse(
            data=[EmbeddingData(index=0, embedding=[0.1, 0.2])],
            model="bert-base",
        )
        assert resp.object == "list"
        assert resp.model == "bert-base"
        assert len(resp.data) == 1


class TestStreamingModels:
    """Tests for streaming chunk models."""

    def test_chunk_delta_content(self):
        delta = ChatCompletionChunkDelta(content="Hello")
        assert delta.content == "Hello"
        assert delta.role is None

    def test_chunk_delta_role(self):
        delta = ChatCompletionChunkDelta(role="assistant")
        assert delta.role == "assistant"
        assert delta.content is None

    def test_chunk_delta_reasoning(self):
        delta = ChatCompletionChunkDelta(reasoning="thinking...")
        assert delta.reasoning == "thinking..."
        assert delta.reasoning_content == "thinking..."

    def test_chunk_delta_tool_calls(self):
        delta = ChatCompletionChunkDelta(
            tool_calls=[{"index": 0, "function": {"name": "test"}}]
        )
        assert len(delta.tool_calls) == 1

    def test_chunk_choice(self):
        choice = ChatCompletionChunkChoice(
            delta=ChatCompletionChunkDelta(content="Hi"),
            finish_reason=None,
        )
        assert choice.index == 0
        assert choice.finish_reason is None

    def test_chunk_choice_finished(self):
        choice = ChatCompletionChunkChoice(
            delta=ChatCompletionChunkDelta(),
            finish_reason="stop",
        )
        assert choice.finish_reason == "stop"

    def test_chat_completion_chunk(self):
        chunk = ChatCompletionChunk(
            model="test-model",
            choices=[
                ChatCompletionChunkChoice(
                    delta=ChatCompletionChunkDelta(content="Hi"),
                )
            ],
        )
        assert chunk.object == "chat.completion.chunk"
        assert chunk.id.startswith("chatcmpl-")
        assert chunk.model == "test-model"

    def test_chat_completion_chunk_with_usage(self):
        chunk = ChatCompletionChunk(
            model="test-model",
            choices=[
                ChatCompletionChunkChoice(
                    delta=ChatCompletionChunkDelta(),
                    finish_reason="stop",
                )
            ],
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
        assert chunk.usage.total_tokens == 15

    def test_chat_completion_chunk_supports_warnings_field(self):
        chunk = ChatCompletionChunk(
            model="test-model",
            choices=[],
            warnings=["reasoning-only output"],
        )
        data = chunk.model_dump(exclude_none=True)

        assert chunk.warnings == ["reasoning-only output"]
        assert data["warnings"] == ["reasoning-only output"]


class TestModelSerialization:
    """Tests for model serialization (model_dump / JSON)."""

    def test_assistant_message_serializes_reasoning_content(self):
        msg = AssistantMessage(content="Answer", reasoning="Thought")
        data = msg.model_dump()
        assert data["reasoning_content"] == "Thought"
        assert "reasoning" not in data  # excluded from serialization (internal only)

    def test_chat_completion_response_json(self):
        resp = ChatCompletionResponse(
            model="test-model",
            choices=[
                ChatCompletionChoice(
                    message=AssistantMessage(content="Hi!"),
                )
            ],
        )
        json_str = resp.model_dump_json()
        assert "test-model" in json_str
        assert "Hi!" in json_str

    def test_chunk_delta_serializes_reasoning_content(self):
        delta = ChatCompletionChunkDelta(reasoning="thinking")
        data = delta.model_dump()
        assert data["reasoning_content"] == "thinking"

    def test_response_format_json_schema_alias(self):
        schema = ResponseFormatJsonSchema(
            name="test",
            schema={"type": "object"},
        )
        data = schema.model_dump(by_alias=True)
        assert "schema" in data


class TestParameterValidation:
    """Tests for parameter bounds validation on request models."""

    # --- ChatCompletionRequest ---

    def test_chat_temperature_valid_range(self):
        for temp in [0, 0.5, 1.0, 2.0]:
            req = ChatCompletionRequest(
                model="test", messages=[Message(role="user", content="hi")], temperature=temp
            )
            assert req.temperature == temp

    def test_chat_temperature_none_allowed(self):
        req = ChatCompletionRequest(model="test", messages=[Message(role="user", content="hi")])
        assert req.temperature is None

    def test_chat_temperature_negative_rejected(self):
        with pytest.raises(ValueError, match="temperature must be between 0 and 2"):
            ChatCompletionRequest(model="test", messages=[Message(role="user", content="hi")], temperature=-0.1)

    def test_chat_temperature_above_max_rejected(self):
        with pytest.raises(ValueError, match="temperature must be between 0 and 2"):
            ChatCompletionRequest(model="test", messages=[Message(role="user", content="hi")], temperature=2.1)

    def test_chat_top_p_valid_range(self):
        for p in [0.01, 0.5, 1.0]:
            req = ChatCompletionRequest(
                model="test", messages=[Message(role="user", content="hi")], top_p=p
            )
            assert req.top_p == p

    def test_chat_top_p_zero_rejected(self):
        with pytest.raises(ValueError, match="top_p must be between 0"):
            ChatCompletionRequest(model="test", messages=[Message(role="user", content="hi")], top_p=0)

    def test_chat_top_p_above_one_rejected(self):
        with pytest.raises(ValueError, match="top_p must be between 0"):
            ChatCompletionRequest(model="test", messages=[Message(role="user", content="hi")], top_p=1.1)

    def test_chat_max_tokens_valid(self):
        req = ChatCompletionRequest(
            model="test", messages=[Message(role="user", content="hi")], max_tokens=1
        )
        assert req.max_tokens == 1

    def test_chat_max_tokens_zero_rejected(self):
        with pytest.raises(ValueError, match="max_tokens must be at least 1"):
            ChatCompletionRequest(model="test", messages=[Message(role="user", content="hi")], max_tokens=0)

    def test_chat_max_tokens_negative_rejected(self):
        with pytest.raises(ValueError, match="max_tokens must be at least 1"):
            ChatCompletionRequest(model="test", messages=[Message(role="user", content="hi")], max_tokens=-1)

    def test_chat_top_k_valid(self):
        for k in [0, 1, 50]:
            req = ChatCompletionRequest(
                model="test", messages=[Message(role="user", content="hi")], top_k=k
            )
            assert req.top_k == k

    def test_chat_top_k_negative_rejected(self):
        with pytest.raises(ValueError, match="top_k must be >= 0"):
            ChatCompletionRequest(model="test", messages=[Message(role="user", content="hi")], top_k=-1)

    def test_chat_min_p_valid(self):
        for p in [0, 0.05, 1.0]:
            req = ChatCompletionRequest(
                model="test", messages=[Message(role="user", content="hi")], min_p=p
            )
            assert req.min_p == p

    def test_chat_min_p_out_of_range(self):
        with pytest.raises(ValueError, match="min_p must be between 0 and 1"):
            ChatCompletionRequest(model="test", messages=[Message(role="user", content="hi")], min_p=1.1)

    def test_chat_repetition_penalty_valid(self):
        req = ChatCompletionRequest(
            model="test", messages=[Message(role="user", content="hi")], repetition_penalty=1.0
        )
        assert req.repetition_penalty == 1.0

    def test_chat_repetition_penalty_zero_rejected(self):
        with pytest.raises(ValueError, match="repetition_penalty must be > 0"):
            ChatCompletionRequest(model="test", messages=[Message(role="user", content="hi")], repetition_penalty=0)

    def test_chat_repetition_penalty_negative_rejected(self):
        with pytest.raises(ValueError, match="repetition_penalty must be > 0"):
            ChatCompletionRequest(model="test", messages=[Message(role="user", content="hi")], repetition_penalty=-1)

    # --- CompletionRequest ---

    def test_completion_temperature_rejected(self):
        with pytest.raises(ValueError, match="temperature"):
            CompletionRequest(model="test", prompt="hi", temperature=-1)

    def test_completion_top_p_rejected(self):
        with pytest.raises(ValueError, match="top_p"):
            CompletionRequest(model="test", prompt="hi", top_p=0)

    def test_completion_max_tokens_rejected(self):
        with pytest.raises(ValueError, match="max_tokens"):
            CompletionRequest(model="test", prompt="hi", max_tokens=0)

    def test_completion_stop_normalized(self):
        req = CompletionRequest(model="test", prompt="hi", stop="<|end|>")
        assert req.stop == ["<|end|>"]

    # --- ResponsesRequest ---

    def test_responses_temperature_rejected(self):
        with pytest.raises(ValueError, match="temperature"):
            ResponsesRequest(model="test", input="hi", temperature=3.0)

    def test_responses_top_p_rejected(self):
        with pytest.raises(ValueError, match="top_p"):
            ResponsesRequest(model="test", input="hi", top_p=0)

    def test_responses_max_output_tokens_rejected(self):
        with pytest.raises(ValueError, match="max_output_tokens must be at least 1"):
            ResponsesRequest(model="test", input="hi", max_output_tokens=0)

    @pytest.mark.parametrize("budget", [70, 140, 280, 560, 1120])
    def test_responses_accepts_supported_gemma4_image_token_budgets(self, budget):
        req = ResponsesRequest(model="test", input="hi", image_token_budget=budget)
        assert req.image_token_budget == budget

    def test_responses_rejects_unsupported_gemma4_image_token_budget(self):
        with pytest.raises(ValueError, match="image_token_budget must be one of"):
            ResponsesRequest(model="test", input="hi", image_token_budget=1000)

    def test_responses_valid_params(self):
        req = ResponsesRequest(
            model="test", input="hi", temperature=0.7, top_p=0.9,
            max_output_tokens=100, top_k=40, min_p=0.05, repetition_penalty=1.1,
        )
        assert req.temperature == 0.7
        assert req.max_output_tokens == 100

    def test_responses_accepts_standard_stream_obfuscation_option(self):
        req = ResponsesRequest(
            model="test",
            input="hi",
            stream=True,
            stream_options=StreamOptions(include_obfuscation=False),
        )
        assert req.stream_options is not None
        assert req.stream_options.include_obfuscation is False
        assert req.stream_options.include_usage is False

    def test_responses_stop_normalized(self):
        req = ResponsesRequest(model="test", input="hi", stop="<|end|>")
        assert req.stop == ["<|end|>"]

    # --- AudioSpeechRequest ---

    def test_audio_speed_valid(self):
        req = AudioSpeechRequest(input="hello", speed=2.0)
        assert req.speed == 2.0

    def test_audio_speed_zero_rejected(self):
        with pytest.raises(ValueError, match="speed must be between"):
            AudioSpeechRequest(input="hello", speed=0)

    def test_audio_speed_too_high_rejected(self):
        with pytest.raises(ValueError, match="speed must be between"):
            AudioSpeechRequest(input="hello", speed=5.0)

    # --- Edge cases: None values should pass through ---

    def test_all_none_params_accepted(self):
        req = ChatCompletionRequest(model="test", messages=[Message(role="user", content="hi")])
        assert req.temperature is None
        assert req.top_p is None
        assert req.max_tokens is None
        assert req.top_k is None
        assert req.min_p is None
        assert req.repetition_penalty is None

    def test_n_only_one_supported(self):
        with pytest.raises(ValueError, match="Only n=1"):
            ChatCompletionRequest(model="test", messages=[Message(role="user", content="hi")], n=2)

    def test_n_one_accepted(self):
        req = ChatCompletionRequest(model="test", messages=[Message(role="user", content="hi")], n=1)
        assert req.n == 1

class TestResponsesTextEnvelope:
    def test_standard_schema_is_normalized_without_mutating_input(self):
        schema = {"type": "object", "properties": {"total": {"type": "integer"}}, "required": ["total"]}
        fmt = {"type": "json_schema", "name": "total", "schema": schema, "strict": True}
        req = ResponsesRequest(model="unit", input="calculate", text={"format": fmt})
        actual = req.text if isinstance(req.text, dict) else req.text.model_dump(exclude_none=True)
        assert actual == {"type": "json_schema", "json_schema": {"name": "total", "schema": schema, "strict": True}}
        assert fmt["schema"] == schema and "json_schema" not in fmt

    @pytest.mark.parametrize("kind", ["text", "json_object"])
    def test_standard_simple_formats(self, kind):
        req = ResponsesRequest(model="unit", input="hi", text={"format": {"type": kind}})
        actual = req.text if isinstance(req.text, dict) else req.text.model_dump(exclude_none=True)
        assert actual == {"type": kind}

    def test_legacy_schema_unchanged(self):
        fmt = {"type": "json_schema", "json_schema": {"name": "legacy", "schema": {"type": "object"}, "strict": True}}
        req = ResponsesRequest(model="unit", input="hi", text=fmt)
        actual = req.text if isinstance(req.text, dict) else req.text.model_dump(exclude_none=True)
        assert actual == fmt

    @pytest.mark.parametrize("fmt", [None, "json", {}, {"type": "invalid"}, {"type": "json_schema"}, {"type": "json_schema", "schema": []}])
    def test_invalid_envelope_is_not_silently_ignored(self, fmt):
        with pytest.raises(ValueError, match="text.format"):
            ResponsesRequest(model="unit", input="hi", text={"format": fmt})


class TestNonFiniteFloatAndTimeoutValidation:
    """Non-finite floats (NaN/Infinity) and non-positive timeouts must be rejected at the API edge."""

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    @pytest.mark.parametrize(
        "field,match",
        [
            ("temperature", "temperature must be between 0 and 2"),
            ("top_p", "top_p must be between 0"),
            ("min_p", "min_p must be between 0 and 1"),
            ("repetition_penalty", "repetition_penalty must be > 0"),
            ("timeout", "timeout must be > 0"),
        ],
    )
    def test_chat_completion_and_responses_reject_non_finite_floats(self, bad, field, match):
        with pytest.raises(ValueError, match=match):
            ChatCompletionRequest(
                model="test",
                messages=[Message(role="user", content="hi")],
                **{field: bad},
            )
        with pytest.raises(ValueError, match=match):
            CompletionRequest(model="test", prompt="hi", **{field: bad})
        with pytest.raises(ValueError, match=match):
            ResponsesRequest(model="test", input="hi", **{field: bad})

    @pytest.mark.parametrize("bad_timeout", [0, 0.0, -0.5, -10])
    def test_non_positive_timeout_rejected(self, bad_timeout):
        with pytest.raises(ValueError, match="timeout must be > 0"):
            ChatCompletionRequest(
                model="test",
                messages=[Message(role="user", content="hi")],
                timeout=bad_timeout,
            )
        with pytest.raises(ValueError, match="timeout must be > 0"):
            CompletionRequest(model="test", prompt="hi", timeout=bad_timeout)
        with pytest.raises(ValueError, match="timeout must be > 0"):
            ResponsesRequest(model="test", input="hi", timeout=bad_timeout)

    def test_positive_finite_timeout_accepted(self):
        assert (
            ChatCompletionRequest(
                model="test",
                messages=[Message(role="user", content="hi")],
                timeout=0.5,
            ).timeout
            == 0.5
        )
        assert CompletionRequest(model="test", prompt="hi", timeout=15).timeout == 15.0
        assert ResponsesRequest(model="test", input="hi", timeout=30.0).timeout == 30.0

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    def test_audio_speech_rejects_non_finite_speed(self, bad):
        with pytest.raises(ValueError, match="speed must be between"):
            AudioSpeechRequest(input="hello", speed=bad)

    def test_http_routes_reject_non_finite_floats_and_invalid_timeout(self):
        from fastapi.testclient import TestClient
        from vmlx_engine import server

        client = TestClient(server.app)
        headers = {"Content-Type": "application/json"}

        for path, raw_body in [
            (
                "/v1/chat/completions",
                b'{"model":"test","messages":[{"role":"user","content":"hi"}],"temperature":NaN}',
            ),
            (
                "/v1/chat/completions",
                b'{"model":"test","messages":[{"role":"user","content":"hi"}],"repetition_penalty":Infinity}',
            ),
            (
                "/v1/chat/completions",
                b'{"model":"test","messages":[{"role":"user","content":"hi"}],"timeout":-1}',
            ),
            (
                "/v1/completions",
                b'{"model":"test","prompt":"hi","top_p":NaN}',
            ),
            (
                "/v1/completions",
                b'{"model":"test","prompt":"hi","timeout":0}',
            ),
            (
                "/v1/responses",
                b'{"model":"test","input":"hi","min_p":NaN}',
            ),
            (
                "/v1/responses",
                b'{"model":"test","input":"hi","timeout":Infinity}',
            ),
            (
                "/v1/audio/speech",
                b'{"model":"kokoro","input":"hello","speed":NaN}',
            ),
        ]:
            resp = client.post(path, content=raw_body, headers=headers)
            assert resp.status_code == 422, (path, raw_body, resp.status_code, resp.text)
            assert resp.json().get("detail")

        for path, raw_body in [
            (
                "/v1/messages",
                b'{"model":"test","max_tokens":16,"messages":[{"role":"user","content":"hi"}],"temperature":NaN}',
            ),
            (
                "/v1/messages",
                b'{"model":"test","max_tokens":16,"messages":[{"role":"user","content":"hi"}],"repetition_penalty":Infinity}',
            ),
            (
                "/api/chat",
                b'{"model":"test","messages":[{"role":"user","content":"hi"}],"options":{"temperature":NaN}}',
            ),
            (
                "/api/generate",
                b'{"model":"test","prompt":"hi","options":{"repeat_penalty":Infinity}}',
            ),
        ]:
            resp = client.post(path, content=raw_body, headers=headers)
            assert resp.status_code == 400, (path, raw_body, resp.status_code, resp.text)

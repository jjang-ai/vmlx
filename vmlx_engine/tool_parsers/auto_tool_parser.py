# SPDX-License-Identifier: Apache-2.0
"""
Auto-detecting tool call parser for vmlx-engine.

Automatically detects and parses tool calls from various model formats.
"""

import json
import re
from collections.abc import Sequence
from typing import Any

from .abstract_tool_parser import (
    is_valid_tool_name,
    ExtractedToolCallInformation,
    ToolParser,
    ToolParserManager,
    generate_tool_id,
)


@ToolParserManager.register_module(["auto", "generic"])
class AutoToolParser(ToolParser):
    """
    Auto-detecting tool call parser.

    Tries multiple formats in order:
    1. Mistral: [TOOL_CALLS] ...
    2. Qwen bracket: [Calling tool: func_name({...})]
    3. Qwen/Hermes XML: <tool_call>{"name": "...", "arguments": {...}}</tool_call>
    4. Llama: <function=name>{"arg": "value"}</function>
    5. Nemotron: <tool_call><function=name>...</function></tool_call>
    6. Raw JSON: {"name": "...", "arguments": {...}}

    This is the default parser when no specific parser is selected.
    """

    # Patterns for different formats
    MISTRAL_TOKEN = "[TOOL_CALLS]"

    QWEN_BRACKET_PATTERN = re.compile(
        r"\[Calling tool:\s*(\w+)\((\{.*?\})\)\]", re.DOTALL
    )
    QWEN_XML_PATTERN = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
    LLAMA_PATTERN = re.compile(r"<function=([^>]+)>(\{.*?\})</function>", re.DOTALL)
    NEMOTRON_PATTERN = re.compile(
        r"<tool_call>\s*<function=([^>]+)>(.*?)</function>\s*</tool_call>", re.DOTALL
    )
    NEMOTRON_PARAM_PATTERN = re.compile(
        r"<parameter=([^>]+)>\s*(.*?)\s*</parameter>", re.DOTALL
    )

    def extract_tool_calls(
        self, model_output: str, request: dict[str, Any] | None = None
    ) -> ExtractedToolCallInformation:
        """
        Extract tool calls by trying all known formats.
        """
        tool_calls: list[dict[str, Any]] = []
        cleaned_text = model_output

        # 1. Try Mistral format
        if self.MISTRAL_TOKEN in model_output:
            parts = model_output.split(self.MISTRAL_TOKEN)
            content = parts[0].strip()
            raw_tool_calls = parts[1:]

            for raw in raw_tool_calls:
                raw = raw.strip()
                if not raw:
                    continue

                # New Mistral format: func_name{"args"}
                if not raw.startswith("[") and "{" in raw:
                    end_name = raw.find("{")
                    name = raw[:end_name].strip()
                    args = raw[end_name:]
                    if name:
                        tool_calls.append(
                            {"id": generate_tool_id(), "name": name, "arguments": args}
                        )
                    continue

                # Old Mistral format: [{"name": "...", "arguments": {...}}]
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, list):
                        for item in parsed:
                            if isinstance(item, dict) and "name" in item:
                                args = item.get("arguments", {})
                                tool_calls.append(
                                    {
                                        "id": generate_tool_id(),
                                        "name": item["name"],
                                        "arguments": (
                                            json.dumps(args, ensure_ascii=False)
                                            if isinstance(args, dict)
                                            else str(args)
                                        ),
                                    }
                                )
                except json.JSONDecodeError:
                    pass

            if tool_calls:
                return ExtractedToolCallInformation(
                    tools_called=True,
                    tool_calls=tool_calls,
                    content=content if content else None,
                )

        # 2. Try Qwen bracket pattern
        bracket_matches = self.QWEN_BRACKET_PATTERN.findall(model_output)
        for name, args_str in bracket_matches:
            try:
                arguments = json.loads(args_str)
                tool_calls.append(
                    {
                        "id": generate_tool_id(),
                        "name": name.strip(),
                        "arguments": (
                            json.dumps(arguments, ensure_ascii=False)
                            if isinstance(arguments, dict)
                            else str(arguments)
                        ),
                    }
                )
            except json.JSONDecodeError:
                tool_calls.append(
                    {
                        "id": generate_tool_id(),
                        "name": name.strip(),
                        "arguments": args_str,
                    }
                )

        if bracket_matches:
            cleaned_text = self.QWEN_BRACKET_PATTERN.sub("", cleaned_text).strip()

        # 3. Try Qwen/Hermes JSON XML pattern (<tool_call>{...}</tool_call>)
        # Run before XML-function / GLM-4.7 delegation so JSON tool calls whose
        # string arguments mention `<function=` or `<arg_key>` are parsed intact.
        xml_matches = self.QWEN_XML_PATTERN.findall(cleaned_text)
        for match in xml_matches:
            try:
                data = json.loads(match)
                name = data.get("name", "")
                arguments = data.get("arguments", {})
                if is_valid_tool_name(name):
                    tool_calls.append(
                        {
                            "id": generate_tool_id(),
                            "name": name,
                            "arguments": self._serialize_tool_arguments(
                                name, arguments, request
                            ),
                        }
                    )
            except json.JSONDecodeError:
                continue

        if xml_matches:
            cleaned_text = self.QWEN_XML_PATTERN.sub("", cleaned_text).strip()

        # 3.5. Try XML function pattern (<tool_call><function=...>...</function></tool_call>)
        # Delegate to XMLFunctionToolParser so schema-declared string parameters,
        # doubled `<function=function>` wrappers (#319), miskeyed parameters,
        # split-key parameters, and nested `<invoke>` blocks are recovered consistently.
        if ("<tool_call>" in cleaned_text or "</tool_call>" in cleaned_text) and (
            "<function=" in cleaned_text
            or "<invoke>" in cleaned_text
            or "<tool_name>" in cleaned_text
        ):
            from .xml_function_tool_parser import XMLFunctionToolParser

            xml_fn_parser = XMLFunctionToolParser(self.model_tokenizer)
            xml_fn_result = xml_fn_parser.extract_tool_calls(
                cleaned_text, request=request
            )
            if xml_fn_result.tools_called:
                tool_calls.extend(xml_fn_result.tool_calls)
                cleaned_text = xml_fn_result.content or ""

        # 3.6. Try GLM-4.7 XML arg pattern (<tool_call>fn\n<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>)
        if (
            "<tool_call>" in cleaned_text
            and "<arg_key>" in cleaned_text
            and "<arg_value>" in cleaned_text
        ):
            from .glm47_tool_parser import Glm47ToolParser

            glm_parser = Glm47ToolParser(self.model_tokenizer)
            glm_result = glm_parser.extract_tool_calls(cleaned_text, request=request)
            if glm_result.tools_called:
                tool_calls.extend(glm_result.tool_calls)
                cleaned_text = glm_result.content or ""

        # 3.7. Try MiniMax pattern (<minimax:tool_call><invoke><parameter>)
        if "<minimax:tool_call>" in cleaned_text:
            from .minimax_tool_parser import MiniMaxToolParser

            minimax_parser = MiniMaxToolParser(self.model_tokenizer)
            minimax_result = minimax_parser.extract_tool_calls(
                cleaned_text, request=request
            )
            if minimax_result.tools_called:
                tool_calls.extend(minimax_result.tool_calls)
                cleaned_text = minimax_result.content or ""

        # 4. Try Llama pattern
        llama_matches = self.LLAMA_PATTERN.findall(cleaned_text)
        for name, args_str in llama_matches:
            try:
                arguments = json.loads(args_str)
                tool_calls.append(
                    {
                        "id": generate_tool_id(),
                        "name": name.strip(),
                        "arguments": (
                            json.dumps(arguments, ensure_ascii=False)
                            if isinstance(arguments, dict)
                            else str(arguments)
                        ),
                    }
                )
            except json.JSONDecodeError:
                tool_calls.append(
                    {
                        "id": generate_tool_id(),
                        "name": name.strip(),
                        "arguments": args_str,
                    }
                )

        if llama_matches:
            cleaned_text = self.LLAMA_PATTERN.sub("", cleaned_text).strip()

        # 5. Try GPT-OSS/Harmony native commentary format
        if not tool_calls and "to=" in cleaned_text:
            from ..api.tool_calling import extract_harmony_tool_calls

            allowed_names = self._request_tool_names(request)
            cleaned_after_harmony, harmony_calls = extract_harmony_tool_calls(
                cleaned_text, valid_names=allowed_names or None
            )
            if harmony_calls:
                for call in harmony_calls:
                    tool_calls.append(
                        {
                            "id": generate_tool_id(),
                            "name": call["name"],
                            "arguments": call["arguments"],
                        }
                    )
                cleaned_text = cleaned_after_harmony

        # 6. Fallback: Try raw JSON
        if not tool_calls:
            raw_calls = self._parse_raw_json_tool_calls(cleaned_text)
            if raw_calls:
                tool_calls.extend(raw_calls)
                cleaned_text = ""

        if tool_calls:
            return ExtractedToolCallInformation(
                tools_called=True,
                tool_calls=tool_calls,
                content=cleaned_text if cleaned_text else None,
            )
        else:
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )

    def _parse_raw_json_tool_calls(self, text: str) -> list[dict[str, Any]]:
        """
        Parse raw JSON tool calls from text.

        Handles:
        - Single JSON object: {"name": "func", "arguments": {...}}
        - JSON array: [{...}, {...}]
        """
        from ..api.tool_calling import _is_explicit_raw_json_tool_call

        if not text:
            return []

        text = text.strip()
        tool_calls = []

        # Try JSON array first
        if text.startswith("["):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    for item in parsed:
                        if _is_explicit_raw_json_tool_call(item, allow_type_name=True):
                            # Support "name" and "type" fields (Granite)
                            func_name = item.get("name") or item.get("type")
                            if func_name:
                                args = item.get("arguments", item.get("parameters", {}))
                                tool_calls.append(
                                    {
                                        "id": generate_tool_id(),
                                        "name": func_name,
                                        "arguments": (
                                            json.dumps(args, ensure_ascii=False)
                                            if isinstance(args, dict)
                                            else str(args)
                                        ),
                                    }
                                )
                    return tool_calls
            except json.JSONDecodeError:
                pass

        # Find JSON objects with balanced braces (string-aware)
        depth = 0
        start = None
        in_string = False
        escape = False

        for i, char in enumerate(text):
            if escape:
                escape = False
                continue
            if char == '\\' and in_string:
                escape = True
                continue
            if char == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if char == "{":
                if depth == 0:
                    start = i
                depth += 1
            elif char == "}":
                depth -= 1
                if depth < 0:
                    # Reset on unbalanced braces
                    depth = 0
                    start = None
                    continue
                if depth == 0 and start is not None:
                    json_str = text[start : i + 1]
                    try:
                        obj = json.loads(json_str)
                        if _is_explicit_raw_json_tool_call(obj, allow_type_name=True):
                            # Support both "name" and "type" fields
                            func_name = obj.get("name") or obj.get("type")
                            if func_name:
                                args = obj.get("arguments", obj.get("parameters", {}))
                                tool_calls.append(
                                    {
                                        "id": generate_tool_id(),
                                        "name": func_name,
                                        "arguments": (
                                            json.dumps(args, ensure_ascii=False)
                                            if isinstance(args, dict)
                                            else str(args)
                                        ),
                                    }
                                )
                    except json.JSONDecodeError:
                        pass
                    start = None

        return tool_calls

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int] | None = None,
        current_token_ids: Sequence[int] | None = None,
        delta_token_ids: Sequence[int] | None = None,
        request: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """
        Extract tool calls from streaming model output.

        Uses simple heuristics to detect when a tool call might be complete.
        """
        # Check for any tool call markers
        markers = [
            self.MISTRAL_TOKEN,
            "[Calling tool:",
            "<tool_call>",
            "<minimax:tool_call>",
            "<function=",
        ]

        has_marker = any(m in current_text for m in markers)
        has_harmony = False
        if not has_marker and "to=" in current_text:
            from ..api.tool_calling import has_harmony_tool_syntax

            has_harmony = has_harmony_tool_syntax(current_text) or (
                re.search(r"\bto=functions\.[A-Za-z_]", current_text) is not None
            )

        if not has_marker and not has_harmony:
            return {"content": delta_text}

        # Check for completion markers
        end_markers = ["</tool_call>", "</minimax:tool_call>", "</function>", ")]"]
        harmony_done = has_harmony and ("}" in delta_text or "<|call|>" in delta_text)
        if any(m in delta_text for m in end_markers) or harmony_done:
            result = self.extract_tool_calls(current_text, request=request)
            if result.tools_called:
                return {
                    "tool_calls": [
                        {
                            "index": i,
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": tc["arguments"],
                            },
                        }
                        for i, tc in enumerate(result.tool_calls)
                    ]
                }

        return None

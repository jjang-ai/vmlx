# SPDX-License-Identifier: Apache-2.0
"""Tool call parser for Amazon Ergo (`<ctrl3>{"name": ..., "arguments": ...}<ctrl4>`)."""
from __future__ import annotations

import json
import re

from .abstract_tool_parser import (
    ExtractedToolCallInformation,
    ToolParserManager,
    generate_tool_id,
)
from .hermes_tool_parser import HermesToolParser


@ToolParserManager.register_module(["ergo"])
class ErgoToolParser(HermesToolParser):
    NATIVE_MARKERS = ("<ctrl3>", "<ctrl4>")
    _CALL_RE = re.compile(r"<ctrl3>\s*(.*?)\s*<ctrl4>", re.S)

    def extract_tool_calls(self, model_output: str, request=None) -> ExtractedToolCallInformation:
        text = (model_output or "").replace("<ctrl100>", "").strip()
        if "<ctrl3>" not in text:
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=text or None)

        calls = []
        for match in self._CALL_RE.finditer(text):
            raw = match.group(1).strip()
            try:
                payload = json.loads(raw)
            except (json.JSONDecodeError, ValueError):
                continue
            name = payload.get("name")
            if not isinstance(name, str) or not name:
                continue
            args = payload.get("arguments", {})
            calls.append(
                {
                    "id": generate_tool_id(),
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False)
                    if not isinstance(args, str)
                    else args,
                }
            )

        if not calls:
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=text or None)
        content = self._CALL_RE.sub("", text).strip()
        return ExtractedToolCallInformation(tools_called=True, tool_calls=calls, content=content or None)

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids=None,
        current_token_ids=None,
        delta_token_ids=None,
        request=None,
    ):
        clean_delta = (delta_text or "").replace("<ctrl100>", "")
        if "<ctrl3>" in (current_text or ""):
            if "<ctrl4>" in clean_delta:
                result = self.extract_tool_calls(current_text, request)
                if result.tools_called:
                    return {
                        "tool_calls": [
                            {
                                "index": i,
                                "id": tc["id"],
                                "type": "function",
                                "function": {"name": tc["name"], "arguments": tc["arguments"]},
                            }
                            for i, tc in enumerate(result.tool_calls)
                        ]
                    }
            return None
        return {"content": clean_delta} if clean_delta else None

# SPDX-License-Identifier: Apache-2.0
"""Reasoning parser for Amazon Ergo (`<ctrl1>...</ctrl2>`)."""
from __future__ import annotations

from .qwen3_parser import Qwen3ReasoningParser


class ErgoReasoningParser(Qwen3ReasoningParser):
    """Amazon Ergo reasoning parser (`<ctrl1>...</ctrl2>`).

    Ergo's chat template emits `<ctrl1>` at the end of the assistant prompt when
    reasoning is enabled, so completions legitimately contain only `</ctrl2>`
    (`<ctrl2>`) without an opening `<ctrl1>` tag.
    """

    @property
    def start_token(self) -> str:
        return "<ctrl1>"

    @property
    def end_token(self) -> str:
        return "<ctrl2>"

    def _direct_rail_without_opener(self, text: str) -> bool:
        return False

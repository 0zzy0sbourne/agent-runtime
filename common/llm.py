"""Provider-agnostic LLM message types + a scripted mock client.

Shaped like the Anthropic Messages API (content blocks, tool_use / tool_result),
but nothing here talks to a network. DO NOT MODIFY for Module 1.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, Literal, Protocol, Sequence, Union

Role = Literal["user", "assistant"]
StopReason = Literal["end_turn", "tool_use", "max_tokens"]


@dataclass(frozen=True)
class TextBlock:
    text: str
    type: Literal["text"] = "text"


@dataclass(frozen=True)
class ToolUseBlock:
    id: str
    name: str
    input: dict[str, Any]  # already-parsed JSON object (Module 2 hands you raw strings)
    type: Literal["tool_use"] = "tool_use"


@dataclass(frozen=True)
class ToolResultBlock:
    tool_use_id: str
    content: str
    is_error: bool = False
    type: Literal["tool_result"] = "tool_result"


ContentBlock = Union[TextBlock, ToolUseBlock, ToolResultBlock]


@dataclass
class Message:
    role: Role
    content: list[ContentBlock]


@dataclass(frozen=True)
class LLMResponse:
    content: list[ContentBlock]
    stop_reason: StopReason


class LLMClient(Protocol):
    def complete(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]],
    ) -> LLMResponse: ...


# ---------------------------------------------------------------- mock client

ScriptFn = Callable[[Sequence[Message], Sequence[dict[str, Any]]], LLMResponse]


class MockLLMClient:
    """Replays a fixed list of responses, or delegates to a callable.

    Every request is deep-copied into `self.calls` so tests can inspect exactly
    what the agent sent on each step.
    """

    def __init__(self, script: Union[Sequence[LLMResponse], ScriptFn]):
        self._script = script
        self._i = 0
        self.calls: list[dict[str, Any]] = []

    def complete(self, *, system, messages, tools) -> LLMResponse:
        self.calls.append(
            {
                "system": system,
                "messages": copy.deepcopy(list(messages)),
                "tools": copy.deepcopy(list(tools)),
            }
        )
        if callable(self._script):
            return self._script(messages, tools)
        if self._i >= len(self._script):
            raise RuntimeError("MockLLMClient script exhausted: agent made more LLM calls than expected")
        resp = self._script[self._i]
        self._i += 1
        return resp


def text_response(text: str, stop_reason: StopReason = "end_turn") -> LLMResponse:
    return LLMResponse(content=[TextBlock(text)], stop_reason=stop_reason)


def tool_response(*calls: ToolUseBlock, text: str | None = None,
                  stop_reason: StopReason = "tool_use") -> LLMResponse:
    blocks: list[ContentBlock] = [TextBlock(text)] if text else []
    blocks.extend(calls)
    return LLMResponse(content=blocks, stop_reason=stop_reason)

"""Module 1 — ReAct loop.  YOUR CODE GOES HERE."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

from common.llm import LLMClient, Message
from module1_react.tools import ToolRegistry

Status = Literal["completed", "max_steps_exceeded", "truncated"]


@dataclass
class AgentResult:
    status: Status
    final_text: str | None      # concatenated TextBlocks of the final assistant turn; None unless completed
    messages: list[Message]     # full transcript (history + this run)
    steps: int                  # number of LLM calls made


def run_agent(
    llm: LLMClient,
    registry: ToolRegistry,
    user_input: str,
    *,
    system: str = "",
    max_steps: int = 10,
    history: Sequence[Message] | None = None,
) -> AgentResult:
    raise NotImplementedError

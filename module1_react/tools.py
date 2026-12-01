"""Module 1 — Structured Tool Registry.  YOUR CODE GOES HERE."""
from __future__ import annotations

from typing import Any, Callable

from common.llm import ToolResultBlock, ToolUseBlock

import inspect

class ToolRegistry:
    def register(self, fn: Callable | None = None, *, name: str | None = None):
        """Decorator. Supports both `@reg.register` and `@reg.register(name="x")`.

        Builds a JSON schema from the function signature at registration time and
        returns the ORIGINAL function unchanged (it must remain directly callable).

        Raises:
            TypeError:  unannotated param, unsupported type, *args / **kwargs
            ValueError: missing docstring, duplicate tool name
        """
        tool_name = name
        registered_fn = fn

        # before inspecting parameters, inspect the function and the tool itself (docstring check and tool name check)
           
        # traverse the parameters of the function
        for param in inspect.signature(func):
            # if a parameter has no type annotation, throw TypeError immediately
            if param.annotation is inspect.Parameter.empty:
                raise TypeError(f"Parameter {param.name} must have a type annotation")
            # for



        raise NotImplementedError

    def schemas(self) -> list[dict[str, Any]]:
        """[{"name", "description", "input_schema"}, ...] in registration order."""
        raise NotImplementedError

    def dispatch(self, call: ToolUseBlock) -> ToolResultBlock:
        """Validate `call.input` against the schema, invoke, serialize the result.

        MUST NOT raise for anything the model can cause (unknown tool, bad args,
        tool exception, unserializable return) -> return is_error=True with an
        actionable message the model can use to self-correct.
        """
        raise NotImplementedError

    def annotation_to_schema():
        self

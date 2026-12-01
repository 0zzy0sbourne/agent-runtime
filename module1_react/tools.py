"""Module 1 — Structured Tool Registry.  YOUR CODE GOES HERE."""
from __future__ import annotations

from typing import Any, Callable

from common.llm import ToolResultBlock, ToolUseBlock

from inspect import Parameter, signature, getdoc

def annotation_to_schema(ann: Any) -> dict[str, Any]:
    pass

class ToolRegistry:
    def __init__(self) -> None:
        self.tools: dict[str, dict[str, Any]] = {}

    def register(self, fn: Callable | None = None, *, name: str | None = None):
        """Decorator. Supports both `@reg.register` and `@reg.register(name="x")`.

        Builds a JSON schema from the function signature at registration time and
        returns the ORIGINAL function unchanged (it must remain directly callable).

        Raises:
            TypeError:  unannotated param, unsupported type, *args / **kwargs
            ValueError: missing docstring, duplicate tool name
        """
        def decorator(func: Callable) -> Callable:
            tool_name = name or func.__name__
            # duplicate tool name check
            if tool_name in self.tools:
                raise ValueError(f"existing tool name {tool_name}")
            # get the docstring of the callable
            docstring = getdoc(func)
            if not docstring:
                raise ValueError(f"Missing or empty docstring in function {func}")
            # get the signature of the callable
            sig = signature(func)
            # get the parameters of the callable
            params = sig.parameters.values()
            # traverse the params
            for param in params:
                if param.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD):
                    raise TypeError(f"*args and **kwargs are not supported in '{tool_name}'")
                # if a parameter has no type annotation, throw TypeError immediately
                if param.annotation is Parameter.empty:
                    raise TypeError(f"Parameter {param.name} must have a type annotation")
                # else call annotation_to_schema helper to do the conversion (unsupported types will be checked in there)
                schema = annotation_to_schema(param.annotation)
            return func
        return decorator(fn) if fn is not None else decorator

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



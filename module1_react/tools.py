"""Module 1 — Structured Tool Registry.  YOUR CODE GOES HERE."""
from __future__ import annotations

from typing import Annotated, Any, Callable, Literal, Union, get_origin, get_args
from types import UnionType


from common.llm import ToolResultBlock, ToolUseBlock

from inspect import Parameter, signature, getdoc

PRIMITIVE_TYPES = {
    bool: "boolean",
    int: "integer",
    float: "number",
    str: "string"
}

def annotation_to_schema(ann: Any) -> dict[str, Any]:
    origin = get_origin(ann) # gets the wrappers
    args = get_args(ann)

    if origin is dict or ann is dict:
        if args and args[0] is not str:
            raise TypeError(f"Unsupported type of {origin}")
        return {"type": "object"}

    # Annotated check
    if origin is Annotated:
        schema = annotation_to_schema(args[0])
        # for the rest of the elems in Annotated, get the str. Operate in a First-Wins manner.
        for meta in args[1:]:
            if isinstance(meta, str):
                schema["description"] = meta
                break
        return schema

    # Optional check
    if origin in (Union, UnionType):
        # get the non-nones
        non_nones = [arg for arg in args if arg is not type(None)]
        if type(None) not in args or len(non_nones) != 1:
            raise TypeError(f"Unsupported type of {origin}")
        # if we have exactly one non-none, pass it to annotation_to_schema back
        schema = annotation_to_schema(non_nones[0])
        return schema

    if origin is Literal:
        # verify args are in type str
        for arg in args:
            if not isinstance(arg, str):
                raise TypeError(f"Unsupported type of {origin}")
        return {"type": "string", "enum": list(args)}

    # list check
    if origin is list:
        if not args:
            raise TypeError(f"Unsupported type of {origin}")
        return {"type": "array", "items": annotation_to_schema(args[0])}

    # handle primitive types (which they behave like our base cases in this method)
    if ann in PRIMITIVE_TYPES: # int bool float str
        return {"type": PRIMITIVE_TYPES[ann]}
    else:
        raise TypeError(f"Unsupported type of {origin}")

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
            # init the properties we will construct from the returned schemas from annotation_to_schema
            properties = {}
            required = []
            # traverse the params
            for param in params:
                if param.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD):
                    raise TypeError(f"*args and **kwargs are not supported in '{tool_name}'")
                # if a parameter has no type annotation, throw TypeError immediately
                if param.annotation is Parameter.empty:
                    raise TypeError(f"Parameter {param.name} must have a type annotation")
                # else call annotation_to_schema helper to do the conversion (unsupported types will be checked in there)
                # add to properties
                properties[param.name] = annotation_to_schema(param.annotation)
                # if it has not default, add it to required list too
                if param.default is Parameter.empty:
                    required.append(param.name)
            self.tools[tool_name] = {
                "func": func,
                "schema": {
                    "name": tool_name,
                    "description": docstring,
                    "input_schema": {
                        "type": "object",
                        "properties": properties,
                        "required": required,
                        "additionalProperties": False
                    }
                }
            }
            return func
        return decorator(fn) if fn is not None else decorator

    def schemas(self) -> list[dict[str, Any]]:
        """[{"name", "description", "input_schema"}, ...] in registration order."""
        return [entry["schema"] for entry in self.tools.values()]

    def dispatch(self, call: ToolUseBlock) -> ToolResultBlock:
        """Validate `call.input` against the schema, invoke, serialize the result.

        MUST NOT raise for anything the model can cause (unknown tool, bad args,
        tool exception, unserializable return) -> return is_error=True with an
        actionable message the model can use to self-correct.
        """
        pass



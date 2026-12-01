# Module 1 — ReAct Loop & Structured Tool Registry

## Context
You own the core loop of an internal agent runtime. Tool authors register plain
Python functions; the runtime must expose them to the model as JSON schemas,
validate model-generated arguments, execute, and feed results back until the
model answers or the step budget runs out. No frameworks. Stdlib only.

## Implement
- `module1_react/tools.py` — `ToolRegistry.register / schemas / dispatch`
- `module1_react/agent.py` — `run_agent`

`common/llm.py` (types + `MockLLMClient`) is fixed. Don't modify it.

## Requirements

### Schema generation (at registration time, not per call)
| Python annotation       | JSON schema                                  |
|-------------------------|----------------------------------------------|
| `str` / `int` / `float` / `bool` | `string` / `integer` / `number` / `boolean` |
| `list[T]`               | `{"type":"array","items":<T>}`               |
| `dict` / `dict[str,T]`  | `{"type":"object"}`                          |
| `Literal["a","b"]`      | `{"type":"string","enum":["a","b"]}`         |
| `Optional[T]` / `T \| None` | schema of `T` (null is accepted at validation) |
| `Annotated[T, "desc"]`  | schema of `T` + `"description": "desc"`      |

- `required` = params with no default, in signature order.
- `additionalProperties: false`.
- Tool description = `inspect.getdoc(fn)`; it's required.
- Fail fast: `TypeError` for unannotated params, unsupported types, `*args`/`**kwargs`.
  `ValueError` for a missing docstring or a duplicate name.

### Dispatch
- Validate against the schema you generated: required, unknown keys, types, enum,
  list item types. `bool` is **not** an `int`/`number`. `int` **is** a valid `number`.
- `str` return → as-is. Anything else → `json.dumps`.
- Never raise for errors the model can cause. Return `is_error=True` with a message
  the model can act on (what was wrong + what is valid).

### Loop
- One **step** = one LLM call. `max_steps < 1` → `ValueError`.
- The presence of `tool_use` blocks drives the loop, not `stop_reason`.
- `stop_reason == "max_tokens"` → stop with status `truncated`. Don't execute any
  tool call from that response, because its arguments may be cut off.
- Append the assistant turn exactly as returned. Return all tool results for one
  turn in a **single** user message, in the same order as the `tool_use` blocks.
- **Transcript invariant:** in the returned `messages`, every `tool_use` is answered
  by a matching `tool_result` in the next message. This holds for every status.
  (Real APIs reject the next request otherwise.)
- Don't mutate the caller's `history`.

## Run
```bash
cd ~/workplace/agentic-ai-bootcamp
python -m unittest module1_react.test_module1 -v
```

## Submission
Paste `tools.py` + `agent.py` and the test output. Expect a review covering
complexity, abstraction boundaries, and failure semantics, followed by production
follow-up questions.

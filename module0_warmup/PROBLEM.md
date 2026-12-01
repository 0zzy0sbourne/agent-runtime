# Module 0 — Warm-up: the smallest agent loop

**Target time:** 20–30 min. About 30–40 lines of code.

## Goal
Build the core loop with nothing else in the way. The schemas are written for
you, and the tool arguments are assumed to be valid.

## Implement (`module0_warmup/agent.py`)
1. `execute_tool(call, tools)` runs one tool call and returns a `ToolResultBlock`.
   - Success → `content=str(result)`.
   - Unknown tool or exception → `is_error=True` with a useful message. **Never raise.**
2. `run_agent(llm, tools, schemas, user_input, max_steps=5)` runs the loop:

```
messages = [user message]
repeat up to max_steps:
    reply = llm.complete(system="", messages=..., tools=schemas)
    add reply as assistant message
    no tool calls in reply?  → return its text
    else run each call → ONE user message with all results (same order)
return None  (ran out of steps)
```

## Key concepts this exercises
- The model **asks**, and your code **does**. The model never runs anything itself.
- Every `tool_result` carries the `tool_use_id` of the call it answers.
- Errors are data. A failed tool becomes a message the model can react to.
- `max_steps` is your guard against a model that never stops.

## Run
```bash
cd ~/workplace/agentic-ai-bootcamp
python -m unittest module0_warmup.test_module0 -v
```

## What Module 1 adds afterwards
Generating schemas from type hints, validating arguments, `truncated` handling,
the transcript invariant, and conversation history.

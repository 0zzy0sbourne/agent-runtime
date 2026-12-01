"""Module 0 — Warm-up: the smallest possible agent loop.  YOUR CODE GOES HERE.

No schema generation, no validation. The tool schemas are written by hand for
you (see test_module0.py). Focus only on the loop and the message protocol.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from common.llm import LLMClient, Message, TextBlock, ToolResultBlock, ToolUseBlock


@dataclass
class AgentResult:
    final_text: str | None   # the model's final answer, or None if max_steps ran out
    messages: list[Message]  # the full conversation
    steps: int               # how many times you called the LLM


def execute_tool(call: ToolUseBlock, tools: dict[str, Callable[..., Any]]) -> ToolResultBlock:
    """Run one tool call and wrap the outcome in a ToolResultBlock.

    - Unknown tool name   -> is_error=True, say which tool was not found
    - Tool raises         -> is_error=True, include the exception message
    - Success             -> content=str(return value)
    The tool_use_id must be call.id, so the model knows which call this answers.
    """
    
    # LOOKUP 
    fn = tools.get(call.name)
    if fn is None: 
        return ToolResultBlock(
            tool_use_id = call.id, 
            content = f"Unknown tool: {call.name}", 
            is_error = True 
        )

    # EXECUTION AND CATCH 
    try: 
        result = fn(**call.input) 
        return ToolResultBlock(tool_use_id=call.id, content=str(result))
    except Exception as e: 
        return ToolResultBlock(
            tool_use_id=call.id, 
            content=f"{type(e).__name__}: {e}", 
            is_error=True
        )

def run_agent(
    llm: LLMClient,
    tools: dict[str, Callable[..., Any]],
    schemas: list[dict[str, Any]],
    user_input: str,
    *,
    max_steps: int = 5,
) -> AgentResult:
    """The ReAct loop.

    Hints (one possible shape):
      1. Start the conversation with the user's message.
      2. Call the LLM with the conversation and the schemas.
      3. Add the model's reply to the conversation as an assistant message.
      4. If the reply has no ToolUseBlocks, you're done: return its text.
      5. Otherwise run every tool call, put ALL results in ONE user message, go to 2.
      6. Stop after max_steps LLM calls and return final_text=None.
    """
    # construct the user input - messages
    messages = [Message(role="user", content=[TextBlock(user_input)])] 
    for step in range(1, max_steps + 1): 
        # call LLM with user input / message - response is in type of LLMResponse
        response = llm.complete(system="", messages=messages, tools=schemas)

        # add assistant messages to history 
        messages.append(Message(role="assistant", content=response.content))
    
        # extract new tool calls if we have in the response 
        tool_calls = [i for i in response.content if isinstance(i, ToolUseBlock)]
    
        # check if all tool uses are completed
        if len(tool_calls) == 0: 
            # we can return the text of the TextBlocks in the response content 
            # content might have ToolResultBlock instances as well
            text = "".join(b.text for b in response.content if isinstance(b, TextBlock))
            return AgentResult(final_text=text, messages=messages, steps=step)
        else: 
            # if there is still ToolUseBlock, we should keep calling them. 
            # for every tool we have in tool_calls, we should call execute_tool 
            results = [execute_tool(tool, tools) for tool in tool_calls]
            messages.append(Message(role="user", content=results))
    
    # if we cannot return anything until this point, we should just return None
    return AgentResult(final_text=None, messages=messages, steps=max_steps)

                
    

    





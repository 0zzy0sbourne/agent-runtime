"""Module 0 acceptance tests. Run from repo root:
    python -m unittest module0_warmup.test_module0 -v
"""
from __future__ import annotations

import unittest

from common.llm import MockLLMClient, Message, TextBlock, ToolUseBlock, text_response, tool_response
from module0_warmup.agent import execute_tool, run_agent


# --- Tools: plain functions + hand-written schemas (Module 1 makes you generate these)
def get_weather(city: str) -> str:
    return f"21C and sunny in {city}"


def add(a: float, b: float) -> float:
    return a + b


def divide(a: float, b: float) -> float:
    return a / b


TOOLS = {"get_weather": get_weather, "add": add, "divide": divide}

SCHEMAS = [
    {"name": "get_weather", "description": "Get the weather for a city.",
     "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}},
    {"name": "add", "description": "Add two numbers.",
     "input_schema": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                      "required": ["a", "b"]}},
    {"name": "divide", "description": "Divide a by b.",
     "input_schema": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                      "required": ["a", "b"]}},
]


class TestExecuteTool(unittest.TestCase):
    def test_success(self):
        r = execute_tool(ToolUseBlock("t1", "add", {"a": 2, "b": 3}), TOOLS)
        self.assertEqual((r.tool_use_id, r.content, r.is_error), ("t1", "5", False))

    def test_unknown_tool(self):
        r = execute_tool(ToolUseBlock("t1", "fly", {}), TOOLS)
        self.assertTrue(r.is_error)
        self.assertIn("fly", r.content)

    def test_tool_exception(self):
        r = execute_tool(ToolUseBlock("t1", "divide", {"a": 1, "b": 0}), TOOLS)
        self.assertTrue(r.is_error)
        self.assertIn("division by zero", r.content)


class TestRunAgent(unittest.TestCase):
    def test_direct_answer(self):
        llm = MockLLMClient([text_response("Hello!")])
        res = run_agent(llm, TOOLS, SCHEMAS, "hi")
        self.assertEqual((res.final_text, res.steps), ("Hello!", 1))
        self.assertEqual(llm.calls[0]["messages"], [Message("user", [TextBlock("hi")])])
        self.assertEqual(llm.calls[0]["tools"], SCHEMAS)

    def test_one_tool_call(self):
        llm = MockLLMClient([
            tool_response(ToolUseBlock("t1", "get_weather", {"city": "Paris"})),
            text_response("It's sunny in Paris."),
        ])
        res = run_agent(llm, TOOLS, SCHEMAS, "Weather in Paris?")
        self.assertEqual((res.final_text, res.steps), ("It's sunny in Paris.", 2))

        sent = llm.calls[1]["messages"]
        self.assertEqual([m.role for m in sent], ["user", "assistant", "user"])
        self.assertEqual(sent[2].content[0].tool_use_id, "t1")
        self.assertEqual(sent[2].content[0].content, "21C and sunny in Paris")
        self.assertEqual(len(res.messages), 4)  # user, assistant, user(tool_result), assistant

    def test_two_calls_in_one_turn(self):
        llm = MockLLMClient([
            tool_response(ToolUseBlock("t1", "add", {"a": 1, "b": 1}),
                          ToolUseBlock("t2", "get_weather", {"city": "Oslo"})),
            text_response("done"),
        ])
        run_agent(llm, TOOLS, SCHEMAS, "go")
        last = llm.calls[1]["messages"][-1]
        self.assertEqual(last.role, "user")
        self.assertEqual([b.tool_use_id for b in last.content], ["t1", "t2"])

    def test_error_goes_back_to_model(self):
        llm = MockLLMClient([
            tool_response(ToolUseBlock("t1", "divide", {"a": 1, "b": 0})),
            text_response("Can't divide by zero."),
        ])
        res = run_agent(llm, TOOLS, SCHEMAS, "1/0?")
        self.assertEqual(res.final_text, "Can't divide by zero.")
        self.assertTrue(llm.calls[1]["messages"][-1].content[0].is_error)

    def test_max_steps(self):
        llm = MockLLMClient(lambda msgs, tools: tool_response(ToolUseBlock("t", "add", {"a": 1, "b": 1})))
        res = run_agent(llm, TOOLS, SCHEMAS, "loop", max_steps=3)
        self.assertIsNone(res.final_text)
        self.assertEqual(res.steps, 3)
        self.assertEqual(len(llm.calls), 3)


if __name__ == "__main__":
    unittest.main()

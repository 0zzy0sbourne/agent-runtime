"""Module 1 acceptance tests. Run from repo root:
    python -m unittest module1_react.test_module1 -v
"""
from __future__ import annotations

import json
import unittest
from typing import Annotated, Literal, Optional

from common.llm import (
    LLMResponse, Message, MockLLMClient, TextBlock, ToolResultBlock, ToolUseBlock,
    text_response, tool_response,
)
from module1_react.agent import run_agent
from module1_react.tools import ToolRegistry


def make_registry(counter: list | None = None) -> ToolRegistry:
    reg = ToolRegistry()

    @reg.register
    def get_weather(city: Annotated[str, "City name, e.g. 'Paris'"],
                    unit: Literal["c", "f"] = "c") -> dict:
        """Get the current weather for a city."""
        return {"city": city, "temp": 21 if unit == "c" else 70, "unit": unit}

    @reg.register(name="add")
    def add_numbers(a: float, b: float) -> float:
        """Add two numbers."""
        return a + b

    @reg.register
    def boom() -> str:
        """Always fails."""
        raise RuntimeError("disk on fire")

    @reg.register
    def bad_return() -> object:
        """Returns something not JSON-serializable."""
        return object()

    @reg.register
    def side_effect() -> str:
        """Increments a counter."""
        if counter is not None:
            counter.append(1)
        return "done"

    return reg


def assert_transcript_valid(tc: unittest.TestCase, messages: list[Message]) -> None:
    """Every assistant tool_use must be answered, in order, by the very next user message."""
    for i, m in enumerate(messages):
        if m.role != "assistant":
            continue
        ids = [b.id for b in m.content if isinstance(b, ToolUseBlock)]
        if not ids:
            continue
        tc.assertLess(i + 1, len(messages), f"dangling tool_use at message {i}")
        nxt = messages[i + 1]
        tc.assertEqual(nxt.role, "user")
        got = [b.tool_use_id for b in nxt.content if isinstance(b, ToolResultBlock)]
        tc.assertEqual(got, ids, f"tool_result ids/order mismatch after message {i}")


# ======================================================================= schema
class TestSchema(unittest.TestCase):
    def test_full_schema_shape(self):
        s = {x["name"]: x for x in make_registry().schemas()}
        self.assertEqual(s["get_weather"], {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, e.g. 'Paris'"},
                    "unit": {"type": "string", "enum": ["c", "f"]},
                },
                "required": ["city"],
                "additionalProperties": False,
            },
        })

    def test_name_override_and_order(self):
        names = [x["name"] for x in make_registry().schemas()]
        self.assertEqual(names, ["get_weather", "add", "boom", "bad_return", "side_effect"])

    def test_container_optional_bool_int(self):
        reg = ToolRegistry()

        @reg.register
        def search(query: str, tags: list[str], limit: Optional[int] = None,
                   exact: bool = False, n: int = 5) -> list:
            """Search."""
            return []

        props = reg.schemas()[0]["input_schema"]["properties"]
        self.assertEqual(props["tags"], {"type": "array", "items": {"type": "string"}})
        self.assertEqual(props["limit"], {"type": "integer"})
        self.assertEqual(props["exact"], {"type": "boolean"})
        self.assertEqual(props["n"], {"type": "integer"})
        self.assertEqual(reg.schemas()[0]["input_schema"]["required"], ["query", "tags"])

    def test_decorator_returns_original_function(self):
        reg = ToolRegistry()

        @reg.register
        def echo(x: str) -> str:
            """Echo."""
            return x

        self.assertEqual(echo("hi"), "hi")

    def test_registration_errors(self):
        reg = ToolRegistry()
        with self.assertRaises(TypeError):
            @reg.register
            def no_ann(x) -> str:
                """x"""
        with self.assertRaises(TypeError):
            @reg.register
            def varargs(*xs: int) -> str:
                """x"""
        with self.assertRaises(TypeError):
            @reg.register
            def unsupported(x: set[int]) -> str:
                """x"""
        with self.assertRaises(ValueError):
            @reg.register
            def no_doc(x: int) -> str:
                return ""

        @reg.register
        def dup(x: int) -> str:
            """x"""
        with self.assertRaises(ValueError):
            reg.register(dup)


# ===================================================================== dispatch
class TestDispatch(unittest.TestCase):
    def setUp(self):
        self.reg = make_registry()

    def call(self, name, **inp) -> ToolResultBlock:
        return self.reg.dispatch(ToolUseBlock(id="t1", name=name, input=inp))

    def test_ok_dict_result(self):
        r = self.call("get_weather", city="Paris", unit="f")
        self.assertFalse(r.is_error)
        self.assertEqual(r.tool_use_id, "t1")
        self.assertEqual(json.loads(r.content), {"city": "Paris", "temp": 70, "unit": "f"})

    def test_int_accepted_for_float(self):
        r = self.call("add", a=1, b=2.5)
        self.assertFalse(r.is_error, r.content)
        self.assertEqual(json.loads(r.content), 3.5)

    def test_bool_is_not_a_number(self):
        self.assertTrue(self.call("add", a=True, b=1).is_error)

    def test_unknown_tool_lists_available(self):
        r = self.call("nope")
        self.assertTrue(r.is_error)
        self.assertIn("nope", r.content)
        self.assertIn("get_weather", r.content)

    def test_missing_required(self):
        r = self.call("get_weather")
        self.assertTrue(r.is_error)
        self.assertIn("city", r.content)

    def test_unexpected_arg(self):
        r = self.call("get_weather", city="Paris", country="FR")
        self.assertTrue(r.is_error)
        self.assertIn("country", r.content)

    def test_wrong_type(self):
        self.assertTrue(self.call("get_weather", city=42).is_error)

    def test_enum_violation(self):
        r = self.call("get_weather", city="Paris", unit="kelvin")
        self.assertTrue(r.is_error)
        self.assertIn("kelvin", r.content)

    def test_tool_exception_is_captured(self):
        r = self.call("boom")
        self.assertTrue(r.is_error)
        self.assertIn("RuntimeError", r.content)
        self.assertIn("disk on fire", r.content)

    def test_unserializable_return(self):
        self.assertTrue(self.call("bad_return").is_error)

    def test_str_return_passthrough(self):
        self.assertEqual(self.call("side_effect").content, "done")


# ======================================================================== agent
class TestAgent(unittest.TestCase):
    def test_single_tool_then_answer(self):
        reg = make_registry()
        llm = MockLLMClient([
            tool_response(ToolUseBlock("t1", "get_weather", {"city": "Paris"}), text="Checking."),
            text_response("It's 21C in Paris."),
        ])
        res = run_agent(llm, reg, "Weather in Paris?", system="be brief")

        self.assertEqual(res.status, "completed")
        self.assertEqual(res.final_text, "It's 21C in Paris.")
        self.assertEqual(res.steps, 2)
        self.assertEqual(llm.calls[0]["system"], "be brief")
        self.assertEqual(llm.calls[0]["tools"], reg.schemas())
        self.assertEqual(llm.calls[0]["messages"], [Message("user", [TextBlock("Weather in Paris?")])])

        second = llm.calls[1]["messages"]
        self.assertEqual([m.role for m in second], ["user", "assistant", "user"])
        self.assertEqual(second[1].content, llm._script[0].content)  # assistant turn preserved verbatim
        (tr,) = second[2].content
        self.assertEqual(tr.tool_use_id, "t1")
        self.assertFalse(tr.is_error)
        assert_transcript_valid(self, res.messages)
        self.assertEqual(len(res.messages), 4)

    def test_parallel_calls_single_result_message_in_order(self):
        llm = MockLLMClient([
            tool_response(ToolUseBlock("t1", "get_weather", {"city": "Oslo"}),
                          ToolUseBlock("t2", "add", {"a": 1, "b": 2})),
            text_response("ok"),
        ])
        res = run_agent(llm, make_registry(), "go")
        last = llm.calls[1]["messages"][-1]
        self.assertEqual(last.role, "user")
        self.assertEqual([b.tool_use_id for b in last.content], ["t1", "t2"])
        assert_transcript_valid(self, res.messages)

    def test_direct_answer(self):
        res = run_agent(MockLLMClient([text_response("hi")]), make_registry(), "hello")
        self.assertEqual((res.status, res.final_text, res.steps), ("completed", "hi", 1))

    def test_errors_are_fed_back_not_raised(self):
        llm = MockLLMClient([
            tool_response(ToolUseBlock("t1", "nope", {})),
            tool_response(ToolUseBlock("t2", "boom", {})),
            text_response("gave up"),
        ])
        res = run_agent(llm, make_registry(), "x")
        self.assertEqual(res.status, "completed")
        self.assertTrue(llm.calls[1]["messages"][-1].content[0].is_error)
        self.assertTrue(llm.calls[2]["messages"][-1].content[0].is_error)

    def test_max_steps(self):
        n = iter(range(10_000))
        llm = MockLLMClient(lambda msgs, tools: tool_response(
            ToolUseBlock(f"t{next(n)}", "add", {"a": 1, "b": 1})))
        res = run_agent(llm, make_registry(), "loop forever", max_steps=3)
        self.assertEqual(res.status, "max_steps_exceeded")
        self.assertIsNone(res.final_text)
        self.assertEqual(res.steps, 3)
        self.assertEqual(len(llm.calls), 3)
        assert_transcript_valid(self, res.messages)

    def test_invalid_max_steps(self):
        with self.assertRaises(ValueError):
            run_agent(MockLLMClient([]), make_registry(), "x", max_steps=0)

    def test_truncated_response_does_not_execute_tools(self):
        counter: list = []
        llm = MockLLMClient([tool_response(ToolUseBlock("t1", "side_effect", {}),
                                           stop_reason="max_tokens")])
        res = run_agent(llm, make_registry(counter), "x")
        self.assertEqual(res.status, "truncated")
        self.assertIsNone(res.final_text)
        self.assertEqual(counter, [])
        assert_transcript_valid(self, res.messages)

    def test_tool_use_blocks_drive_loop_not_stop_reason(self):
        llm = MockLLMClient([
            LLMResponse([ToolUseBlock("t1", "add", {"a": 1, "b": 1})], stop_reason="end_turn"),
            text_response("2"),
        ])
        res = run_agent(llm, make_registry(), "1+1")
        self.assertEqual((res.status, res.final_text, res.steps), ("completed", "2", 2))

    def test_history_not_mutated_and_prepended(self):
        history = [Message("user", [TextBlock("earlier")]), Message("assistant", [TextBlock("ack")])]
        snapshot = [Message(m.role, list(m.content)) for m in history]
        llm = MockLLMClient([text_response("done")])
        res = run_agent(llm, make_registry(), "now", history=history)
        self.assertEqual(history, snapshot)
        self.assertEqual(llm.calls[0]["messages"][:2], snapshot)
        self.assertEqual(len(res.messages), 4)


if __name__ == "__main__":
    unittest.main()

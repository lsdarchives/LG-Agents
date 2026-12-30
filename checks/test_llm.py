"""Offline check: rejected tool calls (Groq 400 tool_use_failed) don't end the run.

A final answer sent as a call to a non-existent tool is recovered as text; a malformed call to a
real tool is asked for again, a limited number of times.
"""

import json

import groq
import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from devteam import llm
from devteam.builder import parse_result
from devteam.config import MAX_TOOL_CALL_RETRIES, RETRY_WAITS
from devteam.llm import _recover_phantom_tool_call, invoke_messages


class FakeGroqError(Exception):
    def __init__(self, name):
        gen = json.dumps({"name": name, "arguments": {"status": "done", "summary": "ok"}})
        self.body = {"error": {"code": "tool_use_failed", "failed_generation": gen}}


def test_phantom_tool_recovered_as_text():
    msg = _recover_phantom_tool_call(FakeGroqError("json"), {"write_artifact"})
    assert json.loads(msg.content) == {"status": "done", "summary": "ok"}
    assert not msg.tool_calls


def test_unparsable_phantom_keeps_raw_text():
    exc = FakeGroqError("json")
    exc.body["error"]["failed_generation"] = (
        '{"name": "json", "arguments": {"root_cause": "x"}\n{"status": "done", "summary": "ok"}}'
    )
    msg = _recover_phantom_tool_call(exc, {"view_file"})
    assert parse_result(msg.content).summary == "ok"


def test_real_tool_failure_not_recovered():
    assert _recover_phantom_tool_call(FakeGroqError("write_artifact"), {"write_artifact"}) is None


def test_other_errors_not_recovered():
    assert _recover_phantom_tool_call(ValueError("boom"), set()) is None


class MalformedToolCall(Exception):
    """A real tool with arguments that are not JSON."""

    def __init__(self, failed_generation='{"name": "run_tests", "arguments": {"target": tests"}'):
        self.body = {"error": {"code": "tool_use_failed", "failed_generation": failed_generation}}
        super().__init__(f"Error code: 400 - {self.body}")


class FakeModel:
    """Plays back a script of replies and errors, recording the messages of each request."""

    def __init__(self, *script):
        self.script = list(script)
        self.requests = []

    def invoke(self, messages):
        self.requests.append(list(messages))
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


@pytest.fixture
def waits(monkeypatch):
    """Record rate-limit waits instead of sleeping."""
    recorded = []
    monkeypatch.setattr(llm.time, "sleep", recorded.append)
    return recorded


def test_empty_arguments_are_repaired_without_asking_again(waits):
    """The exact text that ended live runs check-phase04-80526a and check-phase04-63a0c1."""
    model = FakeModel(MalformedToolCall('{"name": "run_tests", "arguments": {""}"}'))
    reply = invoke_messages(model, [HumanMessage("build it")], "fast", {"run_tests"})
    assert [(call["name"], call["args"]) for call in reply.tool_calls] == [("run_tests", {})]
    assert reply.tool_calls[0]["id"]
    assert len(model.requests) == 1


@pytest.mark.parametrize("raw", [
    '{"name": "create_file", "arguments": {"path": "a.py", "content": "x}',  # content would be lost
    '{"name": "json", "arguments": {""}"}',  # not a real tool
])
def test_only_truly_empty_arguments_are_repaired(raw):
    assert llm._repair_empty_arguments(MalformedToolCall(raw), {"create_file", "run_tests"}) is None


def test_malformed_real_tool_call_is_asked_again(waits):
    reply = AIMessage("ok")
    model = FakeModel(MalformedToolCall(), reply)
    messages = [HumanMessage("build it")]

    assert invoke_messages(model, messages, "fast", {"run_tests"}) is reply
    assert model.requests[0] == messages
    assert model.requests[1] == [*messages, HumanMessage(llm.TOOL_CALL_NOTE)]
    assert len(messages) == 1  # the correction is not kept in the agent's history
    assert waits == []


def test_malformed_tool_call_retry_is_limited(waits):
    model = FakeModel(*[MalformedToolCall() for _ in range(MAX_TOOL_CALL_RETRIES + 5)])
    with pytest.raises(RuntimeError, match="malformed tool call"):
        invoke_messages(model, [HumanMessage("build it")], "fast", {"run_tests"})
    assert len(model.requests) == MAX_TOOL_CALL_RETRIES + 1
    assert waits == []


def test_malformed_call_mentioning_503_is_not_a_rate_limit(waits):
    broken = MalformedToolCall('{"name": "create_file", "arguments": {"content": "status = 503"')
    model = FakeModel(broken, AIMessage("ok"))
    invoke_messages(model, [HumanMessage("build it")], "fast", {"create_file"})
    assert waits == []


def test_malformed_calls_do_not_use_up_rate_limit_retries(waits):
    limited = [RuntimeError("429 slow down") for _ in RETRY_WAITS]
    model = FakeModel(MalformedToolCall(), *limited, MalformedToolCall(), AIMessage("ok"))
    assert invoke_messages(model, [HumanMessage("build it")], "fast", {"run_tests"}).text == "ok"
    assert waits == RETRY_WAITS


def test_lost_connection_is_retried(waits):
    lost = groq.APIConnectionError(request=httpx.Request("POST", "https://example.test"))
    model = FakeModel(lost, lost, AIMessage("ok"))
    assert invoke_messages(model, [HumanMessage("hi")], "fast").text == "ok"
    assert waits == RETRY_WAITS[:2]

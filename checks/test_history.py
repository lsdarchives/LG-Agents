"""Offline check: long conversations are shortened to the provider's request limit without breaking them."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from devteam.builder import build_agent
from devteam.history import fit, size
from devteam.llm import PromptTooLarge, invoke_messages
from devteam.registry import load_registry
from devteam.toolbox import Workspace


def _conversation(rounds: int, chars: int = 1000):
    messages = [SystemMessage("rules"), HumanMessage("## task\nbuild\n\n## design\n" + "d" * 500)]
    for n in range(rounds):
        call = {"name": "create_file", "args": {"path": f"a{n}.py", "content": "x" * chars}, "id": f"c{n}"}
        messages += [AIMessage("", tool_calls=[call]), ToolMessage(f"Created a{n}.py", tool_call_id=f"c{n}")]
    return messages


def test_short_conversations_are_untouched():
    messages = _conversation(2)
    assert fit(messages, 10_000) is messages


def test_oldest_rounds_become_a_note():
    messages = _conversation(8)
    sent = fit(messages, 4_000)
    assert size(sent) <= 4_000 and len(messages) == 18  # the real history is unchanged
    assert sent[:2] == messages[:2] and sent[-2:] == messages[-2:]
    assert "- create_file(path='a0.py'" in sent[2].text and "Created a0.py" in sent[2].text
    # Every tool answer still follows the call it belongs to; otherwise the provider rejects it.
    called = {c["id"] for m in sent if isinstance(m, AIMessage) for c in m.tool_calls}
    assert called == {m.tool_call_id for m in sent if isinstance(m, ToolMessage)}


def test_oversized_inputs_lose_the_end_of_the_longest_section():
    messages = [SystemMessage("rules"), HumanMessage("## task\nbuild\n\n## design\n" + "d" * 9_000)]
    sent = fit(messages, 5_000)
    assert size(sent) <= 5_100
    assert "## task\nbuild" in sent[1].text and "cut to fit" in sent[1].text


class TooLarge(Exception):
    status_code = 413


class PickyModel:
    """Refuses requests above `limit` characters, like Groq's free tier."""

    def __init__(self, limit):
        self.limit, self.sizes = limit, []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.sizes.append(size(messages))
        if self.sizes[-1] > self.limit:
            raise TooLarge("Error code: 413 - Request too large for model")
        return AIMessage('{"blame": "code"} {"status": "done", "summary": "ok"}')


def test_too_large_is_not_retried_as_is():
    model = PickyModel(10)
    with pytest.raises(PromptTooLarge):
        invoke_messages(model, [HumanMessage("x" * 50)], "fast")
    assert len(model.sizes) == 1


def test_agent_shortens_a_refused_request(tmp_path, monkeypatch):
    model = PickyModel(15_000)
    monkeypatch.setattr("devteam.builder.get_llm", lambda tier: model)
    registry = load_registry()
    agent = build_agent(registry.get("debugger"), registry.shared_rules, task_id="T1")
    output = agent({"design": "d" * 30_000, "task": "T1"}, Workspace(tmp_path))
    assert output["result"].status == "done"
    assert len(model.sizes) == 2 and model.sizes[1] <= 15_000

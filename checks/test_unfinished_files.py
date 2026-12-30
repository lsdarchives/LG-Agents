"""An agent that stops early is told which files of its task are missing (seen live: 2 of 5 written)."""

import pytest
from langchain_core.messages import AIMessage

from checks.fakes import task
from devteam.builder import build_agent
from devteam.config import MAX_FILE_REMINDERS
from devteam.registry import load_registry
from devteam.team_graph import _expected_files
from devteam.toolbox import Workspace

GAVE_UP = AIMessage('{"status": "failed", "summary": "Missing implementation."}')
DONE = AIMessage('{"status": "done", "summary": "ok"}')


def _create(path: str) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": "create_file", "args": {"path": path, "content": "x = 1\n"}, "id": path}])


class _Script:
    def __init__(self, *replies):
        self.replies, self.asked = list(replies), []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.asked.append(messages[-1].text)
        return self.replies.pop(0)


@pytest.fixture
def play(tmp_path, monkeypatch):
    def run(*replies, files=("app/a.py", "app/b.py"), max_steps=None):
        model, registry = _Script(*replies), load_registry()
        monkeypatch.setattr("devteam.builder.get_llm", lambda tier: model)
        spec = registry.get("backend_dev")
        spec = spec.model_copy(update={"max_steps": max_steps or spec.max_steps})
        agent = build_agent(spec, "", task_id="T1", stack="python-fastapi", expected_files=list(files))
        return agent({}, Workspace(tmp_path))["result"], model

    return run


def test_agent_goes_on_until_its_files_exist(play):
    result, model = play(_create("app/a.py"), GAVE_UP, _create("app/b.py"), DONE)
    assert result.status == "done"
    reminder = model.asked[2]
    assert "app/b.py" in reminder and "app/a.py" not in reminder


def test_reminders_are_limited(play):
    result, model = play(*[GAVE_UP] * 9)
    assert result.status == "failed" and len(model.asked) == 1 + MAX_FILE_REMINDERS


def test_no_reminder_without_a_reason(play):
    assert len(play(_create("app/a.py"), _create("app/b.py"), DONE)[1].asked) == 3
    blocked = AIMessage('{"status": "blocked", "summary": "?", "questions": ["Which id type?"]}')
    assert play(blocked, files=["app/c.py"])[0].status == "blocked"  # its question comes first
    assert len(play(_create("app/d.py"), GAVE_UP, files=["app/e.py"], max_steps=1)[1].asked) == 2  # budget used up


def test_each_agent_answers_for_its_own_files():
    item = task("T1", files=["app/a.py", "tests/test_t1.py"], test_file="tests/test_t1.py")
    assert _expected_files("backend_dev", item) == ["app/a.py"]
    assert _expected_files("test_engineer", item) == ["tests/test_t1.py"]
    assert _expected_files("debugger", item) == []

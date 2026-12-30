"""Step 19 offline checks: independent tasks overlap, never share files, and stay within the limits."""

import subprocess
import sys
import threading
import time

import pytest

from checks.fakes import FakeTeam, report, run_team, task
from devteam import llm, team_graph
from devteam.artifacts import stack_profile
from devteam.claims import TaskGuard, claim, held_by_others, release
from devteam.config import MAX_ACTIVATIONS, MAX_PARALLEL_BUILDERS, MAX_TASK_ACTIVATIONS
from devteam.qa import ensure_project_files
from devteam.team_state import initial_team_state
from devteam.toolbox import ToolError, Workspace


def test_independent_tasks_are_built_at_the_same_time(tmp_path, monkeypatch):
    meeting = threading.Barrier(2, timeout=10)  # breaks unless both builders are inside at once
    team = FakeTeam([task("T1"), task("T2")], script={"backend_dev": lambda *_: meeting.wait() and None})
    state, events = run_team(tmp_path, monkeypatch, team)
    assert state["status"] == "done"
    order = [(e["type"], e["task"]) for e in events if e.get("agent") == "backend_dev" and e["type"] in {"activate", "result"}]
    assert [kind for kind, _ in order] == ["activate", "activate", "result", "result"]
    assert {name for _, name in order} == {"T1", "T2"}


@pytest.mark.parametrize("second", [
    task("T2", files=["app/t1.py", "app/other.py"]),  # shares a file
    task("T2", files=[]),  # could touch anything
    task("T2", depends_on=["T1"]),
])
def test_tasks_that_could_collide_run_one_after_the_other(tmp_path, monkeypatch, second):
    team = FakeTeam([task("T1"), second])
    state, events = run_team(tmp_path, monkeypatch, team)
    assert state["status"] == "done"
    activity = [e["task"] for e in events if e.get("task") and e["type"] in {"activate", "tests"}]
    assert activity == sorted(activity)  # all of T1, then all of T2


def test_no_more_than_the_allowed_number_run_at_once(tmp_path, monkeypatch):
    running, peak, lock = [0], [0], threading.Lock()

    def builder(*_):
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        time.sleep(0.05)
        with lock:
            running[0] -= 1

    state, _ = run_team(tmp_path, monkeypatch, FakeTeam([task(f"T{n}") for n in range(1, 6)], script={"backend_dev": builder}))
    assert state["status"] == "done" and peak[0] == MAX_PARALLEL_BUILDERS


def test_each_branch_gets_its_own_diagnosis_and_report(tmp_path, monkeypatch):
    seen = []

    def quality(ws, task_id, test_file=None):
        seen.append(task_id)
        return report(seen.count(task_id) > 1 or task_id == "all", task_id=task_id, output=f"{task_id} is broken")

    def debugger(inputs, workspace, call):
        broken = "T1" if "T1 is broken" in inputs["test_report"] else "T2"
        return {"data": {"blame": "code", "root_cause": f"cause of {broken}"}}

    team = FakeTeam([task("T1"), task("T2")], script={"debugger": debugger})
    state, _ = run_team(tmp_path, monkeypatch, team, quality=quality)
    assert state["status"] == "done"
    repairs = [i for name, i in team.calls if name == "backend_dev" and "diagnosis" in i]
    assert len(repairs) == 2
    for inputs in repairs:
        own = "T1" if '"id": "T1"' in inputs["task"] else "T2"
        assert f"cause of {own}" in inputs["diagnosis"]
        assert "budget_left" not in inputs["task"]


def test_failed_task_lets_the_other_one_finish_first(tmp_path, monkeypatch):
    def test_engineer(inputs, workspace, call):
        return {"status": "failed", "summary": "cannot test this"} if '"id": "T1"' in inputs["task"] else {}

    team = FakeTeam([task("T1"), task("T2"), task("T3")], script={"test_engineer": test_engineer})
    state, events = run_team(tmp_path, monkeypatch, team)
    assert state["status"] == "partial" and "cannot test this" in state["reason"]
    assert [t["status"] for t in state["task_board"]] == ["failed", "done", "todo"]
    assert [e["type"] for e in events].count("finish") == 1 and events[-1]["type"] == "finish"


def test_builder_that_gives_up_still_gets_a_diagnosis(tmp_path, monkeypatch):
    """Live run check-phase04-63a0c1 ended because the builder reported failed over a lint rule."""
    results = iter([False, True, True])
    team = FakeTeam(
        [task("T1")],
        script={"backend_dev": lambda i, w, call: {"status": "failed", "summary": "cannot fix lint"} if call == 1 else {}},
    )
    state, _ = run_team(tmp_path, monkeypatch, team, quality=lambda ws, t, f=None: report(next(results), task_id=t))
    assert state["status"] == "done" and "debugger" in team.names()


def test_running_tasks_reserve_their_activations():
    board = [task("T1", status="in_progress", budget_left=MAX_TASK_ACTIVATIONS), task("T2")]
    state = {**initial_team_state("x", "r"), "task_board": board}
    left = 7
    state["activations"] = MAX_ACTIVATIONS - MAX_TASK_ACTIVATIONS - left
    assert [t["budget_left"] for t in team_graph._tasks_to_start(state, board[:1])] == [left]
    state["activations"] += left - 1  # one activation is not enough to finish a task
    assert team_graph._tasks_to_start(state, board[:1]) == []


def test_total_activations_never_exceed_the_limit(tmp_path, monkeypatch):
    never = {"debugger": lambda *_: {"data": {"blame": "code"}}}
    team = FakeTeam([task(f"T{n}") for n in range(1, 9)], script=never)
    state, _ = run_team(tmp_path, monkeypatch, team, quality=lambda ws, t, f=None: report(False, task_id=t))
    assert state["status"] == "partial" and state["activations"] <= MAX_ACTIVATIONS


def test_guard_keeps_agents_to_their_own_files(tmp_path):
    claim(tmp_path, "T1", ["app/a.py"])
    builder = TaskGuard(tmp_path, {"id": "T2", "test_file": "tests/test_t2.py"}, "backend_dev")
    with pytest.raises(ToolError, match="changed by task T1"):
        builder("app/a.py")
    with pytest.raises(ToolError, match="read-only"):
        builder("tests/test_t2.py")
    with pytest.raises(ToolError, match="quality rules"):
        builder("ruff.toml")
    builder("app/b.py")
    builder("requirements.txt")
    assert held_by_others(tmp_path, "T1") == ["app/b.py"]
    release(tmp_path, "T1")
    builder("app/a.py")  # free again

    tester = TaskGuard(tmp_path, {"id": "T2", "test_file": "tests/test_t2.py"}, "test_engineer")
    tester("tests/test_t2.py")
    tester("tests/conftest.py")
    for path in ("app/b.py", "tests/test_t1.py"):
        with pytest.raises(ToolError, match="only write"):
            tester(path)


def test_guard_applies_to_the_file_tools(tmp_path):
    ws = Workspace(tmp_path, guard=TaskGuard(tmp_path, {"id": "T9", "test_file": "tests/test_t9.py"}, "backend_dev"))
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_t9.py").write_text("assert True\n", encoding="utf-8")
    with pytest.raises(ToolError, match="read-only"):
        ws.edit_file("tests/test_t9.py", 1, 1, "assert 1")
    with pytest.raises(ToolError, match="read-only"):
        ws.create_file("tests/test_new.py", "x = 1\n")


def test_requests_to_one_model_take_turns(monkeypatch):
    llm._slots.cache_clear()
    inside, peak = [0], [0]

    class Slow:
        def invoke(self, messages):
            inside[0] += 1
            peak[0] = max(peak[0], inside[0])
            time.sleep(0.03)
            inside[0] -= 1

    threads = [threading.Thread(target=llm.invoke_messages, args=(Slow(), [], "fast")) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert peak[0] == 1


@pytest.mark.parametrize(("text", "seconds"), [
    ("429 Please try again in 12.5s.", 13.5), ("429 try again in 1m5s", 66), ("429 slow down", 0),
])
def test_provider_wait_hint_is_used(text, seconds):
    assert llm._suggested_wait(RuntimeError(text)) == seconds


def test_fastapi_dependencies_are_not_lint_errors_but_real_ones_are(tmp_path):
    ensure_project_files(Workspace(tmp_path), stack_profile("python-fastapi"))
    code = "from fastapi import Depends\n\n\ndef get():\n    return 1\n\n\ndef route(x=Depends(get), y=get()):\n    return x, y\n"
    (tmp_path / "app.py").write_text(code, encoding="utf-8")
    command = [sys.executable, "-m", "ruff", "check", ".", "--select", "B008", "--output-format", "concise", "--no-cache"]
    output = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=False).stdout
    assert output.count("B008") == 1 and "`get`" in output

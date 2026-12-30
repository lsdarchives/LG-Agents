"""Step 20 offline checks: packaging order, retry limits, version pins and what ops agents may write."""

import json

import pytest

from checks.fakes import FakeTeam, report, run_team, task
from devteam import ops, team_graph
from devteam.artifacts import stack_catalog, stack_profile
from devteam.config import MAX_OPS_ATTEMPTS, MAX_REGRESSION_FIXES
from devteam.ops import ops_guard, pin_requirements, run_smoke, stacks_used
from devteam.toolbox import ToolError, Workspace


def _installs(monkeypatch, *results: bool) -> None:
    """Script the clean-install check. Must run after the graph's other checks are replaced."""
    outcomes = iter(results)
    original = team_graph.build_pipeline

    def build(checkpointer=None):
        def check(ws, profiles):
            ok = next(outcomes)
            return report(ok, smoke_ok=ok, ok=ok, output="ok" if ok else "ModuleNotFoundError: jinja2")

        monkeypatch.setattr(team_graph, "check_clean_install", check)
        return original(checkpointer)

    monkeypatch.setattr(team_graph, "build_pipeline", build)


def test_project_is_packaged_then_documented(tmp_path, monkeypatch):
    team = FakeTeam([task("T1")])
    state, _ = run_team(tmp_path, monkeypatch, team)
    assert state["status"] == "done" and "installs from scratch" in state["reason"]
    assert team.names()[-2:] == ["devops", "docs_writer"]
    devops = dict(team.calls)["devops"]
    assert json.loads(devops["stacks_used"])[0]["run"].startswith("uvicorn")
    assert "requirements.txt" in devops["related_files"] and "ops_report" not in devops


def test_devops_gets_the_real_output_and_a_second_try(tmp_path, monkeypatch):
    _installs(monkeypatch, False, True)
    team = FakeTeam([task("T1")])
    state, _ = run_team(tmp_path, monkeypatch, team)
    assert state["status"] == "done" and state["ops_attempts"] == 2
    second = [inputs for name, inputs in team.calls if name == "devops"][1]
    assert "jinja2" in second["ops_report"]


def test_packaging_attempts_are_limited(tmp_path, monkeypatch):
    _installs(monkeypatch, *[False] * 9)
    team = FakeTeam([task("T1")])
    state, _ = run_team(tmp_path, monkeypatch, team)
    assert state["status"] == "partial" and "Clean install" in state["reason"]
    assert team.names().count("devops") == MAX_OPS_ATTEMPTS and "docs_writer" not in team.names()


def test_missing_readme_is_not_done(tmp_path, monkeypatch):
    team = FakeTeam([task("T1")], script={"docs_writer": lambda i, ws, n: (ws.root / "README.md").unlink()})
    state, _ = run_team(tmp_path, monkeypatch, team)
    assert state["status"] == "partial" and "README.md was not written" in state["reason"]


def test_app_that_does_not_load_goes_back_to_a_builder(tmp_path, monkeypatch):
    """The smoke check runs before the review: devops may not change application code."""
    outcomes = iter([(False, "404 != 200 for /health"), (True, "ok")])
    original = team_graph.build_pipeline

    def build(checkpointer=None):
        monkeypatch.setattr(team_graph, "smoke_in_project", lambda ws, profiles: next(outcomes))
        return original(checkpointer)

    monkeypatch.setattr(team_graph, "build_pipeline", build)
    team = FakeTeam([task("T1")])
    state, _ = run_team(tmp_path, monkeypatch, team)
    assert state["status"] == "done"
    repair = [inputs for name, inputs in team.calls if name == "backend_dev"][1]
    assert "/health" in repair["diagnosis"]
    assert sum(t["id"].startswith("FIX") for t in state["task_board"]) == 1 <= MAX_REGRESSION_FIXES


class _Installed:
    python = "python"

    def install(self):
        return True, ""


def test_requirements_are_pinned_to_the_installed_versions(tmp_path, monkeypatch):
    listed = [{"name": "fastapi", "version": "1.2.3"}, {"name": "Typing_Extensions", "version": "4.0"}, {"name": "uvicorn", "version": "9.9"}]
    monkeypatch.setattr(ops, "project_environment", lambda root: _Installed())
    monkeypatch.setattr(ops, "run_in_project", lambda command, cwd: (0, "WARNING: note\n" + json.dumps(listed)))
    ws = Workspace(tmp_path)
    ws.create_file("requirements.txt", "# packages\nfastapi>=1\nuvicorn[standard]\ntyping-extensions\nunknown-package\n")
    assert pin_requirements(ws) == ["fastapi==1.2.3", "uvicorn[standard]==9.9", "typing-extensions==4.0"]
    text = (tmp_path / "requirements.txt").read_text(encoding="utf-8")
    assert text == "# packages\nfastapi==1.2.3\nuvicorn[standard]==9.9\ntyping-extensions==4.0\nunknown-package\n"


@pytest.mark.parametrize(("agent", "path", "allowed"), [
    ("devops", "Dockerfile", True), ("devops", ".env.example", True), ("devops", "scripts/start.py", True),
    ("devops", "app/main.py", False), ("devops", "tests/test_t1.py", False), ("devops", "requirements.txt", False),
    ("docs_writer", "README.md", True), ("docs_writer", "docs/api.md", True), ("docs_writer", "app/main.py", False),
])
def test_ops_agents_cannot_change_the_reviewed_code(agent, path, allowed):
    if allowed:
        ops_guard(agent)(path)
    else:
        with pytest.raises(ToolError, match="application code is final"):
            ops_guard(agent)(path)


def test_smoke_command_result_decides(tmp_path):
    import sys

    ws = Workspace(tmp_path)
    good, bad = {"name": "a", "smoke": 'python -c "print(1)"'}, {"name": "b", "smoke": 'python -c "raise SystemExit(3)"'}
    template = {"name": "c", "smoke": "python -m <pkg> --help"}
    assert run_smoke(ws, [good, template], sys.executable)[0]
    ok, output = run_smoke(ws, [good, bad], sys.executable)
    assert not ok and "exit 3" in output


def test_architect_knows_the_layout_the_smoke_check_needs():
    assert "app/main.py" in stack_catalog().split("python-fastapi (python")[1].splitlines()[0]
    assert "/health" in stack_profile("python-fastapi")["conventions"]
    assert [p["name"] for p in stacks_used([task("T1"), task("T2")])] == ["python-fastapi"]

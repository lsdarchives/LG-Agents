"""Offline check: the project's dependency file exists before QA installs from it."""

import sys
import threading

import pytest

from devteam import qa, team_graph
from devteam.artifacts import stack_profile
from devteam.builder import AgentResult
from devteam.config import RETRY_WAITS
from devteam.qa import ensure_requirements, run_in_project
from devteam.team_state import initial_team_state
from devteam.toolbox import Workspace


def test_created_file_is_what_qa_installs(tmp_path, monkeypatch):
    ws = Workspace(tmp_path)
    assert ensure_requirements(ws, stack_profile("python-fastapi"))
    packages = (tmp_path / "requirements.txt").read_text(encoding="utf-8").splitlines()[1:]
    assert packages == ["fastapi", "uvicorn", "httpx"]

    commands = []
    monkeypatch.setattr(qa, "run_in_project", lambda command, cwd, timeout: commands.append(command) or (0, ""))
    environment = object.__new__(qa._ProjectEnvironment)  # skip __init__: it builds a real venv
    environment.python, environment.workspace, environment.fingerprint = "python", ws.root, None
    environment.lock = threading.Lock()
    assert environment.install()[0]
    assert commands[0][-2:] == ["-r", str(ws.root / "requirements.txt")]


@pytest.mark.parametrize("manifest", ["requirements.txt", "pyproject.toml"])
def test_existing_manifest_is_left_alone(tmp_path, manifest):
    (tmp_path / manifest).write_text("# written by an agent\n", encoding="utf-8")
    assert not ensure_requirements(Workspace(tmp_path), stack_profile("python-fastapi"))
    assert (tmp_path / manifest).read_text(encoding="utf-8") == "# written by an agent\n"
    assert [path.name for path in tmp_path.iterdir() if path.is_file()] == [manifest]


def test_profile_that_installs_another_way_is_skipped(tmp_path):
    assert not ensure_requirements(Workspace(tmp_path), stack_profile("python-cli"))
    assert not (tmp_path / "requirements.txt").exists()


def test_run_resumed_at_the_builder_gets_the_file(tmp_path, monkeypatch):
    """Resuming at backend_dev skips select_task and test_engineer (as in check-phase04-80526a)."""
    monkeypatch.setattr(team_graph, "WORKSPACE_ROOT", tmp_path / "workspace")
    monkeypatch.setattr(team_graph, "RUNS_ROOT", tmp_path / "runs")
    seen = []

    def fake_build_agent(spec, shared_rules, task_id=None, stack=None, test_target=None, expected_files=None):
        def fake_agent(inputs, workspace, events, objective=None):
            seen.append((workspace.root / "requirements.txt").is_file())
            return {"result": AgentResult(status="done", summary="ok"), "raw": ""}

        return fake_agent

    monkeypatch.setattr(team_graph, "build_agent", fake_build_agent)
    task = {"id": "T1", "title": "Create a note", "stack": "python-fastapi", "status": "in_progress"}
    state = {**initial_team_state("notes API", "resumed"), "task_board": [task], "current_task": "T1"}
    command = team_graph.task_agent_node("backend_dev")(state)
    assert command.goto.node == "qa_runner"
    assert seen == [True]


def test_project_may_use_its_own_pytest_plugins(tmp_path, monkeypatch):
    """Django projects need pytest-django. The project's venv holds nothing it didn't ask for."""
    monkeypatch.delenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", raising=False)
    show = "import os; print(os.environ.get('PYTEST_DISABLE_PLUGIN_AUTOLOAD'))"
    assert run_in_project([sys.executable, "-c", show], tmp_path) == (0, "None")


NO_INTERNET = "NameResolutionError: Failed to resolve 'pypi.org' ([Errno 11001] getaddrinfo failed)"


def _pip(monkeypatch, *results):
    """Script pip's results; returns the waits between them."""
    outcomes, waits = iter(results), []
    monkeypatch.setattr(qa, "run_in_project", lambda command, cwd, timeout=0: next(outcomes))
    monkeypatch.setattr(qa.time, "sleep", waits.append)
    return waits


def test_install_waits_for_the_connection(tmp_path, monkeypatch):
    waits = _pip(monkeypatch, (1, NO_INTERNET), (0, "installed"))
    assert qa._pip_install(["pip"], tmp_path) == (0, "installed") and len(waits) == 1


def test_no_internet_stops_the_run_instead_of_blaming_the_code(tmp_path, monkeypatch):
    waits = _pip(monkeypatch, *[(1, NO_INTERNET)] * 9)
    with pytest.raises(qa.NetworkDown, match="Resume the run"):
        qa._pip_install(["pip"], tmp_path)
    assert waits == RETRY_WAITS


def test_wrong_package_name_is_still_the_codes_fault(tmp_path, monkeypatch):
    waits = _pip(monkeypatch, (1, "ERROR: No matching distribution found for fastapii"))
    assert qa._pip_install(["pip"], tmp_path)[0] == 1 and not waits


def test_quality_check_does_not_report_no_internet_as_a_failed_test(tmp_path, monkeypatch):
    ws = Workspace(tmp_path)
    ws.create_file("tests/test_t1.py", "def test_ok():\n    assert True\n")
    _pip(monkeypatch, *[(1, NO_INTERNET)] * 9)
    with pytest.raises(qa.NetworkDown):
        qa.run_task_checks(ws, "T1")

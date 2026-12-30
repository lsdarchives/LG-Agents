"""Step 23 offline checks: optional designers, specialist builders, accessibility review, no deploys."""

import json

import pytest

from checks.fakes import FakeTeam, routes, run_team, task
from devteam.artifacts import NOT_NEEDED, available_stacks
from devteam.builder import build_agent
from devteam.registry import load_registry
from devteam.review import has_ui
from devteam.tasks import BUILDERS, DESIGNERS, check_plan
from devteam.toolbox import Workspace, make_tools

SPECIALISTS = ["deep_learning_engineer", "rl_engineer", "mlops_engineer", "cloud_engineer"]


def _prefer(*names):
    """A Tech Lead that picks the first of `names` it is offered, else the default candidate."""
    return lambda targets: next((name for name in names if name in targets), targets[0])


def _page(inputs, ws, number):
    if number == 1:
        ws.create_file("app/static/index.html", "<h1>Notes</h1>\n")


def test_designers_run_once_and_builders_get_their_documents(tmp_path, monkeypatch):
    team = FakeTeam([task("T1", owner="frontend_dev")], route=_prefer("api_designer", "ui_ux_designer"))
    state, events = run_team(tmp_path, monkeypatch, team)
    assert state["status"] == "done"
    assert routes(events)[:5] == ["product_manager", "architect", "api_designer", "ui_ux_designer", "project_manager"]
    built = dict(team.calls)["frontend_dev"]
    assert built["api_contract"] == "# api_contract\n" and built["ui_spec"] == "# ui_spec\n"
    assert dict(team.calls)["test_engineer"]["api_contract"] == "# api_contract\n"


def test_small_project_skips_the_designers(tmp_path, monkeypatch):
    """A builder is told the contract isn't needed; "(not provided)" makes agents stop and ask for it."""
    team = FakeTeam([task("T1")])
    state, _ = run_team(tmp_path, monkeypatch, team)
    assert state["status"] == "done" and not set(DESIGNERS) & set(team.names())
    assert dict(team.calls)["backend_dev"]["api_contract"] == NOT_NEEDED


def test_designer_that_fails_is_not_asked_again(tmp_path, monkeypatch):
    def fail(inputs, ws, number):
        (ws.root / ".devteam" / "api_contract.md").unlink()
        return {"status": "blocked", "summary": "unclear", "questions": ["?"]}

    team = FakeTeam([task("T1")], script={"api_designer": fail}, route=_prefer("api_designer", "ui_ux_designer"))
    state, _ = run_team(tmp_path, monkeypatch, team)
    assert state["status"] == "done"
    assert team.names().count("api_designer") == 1 == team.names().count("ui_ux_designer")


def test_accessibility_review_only_for_projects_with_a_ui(tmp_path, monkeypatch):
    api = FakeTeam([task("T1")])
    run_team(tmp_path / "api", monkeypatch, api)
    assert "accessibility_reviewer" not in api.names()
    web = FakeTeam([task("T1", owner="frontend_dev")], script={"frontend_dev": _page})
    state, _ = run_team(tmp_path / "web", monkeypatch, web)
    assert state["status"] == "done" and web.names().count("accessibility_reviewer") == 1


def test_accessibility_finding_goes_to_the_file_owner(tmp_path, monkeypatch):
    finding = {"severity": "high", "file": "app/static/index.html", "line": 1, "issue": "no lang attribute", "wcag": "3.1.1"}

    def review(inputs, ws, number):
        return {"data": {"verdict": "fail", "findings": [finding]}} if number == 1 else {}

    board = [task("T1", owner="frontend_dev", files=["app/static/index.html"]), task("T2", depends_on=["T1"])]
    team = FakeTeam(board, script={"frontend_dev": _page, "accessibility_reviewer": review})
    state, _ = run_team(tmp_path, monkeypatch, team)
    assert state["status"] == "done"
    repairs = [inputs for name, inputs in team.calls if name == "frontend_dev"][1:]
    assert len(repairs) == 1 and "no lang attribute" in repairs[0]["diagnosis"]


def test_what_counts_as_a_ui():
    assert has_ui({"web/App.tsx": ""}, []) and has_ui({"app.py": ""}, [{"kind": "frontend"}])
    assert not has_ui({"app/main.py": "", "mockups/home.html": ""}, [{"kind": "backend"}])


@pytest.mark.parametrize("name", BUILDERS)
def test_every_builder_can_be_planned_and_built(name):
    spec = load_registry().get(name)
    assert {"task", "test_files", "stack_profile", "diagnosis"} <= set(spec.reads), "it must see the tests it has to pass"
    assert {"create_file", "edit_file", "run_tests"} <= set(spec.tools)
    assert name in load_registry().get("project_manager").prompt
    build_agent(spec, "", stack="python-fastapi")  # its tools and output format are valid


def test_specialist_stacks_can_be_planned_without_docker():
    stacks = ["python-pytorch", "python-rl", "python-data-ml", "pulumi-python"]
    check_plan([task(f"T{n}", owner, stack=s) for n, (owner, s) in enumerate(zip(SPECIALISTS, stacks, strict=True))])
    names = {profile["name"] for profile in available_stacks(docker=False)}
    assert set(stacks) <= names and not {"pyspark-local", "aws-sam-python"} & names  # these need Java / the SAM CLI
    with pytest.raises(ValueError, match="Python stack"):
        check_plan([task("T1", stack="pyspark-local")])


@pytest.mark.parametrize("command", [
    "pulumi up", "pulumi destroy --yes", "python -m pulumi up", "terraform apply", "sam deploy", "cdk deploy",
    "python -c \"import subprocess; subprocess.run(['pulumi', 'up'])\"", "python -c \"import os; os.system('pulumi up')\"",
    "python -c \"__import__('os').system('pulumi up')\"",
])
def test_cloud_engineer_can_never_deploy(tmp_path, command):
    spec = load_registry().get("cloud_engineer")
    tools = {t.name: t for t in make_tools(Workspace(tmp_path), spec.tools, stack="pulumi-python")[0]}
    assert tools["run_command"].invoke({"cmd": command}).startswith("ERROR")


def test_plan_board_shows_every_stack_to_the_cloud_engineer(tmp_path, monkeypatch):
    board = [task("T1"), task("T2", owner="cloud_engineer", stack="pulumi-python", depends_on=["T1"])]
    team = FakeTeam(board)
    run_team(tmp_path, monkeypatch, team)
    assert json.loads(dict(team.calls)["cloud_engineer"]["stacks_used"]) == ["pulumi-python", "python-fastapi"]

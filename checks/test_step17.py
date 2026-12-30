"""Step 17 offline checks: advisor choice, builder choice, plan rules, debugger routes, blocked agents."""

import json

import pytest

from checks.fakes import FakeTeam, report, routes, run_team, task
from devteam.builder import build_agent
from devteam.config import MAX_BLOCKED_CYCLES
from devteam.registry import load_registry
from devteam.tasks import ADVISORS, BUILDERS, check_plan
from devteam.team_graph import describe_candidates, next_planning_targets
from devteam.toolbox import Workspace, make_tools


def test_tech_lead_sees_every_advisor_with_its_description():
    text = describe_candidates(next_planning_targets({"prd": "p"}))
    for advisor in ADVISORS:
        assert f"- {advisor}: {load_registry().get(advisor).description}" in text


def test_chosen_advisor_runs_once_before_the_architect(tmp_path, monkeypatch):
    team = FakeTeam([task("T1")], route=lambda targets: "saas_advisor" if "saas_advisor" in targets else targets[0])
    state, events = run_team(tmp_path, monkeypatch, team)
    assert state["status"] == "done"
    assert routes(events)[:4] == ["product_manager", "saas_advisor", "architect", "project_manager"]
    architect_inputs = dict(team.calls)["architect"]
    assert architect_inputs["domain_notes"] == "# Rules\n"


def test_failed_advisor_does_not_stop_planning(tmp_path, monkeypatch):
    team = FakeTeam(
        [task("T1")],
        script={"saas_advisor": lambda *_: {"status": "failed", "summary": "no idea"}},
        route=lambda targets: "saas_advisor" if "saas_advisor" in targets else targets[0],
    )
    state, _ = run_team(tmp_path, monkeypatch, team)
    assert state["status"] == "done"
    assert team.names().count("saas_advisor") == 1


def test_each_task_goes_to_its_owner(tmp_path, monkeypatch):
    board = [task(f"T{n}", owner) for n, owner in enumerate(BUILDERS, start=1)]
    team = FakeTeam(board)
    state, _ = run_team(tmp_path, monkeypatch, team)
    assert state["status"] == "done"
    built = [(json.loads(inputs["task"])["owner_role"], name) for name, inputs in team.calls if name in BUILDERS]
    assert sorted(built) == sorted((owner, owner) for owner in BUILDERS)


@pytest.mark.parametrize(("change", "message"), [
    ({"owner_role": "game_dev"}, "owner_role 'game_dev'"),
    ({"stack": "nestjs"}, "Python stack"),
    ({"acceptance": ["AC-T1"]}, "AC-T1 is in T1, T2"),
])
def test_project_manager_is_told_why_a_plan_is_rejected(tmp_path, change, message):
    ws = Workspace(tmp_path)
    write = make_tools(ws, ["write_artifact"])[0][0]
    reply = write.invoke({"name": "tasks.json", "content": json.dumps([task("T1"), task("T2", **change)])})
    assert reply.startswith("ERROR: plan rejected") and message in reply
    assert ws.artifacts() == {}  # nothing saved, so the missing-output check still applies
    good = write.invoke({"name": "task_board", "content": json.dumps([task("T1"), task("T2")])})
    assert good.startswith("Saved artifact tasks.json")


def test_plan_from_the_failed_live_run_is_rejected():
    """check-phase04-e14962: split by layer, with all six API criteria on every task."""
    criteria = [f"AC{n}" for n in range(1, 7)]
    with pytest.raises(ValueError, match="Split by feature"):
        check_plan([task("T1", acceptance=criteria), task("T2", acceptance=criteria), task("T3", acceptance=criteria)])


def _fails_until(run: int):
    """A quality runner whose first `run` - 1 results fail."""
    seen = []

    def quality(ws, task_id, test_file=None):
        seen.append(task_id)
        return report(len(seen) >= run, task_id=task_id)

    return quality


def test_wrong_test_goes_back_to_the_test_engineer_once(tmp_path, monkeypatch):
    team = FakeTeam([task("T1")], script={"debugger": lambda *_: {"data": {"blame": "test", "root_cause": "AC1 says 201"}}})
    state, _ = run_team(tmp_path, monkeypatch, team, quality=_fails_until(3))
    assert state["status"] == "done"
    work = team.names()[team.names().index("test_engineer") : team.names().index("code_reviewer")]
    # First blame: the test is corrected and rechecked without the builder. Second: the builder.
    assert work == ["test_engineer", "backend_dev", "debugger", "test_engineer", "debugger", "backend_dev"]
    corrections = [inputs for name, inputs in team.calls if name == "test_engineer"]
    assert "diagnosis" not in corrections[0] and "AC1 says 201" in corrections[1]["diagnosis"]


def test_blocked_agent_gets_an_answer_and_continues(tmp_path, monkeypatch):
    def builder(inputs, workspace, call):
        return {"status": "blocked", "summary": "unclear", "questions": ["Which id type?"]} if call == 1 else {}

    team = FakeTeam(
        [task("T1", "database_dev")],
        script={"database_dev": builder, "tech_lead": lambda *_: {"summary": "Use integers."}},
    )
    state, _ = run_team(tmp_path, monkeypatch, team)
    assert state["status"] == "done" and state["blocked_cycles"] == 1
    second = [inputs for name, inputs in team.calls if name == "database_dev"][1]
    assert json.loads(second["task"])["answers"] == ["Q: Which id type?\nA: Use integers."]
    asked = [inputs for name, inputs in team.calls if "questions" in inputs]
    assert "database_dev is blocked" in asked[0]["questions"]


def test_blocked_cycles_are_limited(tmp_path, monkeypatch):
    team = FakeTeam([task("T1")], script={"backend_dev": lambda *_: {"status": "blocked", "summary": "still unclear"}})
    state, _ = run_team(tmp_path, monkeypatch, team)
    assert state["status"] == "partial" and "still unclear" in state["reason"]
    assert team.names().count("backend_dev") == MAX_BLOCKED_CYCLES + 1


class _Script:
    """A chat model that replays fixed replies."""

    def __init__(self, replies):
        self.replies, self.asked = list(replies), []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        from langchain_core.messages import AIMessage

        self.asked.append(messages[-1].content)
        return AIMessage(self.replies.pop(0))


def test_missing_role_json_is_asked_for_once(tmp_path, monkeypatch):
    done = '{"status": "done", "summary": "ok"}'
    model = _Script([f"The route is wrong. {done}", '{"blame": "code", "root_cause": "wrong route"}'])
    monkeypatch.setattr("devteam.builder.get_llm", lambda tier: model)
    registry = load_registry()
    output = build_agent(registry.get("debugger"), registry.shared_rules, task_id="T1")({}, Workspace(tmp_path))
    assert output["result"].status == "done"
    assert output["data"]["blame"] == "code"
    assert "'blame'" in model.asked[1]

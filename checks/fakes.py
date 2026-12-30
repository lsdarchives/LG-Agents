"""A deterministic team for offline graph checks: same interface as build_agent, no model calls."""

import json

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from devteam import team_graph
from devteam.builder import AgentResult
from devteam.events import read_events
from devteam.team_state import initial_team_state

PLANNING_FILES = {
    "product_manager": "prd",
    "architect": "design",
    "project_manager": "tasks.json",
    "api_designer": "api_contract",
    "ui_ux_designer": "ui_spec",
}

APPROVALS = {
    "code_reviewer": {"verdict": "approve", "issues": []},
    "security_reviewer": {"verdict": "pass", "findings": []},
    "accessibility_reviewer": {"verdict": "pass", "findings": []},
}


def task(task_id: str, owner: str = "backend_dev", **fields) -> dict:
    return {
        "id": task_id,
        "title": f"Build {task_id}",
        "owner_role": owner,
        "stack": "python-fastapi",
        "files": [f"app/{task_id.lower()}.py"],
        "depends_on": [],
        "acceptance": [f"AC-{task_id}"],
        "status": "todo",
        **fields,
    }


class FakeTeam:
    """Scripted agents. `script[name]` is called with (inputs, workspace, call number) and returns
    overrides for the agent's reply: status, summary, data, questions. Anything else just succeeds."""

    def __init__(self, board: list[dict], script: dict | None = None, route=None):
        self.board, self.script, self.route = board, script or {}, route
        self.calls: list[tuple[str, dict]] = []  # (agent, inputs) in activation order

    def names(self) -> list[str]:
        return [name for name, _ in self.calls]

    def build_agent(self, spec, shared_rules, handoff_targets=None, task_id=None, stack=None, test_target=None, expected_files=None):
        def agent(inputs, workspace, events, objective=None):
            self.calls.append((spec.name, inputs))
            events.emit(
                "activate", agent=spec.name, objective=objective or spec.description, reads=list(inputs), task=task_id
            )
            reply, handoff = {}, None
            if spec.name == "tech_lead" and handoff_targets:
                target = self.route(list(handoff_targets)) if self.route else next(iter(handoff_targets))
                handoff = {"target": target, "objective": f"Work on {target}", "inputs": "i", "output": "o", "boundaries": "b"}
                events.emit("handoff", **{"from": "tech_lead"}, to=target, objective=handoff["objective"])
            elif spec.name in PLANNING_FILES:
                name = PLANNING_FILES[spec.name]
                workspace.write_artifact(name, json.dumps(self.board) if name == "tasks.json" else f"# {name}\n")
            elif spec.name.endswith("_advisor"):
                workspace.write_artifact("domain_notes", "# Rules\n")
            elif spec.name == "docs_writer":
                workspace.create_file("README.md", "# App\n")
            if spec.name in self.script and handoff is None:
                reply = self.script[spec.name](inputs, workspace, self.names().count(spec.name)) or {}
            data = reply.pop("data", APPROVALS.get(spec.name))
            result = AgentResult(**{"status": "done", "summary": f"{spec.name} ok", **reply})
            events.emit("result", agent=spec.name, status=result.status, summary=result.summary, task=task_id)
            return {"result": result, "data": data, "raw": json.dumps(data) if data else "", "handoff": handoff}

        return agent


def report(passed: bool = True, **fields) -> dict:
    """A qa_runner report."""
    return {
        "stack": "python",
        "passed": 1 if passed else 0,
        "failed": 0 if passed else 1,
        "lint_issues": 0,
        "tests_clean": passed,
        "lint_clean": True,
        "output": "1 passed" if passed else "1 failed",
        **fields,
    }


def offline_checks(monkeypatch) -> None:
    """Replace the checks that install packages or start the generated app."""
    monkeypatch.setattr(team_graph, "scan_security", lambda ws: "bandit found no issues.")
    monkeypatch.setattr(team_graph, "smoke_in_project", lambda ws, profiles: (True, "smoke ok"))
    monkeypatch.setattr(team_graph, "pin_requirements", lambda ws: [])
    monkeypatch.setattr(team_graph, "check_clean_install", lambda ws, profiles: report(smoke_ok=True, ok=True))


def run_team(tmp_path, monkeypatch, team: FakeTeam, quality=None, run_id: str = "offline") -> tuple[dict, list[dict]]:
    """Plan, approve and build with `team`; returns (final state, events)."""
    monkeypatch.setattr(team_graph, "WORKSPACE_ROOT", tmp_path / "workspace")
    monkeypatch.setattr(team_graph, "RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(team_graph, "build_agent", team.build_agent)
    monkeypatch.setattr(
        team_graph, "run_task_checks", quality or (lambda ws, task_id, test_file=None: report(task_id=task_id))
    )
    offline_checks(monkeypatch)
    graph = team_graph.build_pipeline(MemorySaver())
    config = {"configurable": {"thread_id": run_id}, "recursion_limit": 200}
    graph.invoke(initial_team_state("build a small app", run_id), config)
    state = graph.invoke(Command(resume={"action": "approve"}), config)
    return state, read_events(tmp_path / "runs" / run_id / "events.jsonl")


def routes(events: list[dict]) -> list[str]:
    return [event["to"] for event in events if event["type"] == "handoff"]

"""v2 team graph with a SQLite checkpointer, so any run can be resumed by its id.

Step 13 wires a FIXED planning pipeline (product_manager -> architect -> project_manager); step 14
replaces the fixed edges with the Tech Lead supervisor. (Named team_graph.py: v1 owns graph.py.)

    python -m devteam.team_graph "build a ..."          # new run
    python -m devteam.team_graph --resume <run_id>      # continue a killed/crashed run
    python -m devteam.team_graph --approve-plan <id>    # approve the saved plan (or --reject-plan)
"""

import argparse
import json
import sqlite3
import sys
import uuid
from datetime import datetime

from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from devteam.artifacts import load_inputs, stack_profile, sync_state
from devteam.builder import build_agent
from devteam.config import (
    CHECKPOINT_DB,
    MAX_ACTIVATIONS,
    MAX_BLOCKED_CYCLES,
    MAX_FIX_LOOPS,
    MAX_REGRESSION_FIXES,
    MAX_REVIEW_ROUNDS,
    RECURSION_LIMIT,
    RUNS_ROOT,
    WORKSPACE_ROOT,
)
from devteam.events import EventLog
from devteam.qa import (
    ensure_requirements,
    run_task_checks,
    scan_security,
    task_test_path,
)
from devteam.registry import load_registry
from devteam.review import (
    FULL_SUITE,
    REVIEWERS,
    blocking_findings,
    describe_findings,
    fix_task,
    fix_tasks,
    load_reviewed,
    project_files,
    render_diff,
    save_reviewed,
)
from devteam.tasks import ADVISORS, BUILDERS, owner_of, validate_task_board
from devteam.team_state import TeamState, initial_team_state
from devteam.toolbox import Workspace

PLANNING_AGENTS = ["product_manager", "architect", "project_manager"]


def next_planning_targets(artifacts: dict[str, str], last_result: dict | None = None) -> dict[str, list[str]]:
    """Return the roles that may work next: the owner of the next missing planning artifact, plus,
    between the PRD and the design, the domain advisors (at most one is consulted)."""
    artifact_to_agent = {
        "prd": "product_manager",
        "design": "architect",
        "tasks": "project_manager",
    }
    target = next((agent for artifact, agent in artifact_to_agent.items() if artifact not in artifacts), None)
    if target is None:
        return {"FINISH": []}
    if last_result and last_result.get("agent") == target and last_result.get("status") != "done":
        return {"FINISH": []}
    targets = [target]
    advised = "domain_notes" in artifacts or (last_result or {}).get("agent") in ADVISORS
    if target == "architect" and not advised:
        targets += ADVISORS
    registry = load_registry()
    return {name: [read for read in registry.get(name).reads if read != "handoff"] for name in targets}


def describe_candidates(targets: dict[str, list[str]]) -> str:
    """The agents the Tech Lead may route to now, with the one-line descriptions from agents.yaml."""
    registry = load_registry()
    return "\n".join(
        f"- {name}: {registry.get(name).description}" for name in targets if name != "FINISH"
    ) or "- FINISH: planning is complete or cannot continue"


def planning_terminal(state: TeamState, artifacts: dict[str, str]) -> tuple[str, str] | None:
    """Return a terminal planning status when the last worker completed or could not proceed."""
    result = state.get("last_result") or {}
    if result.get("agent") in PLANNING_AGENTS and result.get("status") in {"blocked", "failed"}:
        return "partial", f"{result['agent']} {result['status']}: {result.get('summary', 'planning stopped')}"
    if (
        "tasks" in artifacts
        and state["task_board"]
        and result.get("agent") == "project_manager"
        and result.get("status") == "done"
    ):
        return "done", f"Planning complete: {len(state['task_board'])} tasks planned"
    return None


def new_run_id() -> str:
    return f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"


def workspace_for(run_id: str) -> Workspace:
    return Workspace(WORKSPACE_ROOT / run_id)


def events_for(run_id: str) -> EventLog:
    return EventLog(RUNS_ROOT / run_id / "events.jsonl")


def _handoff(state: TeamState, sender: str, to: str, objective: str) -> None:
    events_for(state["run_id"]).emit("handoff", **{"from": sender}, to=to, objective=objective)


def _stop(state: TeamState, sender: str, reason: str, **update) -> Command:
    """End the run as partial, saying why."""
    _handoff(state, sender, "finish", reason)
    return Command(goto="finish", update={**update, "status": "partial", "reason": reason})


def _over_budget(state: TeamState) -> Command | None:
    if state["activations"] < MAX_ACTIVATIONS:
        return None
    reason = f"maximum of {MAX_ACTIVATIONS} agent activations reached"
    return Command(goto="finish", update={"status": "partial", "reason": reason})


def agent_node(name: str):
    """Build a worker node or the Tech Lead node that dynamically routes by Command."""
    registry = load_registry()
    spec = registry.get(name)
    run_agent = None if name == "tech_lead" else build_agent(spec, registry.shared_rules)

    def node(state: TeamState) -> dict | Command:
        if state["activations"] >= MAX_ACTIVATIONS:
            return Command(
                goto="finish",
                update={"status": "partial", "reason": f"maximum of {MAX_ACTIVATIONS} agent activations reached"},
            )
        ws = workspace_for(state["run_id"])
        current_agent = run_agent
        extra = None
        if name == "tech_lead":
            terminal = planning_terminal(state, ws.artifacts())
            if terminal:
                status, reason = terminal
                log = events_for(state["run_id"])
                log.emit("activate", agent="tech_lead", objective=reason, reads=list(spec.reads))
                target = "approval" if status == "done" else "finish"
                log.emit("handoff", **{"from": "tech_lead"}, to=target, objective=reason)
                log.emit("result", agent="tech_lead", status="done", summary=reason)
                if status == "done":
                    log.emit("approval", status="requested", task_count=len(state["task_board"]), reason=reason)
                    return Command(
                        goto="approval",
                        update={
                            **sync_state(ws),
                            "last_result": {"agent": "tech_lead", "status": "done", "summary": reason},
                            "activations": 1,
                            "messages": [AIMessage(content=f"awaiting approval: {reason}", name="tech_lead")],
                            "handoff": None,
                            "status": "awaiting_approval",
                            "plan_approved": False,
                            "reason": "Plan is ready for human approval.",
                        },
                    )
                return Command(
                    goto="finish",
                    update={
                        **sync_state(ws),
                        "last_result": {"agent": "tech_lead", "status": "done", "summary": reason},
                        "activations": 1,
                        "messages": [AIMessage(content=f"done: {reason}", name="tech_lead")],
                        "handoff": None,
                        **({"status": "partial", "reason": reason} if status == "partial" else {}),
                    },
                )
            targets = next_planning_targets(ws.artifacts(), state.get("last_result"))
            current_agent = build_agent(spec, registry.shared_rules, handoff_targets=targets)
            extra = {"candidates": describe_candidates(targets)}
        elif state.get("handoff"):
            extra = {"handoff": json.dumps(state["handoff"], indent=2)}
        objective = (state.get("handoff") or {}).get("objective")
        out = current_agent(
            load_inputs(spec.reads, state, ws, extra=extra),
            ws,
            events_for(state["run_id"]),
            objective=objective,
        )
        result = out["result"].model_dump()
        update = {
            **sync_state(ws),
            "last_result": {"agent": name, **result},
            "activations": 1,
            "messages": [AIMessage(content=f"{result['status']}: {result['summary']}", name=name)],
        }
        if name == "tech_lead":
            decision = out["handoff"]
            if not decision:
                previous = state.get("last_result") or {}
                reason = "Tech Lead returned without an accepted handoff."
                if previous.get("status") in {"blocked", "failed"}:
                    reason = (
                        f"{previous.get('agent', 'An agent')} {previous['status']}: "
                        f"{previous.get('summary', 'planning could not continue')}"
                    )
                events_for(state["run_id"]).emit(
                    "handoff",
                    **{"from": "tech_lead"},
                    to="finish",
                    objective=f"Stop planning: {reason}",
                )
                return Command(
                    goto="finish",
                    update={
                        **update,
                        "status": "partial",
                        "reason": reason,
                        "handoff": None,
                    },
                )
            if decision["target"] == "FINISH":
                previous = state.get("last_result") or {}
                if previous.get("status") in {"blocked", "failed"}:
                    update.update(
                        status="partial",
                        reason=(
                            f"{previous.get('agent', 'An agent')} {previous['status']}: "
                            f"{previous.get('summary', 'planning could not continue')}"
                        ),
                    )
                elif "tasks" not in ws.artifacts():
                    update.update(
                        status="partial",
                        reason="Tech Lead ended planning before tasks.json was produced.",
                    )
                return Command(goto="finish", update={**update, "handoff": None})
            return Command(goto=decision["target"], update={**update, "handoff": decision})
        return {**update, "handoff": None}

    node.__name__ = name
    return node


def approval_gate(state: TeamState) -> dict | Command:
    """Pause after planning and accept an approval, rejection, or edited task board."""
    ws = workspace_for(state["run_id"])
    current_board = sync_state(ws).get("task_board", state["task_board"])
    response = interrupt(
        {
            "type": "plan_approval",
            "run_id": state["run_id"],
            "request": state["request"],
            "task_board": current_board,
            "artifact_path": str(ws.root / ".devteam" / "tasks.json"),
            "actions": ["approve", "reject"],
        }
    )
    if not isinstance(response, dict) or response.get("action") not in {"approve", "reject"}:
        raise ValueError("approval response must be an object with action 'approve' or 'reject'")

    log = events_for(state["run_id"])
    if response["action"] == "reject":
        reason = "Plan rejected by human approval."
        log.emit("approval", status="rejected", task_count=len(current_board), reason=reason)
        return Command(
            goto="finish",
            update={
                "status": "partial",
                "plan_approved": False,
                "reason": reason,
                "last_result": {"agent": "human_approval", "status": "rejected", "summary": reason},
            },
        )

    board = validate_task_board(response.get("task_board", current_board))
    ws.write_artifact("tasks.json", json.dumps(board, indent=2, ensure_ascii=False))
    old_ids = [task["id"] for task in state["task_board"]]
    replacement = [{"id": task_id, "_delete": True} for task_id in old_ids] + board
    reason = f"Plan approved with {len(board)} tasks."
    log.emit("approval", status="approved", task_count=len(board), reason=reason)
    return Command(
        goto="select_task",
        update={
            **sync_state(ws),
            "task_board": replacement,
            "status": "running",
            "plan_approved": True,
            "reason": reason,
            "last_result": {"agent": "human_approval", "status": "approved", "summary": reason},
        },
    )


def _task_for_state(state: TeamState) -> dict | None:
    return next(
        (task for task in state["task_board"] if task.get("id") == state.get("current_task")),
        None,
    )


def select_task(state: TeamState) -> Command:
    """Select the first dependency-ready task or finish the approved implementation run."""
    tasks = state["task_board"]
    if not state.get("plan_approved"):
        reason = "Implementation cannot start before the human approves the plan."
        return Command(goto="finish", update={"status": "partial", "reason": reason})

    done_ids = {task["id"] for task in tasks if task.get("status") == "done"}
    selected = next(
        (
            task
            for task in tasks
            if task.get("status", "todo") == "todo"
            and set(task.get("depends_on", [])) <= done_ids
        ),
        None,
    )
    if selected is None:
        if tasks and all(task.get("status") == "done" for task in tasks):
            reason = f"All {len(tasks)} approved tasks passed their quality checks."
            _handoff(state, "tech_lead", "qa_runner", "Run the whole test suite and lint together")
            return Command(goto="full_checks", update={"status": "running", "reason": reason})
        failed = [task["id"] for task in tasks if task.get("status") == "failed"]
        reason = (
            f"Implementation stopped because tasks failed: {', '.join(failed)}."
            if failed
            else "Implementation stopped because no unfinished task has satisfied dependencies."
        )
        return Command(goto="finish", update={"status": "partial", "reason": reason})

    stack = selected.get("stack") or (stack_profile() or {}).get("name")
    profile = stack_profile(stack)
    if not profile or profile.get("language") != "python":
        reason = f"Step 16 supports Python tasks only; {selected['id']} uses {stack or 'an unknown stack'}."
        failed = {"id": selected["id"], "status": "failed"}
        return Command(goto="finish", update={"task_board": [failed], "status": "partial", "reason": reason})

    is_fix = selected.get("kind") == "fix"
    test_file = selected["test_file"] if is_fix else task_test_path(selected["id"])
    update_task = {
        **selected,
        "stack": stack,
        "test_file": test_file,
        "fix_loops": int(selected.get("fix_loops", 0)),
        "status": "in_progress",
    }
    # A fix has its tests already: it starts at the owner, with the problems as its diagnosis.
    first = owner_of(selected) if is_fix else "test_engineer"
    objective = (
        f"{selected['title']} ({selected['id']})"
        if is_fix
        else f"Write task-scoped pytest coverage for {selected['id']}: {selected['title']}"
    )
    _handoff(state, "tech_lead", first, objective)
    return Command(
        goto=first,
        update={
            "task_board": [update_task],
            "current_task": selected["id"],
            "diagnosis": selected.get("diagnosis", ""),
            "status": "running",
            "reason": objective,
        },
    )


def _after_task_agent(name: str, task: dict, data: dict | None) -> tuple[str, str, dict]:
    """Where a task goes after `name` finished its part: (next node, objective, task changes)."""
    task_id, owner = task["id"], owner_of(task)
    if name == "test_engineer" and (task.get("fixing_test") or owner == "test_engineer"):
        return "qa_runner", f"Check {task_id} again with the corrected tests", {"fixing_test": False}
    if name == "test_engineer":
        return owner, f"Implement {task_id} using the approved design and tests", {}
    if name == "debugger":
        if (data or {}).get("blame") == "test" and not task.get("test_fix_used"):
            changes = {"test_fix_used": True, "fixing_test": True}
            return "test_engineer", f"Correct the test the debugger found wrong in {task_id}", changes
        return owner, f"Apply the diagnosis and fix {task_id}", {}
    return "qa_runner", f"Run the task quality loop for {task_id}", {}


def task_agent_node(name: str):
    """Build the node for an agent that works on the current task: test_engineer, debugger or a builder."""
    registry = load_registry()
    spec = registry.get(name)

    def node(state: TeamState) -> dict | Command:
        if state["activations"] >= MAX_ACTIVATIONS:
            return Command(
                goto="finish",
                update={"status": "partial", "reason": f"maximum of {MAX_ACTIVATIONS} agent activations reached"},
            )
        task = _task_for_state(state)
        if not task:
            reason = f"{name} was activated without a current task."
            return Command(goto="finish", update={"status": "partial", "reason": reason})

        ws = workspace_for(state["run_id"])
        # Here rather than in select_task: a resumed run can restart at any task agent, and
        # backend_dev's run_tests tool installs dependencies before qa_runner does.
        ensure_requirements(ws, stack_profile(task.get("stack")) or {})
        agent = build_agent(
            spec, registry.shared_rules, task_id=task["id"], stack=task.get("stack"), test_target=task.get("test_file")
        )
        objective = f"{name} for {task['id']}: {task['title']}"
        output = agent(
            load_inputs(spec.reads, state, ws),
            ws,
            events_for(state["run_id"]),
            objective=objective,
        )
        result = output["result"]
        summary = result.summary
        update = {
            "last_result": {"agent": name, **result.model_dump(), "raw": output.get("raw", "")},
            "activations": 1,
            "messages": [AIMessage(content=f"{result.status}: {summary}", name=name)],
        }
        if name == "debugger":
            data = output.get("data")
            update["diagnosis"] = json.dumps(data, indent=2) if data else output.get("raw", "")
        if result.status == "blocked" and state.get("blocked_cycles", 0) < MAX_BLOCKED_CYCLES:
            events_for(state["run_id"]).emit(
                "handoff", **{"from": name}, to="tech_lead", objective=f"Answer questions about {task['id']}: {summary}"
            )
            return Command(goto="answer_questions", update=update)
        if result.status != "done":
            reason = f"{name} {result.status} on {task['id']}: {summary}"
            events_for(state["run_id"]).emit(
                "handoff", **{"from": name}, to="finish", objective=f"Stop implementation: {reason}"
            )
            update.update(status="partial", reason=reason, task_board=[{"id": task["id"], "status": "failed"}])
            return Command(goto="finish", update=update)

        next_node, handoff_objective, changes = _after_task_agent(name, task, output.get("data"))
        if changes:
            update["task_board"] = [{"id": task["id"], **changes}]
        events_for(state["run_id"]).emit(
            "handoff",
            **{"from": name},
            to=next_node,
            objective=handoff_objective,
        )
        return Command(goto=next_node, update=update)

    node.__name__ = name
    return node


def answer_questions(state: TeamState) -> Command:
    """The Tech Lead answers a blocked agent from the PRD and design, and the agent tries again."""
    if state["activations"] >= MAX_ACTIVATIONS:
        reason = f"maximum of {MAX_ACTIVATIONS} agent activations reached"
        return Command(goto="finish", update={"status": "partial", "reason": reason})
    task = _task_for_state(state)
    blocked = state["last_result"]
    questions = blocked.get("questions") or [blocked.get("summary", "")]
    registry = load_registry()
    # Same agent and prompt, but it answers in text here, so it gets no handoff tool.
    spec = registry.get("tech_lead").model_copy(
        update={"tools": [], "reads": ["questions", "request", "prd", "design", "task"]}
    )
    ws = workspace_for(state["run_id"])
    log = events_for(state["run_id"])
    asked = "\n".join(f"- {question}" for question in questions)
    output = build_agent(spec, registry.shared_rules)(
        load_inputs(spec.reads, state, ws, extra={"questions": f"{blocked['agent']} is blocked:\n{asked}"}),
        ws,
        log,
        objective=f"Answer {blocked['agent']}'s questions about {task['id']}",
    )
    result = output["result"]
    update = {
        "activations": 1,
        "blocked_cycles": state.get("blocked_cycles", 0) + 1,
        "messages": [AIMessage(content=f"{result.status}: {result.summary}", name="tech_lead")],
    }
    if result.status != "done":
        reason = f"{blocked['agent']} blocked on {task['id']} and the Tech Lead could not answer: {result.summary}"
        log.emit("handoff", **{"from": "tech_lead"}, to="finish", objective=reason)
        update.update(status="partial", reason=reason, task_board=[{"id": task["id"], "status": "failed"}])
        return Command(goto="finish", update=update)
    answers = [*task.get("answers", []), f"Q: {'; '.join(questions)}\nA: {result.summary}"]
    update["task_board"] = [{"id": task["id"], "answers": answers}]
    log.emit(
        "handoff", **{"from": "tech_lead"}, to=blocked["agent"], objective=f"Continue {task['id']}: {result.summary}"
    )
    return Command(goto=blocked["agent"], update=update)


def qa_runner_node(state: TeamState) -> Command:
    """Run one task's tests and lint, then advance or request a bounded fix cycle."""
    if state["activations"] >= MAX_ACTIVATIONS:
        return Command(
            goto="finish",
            update={"status": "partial", "reason": f"maximum of {MAX_ACTIVATIONS} agent activations reached"},
        )
    task = _task_for_state(state)
    if not task:
        reason = "qa_runner was activated without a current task."
        return Command(goto="finish", update={"status": "partial", "reason": reason})

    ws = workspace_for(state["run_id"])
    report = run_task_checks(ws, task["id"], task.get("test_file"))
    ws.write_artifact("test_report.json", json.dumps(report, indent=2, ensure_ascii=False))
    log = events_for(state["run_id"])
    log.emit("artifact_written", agent="qa_runner", name="test_report.json")
    log.emit(
        "tests",
        agent="qa_runner",
        passed=report["passed"],
        failed=report["failed"],
        lint_issues=report["lint_issues"],
        task=task["id"],
    )
    checks_passed = report["tests_clean"] and report["lint_clean"]
    summary = (
        f"{task['id']} quality checks passed ({report['passed']} tests)."
        if checks_passed
        else f"{task['id']} quality checks failed ({report['failed']} test failures, {report['lint_issues']} lint issues)."
    )
    update: dict = {
        "last_result": {
            "agent": "qa_runner",
            "status": "done" if checks_passed else "failed",
            "summary": summary,
            "report": report,
        },
        "activations": 1,
        "messages": [AIMessage(content=summary, name="qa_runner")],
    }
    if checks_passed:
        log.emit("result", agent="qa_runner", status="done", summary=summary, task=task["id"])
        log.emit(
            "handoff",
            **{"from": "qa_runner"},
            to="tech_lead",
            objective=f"{task['id']} passed; select the next dependency-ready task",
        )
        update.update(
            task_board=[{"id": task["id"], "status": "done"}],
            current_task=None,
            diagnosis="",
            reason=summary,
        )
        return Command(goto="select_task", update=update)

    fix_loops = int(task.get("fix_loops", 0))
    if fix_loops >= MAX_FIX_LOOPS:
        reason = f"{task['id']} still fails after {MAX_FIX_LOOPS} debugger fix loops."
        log.emit("result", agent="qa_runner", status="failed", summary=reason, task=task["id"])
        log.emit("handoff", **{"from": "qa_runner"}, to="finish", objective=reason)
        update.update(
            task_board=[{"id": task["id"], "status": "failed", "fix_loops": fix_loops}],
            status="partial",
            reason=reason,
        )
        return Command(goto="finish", update=update)

    objective = f"Diagnose the failing tests or lint for {task['id']} and identify the code owner"
    log.emit("result", agent="qa_runner", status="failed", summary=summary, task=task["id"])
    log.emit("handoff", **{"from": "qa_runner"}, to="debugger", objective=objective)
    update.update(
        task_board=[{"id": task["id"], "fix_loops": fix_loops + 1}],
        diagnosis="",
        reason=summary,
    )
    return Command(goto="debugger", update=update)


def full_checks(state: TeamState) -> Command:
    """Run the whole suite and lint. Tasks that pass alone can still break each other."""
    if stop := _over_budget(state):
        return stop
    ws, log = workspace_for(state["run_id"]), events_for(state["run_id"])
    report = run_task_checks(ws, "all", FULL_SUITE)
    ws.write_artifact("test_report.json", json.dumps(report, indent=2, ensure_ascii=False))
    log.emit("artifact_written", agent="qa_runner", name="test_report.json")
    log.emit("tests", agent="qa_runner", **{key: report[key] for key in ("passed", "failed", "lint_issues")})
    clean = report["tests_clean"] and report["lint_clean"]
    counts = f"{report['passed']} passed, {report['failed']} failed, {report['lint_issues']} lint issues"
    summary = f"Whole project: {counts}."
    log.emit("result", agent="qa_runner", status="done" if clean else "failed", summary=summary)
    update = {
        "activations": 1,
        "last_result": {"agent": "qa_runner", "status": "done" if clean else "failed", "summary": summary},
        "messages": [AIMessage(content=summary, name="qa_runner")],
        "reason": summary,
    }
    if clean:
        _handoff(state, "qa_runner", "code_reviewer", "Review the finished project")
        return Command(goto="code_reviewer", update=update)
    fixes = sum(task["id"].startswith("FIX") for task in state["task_board"])
    if fixes >= MAX_REGRESSION_FIXES:
        return _stop(state, "qa_runner", f"The whole suite still fails after {fixes} fixes: {counts}.", **update)
    last = state["task_board"][-1]  # the task built last is the likeliest to have broken the others
    files = list(dict.fromkeys(path for task in state["task_board"] for path in task.get("files", [])))
    repair = fix_task(
        f"FIX{fixes + 1}", owner_of(last), "Make the whole test suite pass", files, report["output"], last.get("stack")
    )
    return Command(goto="select_task", update={**update, "task_board": [repair]})


def reviewer_node(name: str, next_node: str):
    """Build the node for a reviewer. Its verdict is stored; review_gate decides what happens."""
    registry = load_registry()
    spec = registry.get(name)
    artifact = REVIEWERS[name][0]

    def node(state: TeamState) -> Command:
        if stop := _over_budget(state):
            return stop
        ws, log = workspace_for(state["run_id"]), events_for(state["run_id"])
        reviewed = load_reviewed(RUNS_ROOT / state["run_id"] / "reviewed.json")
        extra = {"diff": render_diff(project_files(ws), reviewed)}
        if "scan_report" in spec.reads:
            extra["scan_report"] = scan_security(ws)
        stack = next((task.get("stack") for task in state["task_board"] if task.get("stack")), None)
        output = build_agent(spec, registry.shared_rules, stack=stack)(
            load_inputs(spec.reads, state, ws, extra=extra), ws, log, objective=spec.description
        )
        result, data = output["result"], output.get("data")
        update = {
            "activations": 1,
            "last_result": {"agent": name, **result.model_dump()},
            "messages": [AIMessage(content=f"{result.status}: {result.summary}", name=name)],
        }
        if not data:  # without a verdict nothing was reviewed: never treat that as approval
            return _stop(state, name, f"{name} gave no verdict: {result.summary}", **update)
        ws.write_artifact(artifact, json.dumps(data, indent=2, ensure_ascii=False))
        log.emit("artifact_written", agent=name, name=artifact)
        _handoff(state, name, "tech_lead" if next_node == "review_gate" else next_node, f"Verdict: {data['verdict']}")
        return Command(goto=next_node, update={**update, "artifacts": ws.artifacts(), "reviews": {name: data}})

    node.__name__ = name
    return node


def review_gate(state: TeamState) -> Command:
    """Accept the project, send blocking findings to their owners, or stop at the round limit."""
    round_number = state["review_rounds"] + 1
    findings = blocking_findings(state["reviews"])
    if not findings:
        reason = f"All {len(state['task_board'])} tasks passed their checks and review round {round_number}."
        return Command(goto="finish", update={"review_rounds": round_number, "status": "done", "reason": reason})
    if round_number >= MAX_REVIEW_ROUNDS:
        reason = f"Review still finds problems after {round_number} rounds: {describe_findings(findings)}"
        return _stop(state, "tech_lead", reason, review_rounds=round_number)
    save_reviewed(RUNS_ROOT / state["run_id"] / "reviewed.json", project_files(workspace_for(state["run_id"])))
    return Command(
        goto="select_task",
        update={
            "review_rounds": round_number,
            "task_board": fix_tasks(findings, state["task_board"], round_number),
            "reason": f"Review round {round_number} found {len(findings)} problems to fix.",
        },
    )


def finish(state: TeamState) -> dict:
    if state["status"] == "partial":
        status = "partial"
        reason = state["reason"] or "run ended before planning was complete"
    elif state.get("plan_approved"):
        all_done = bool(state["task_board"]) and all(task.get("status") == "done" for task in state["task_board"])
        status = "done" if all_done else "partial"
        reason = state["reason"] or (
            f"All {len(state['task_board'])} approved tasks passed their quality checks."
            if all_done
            else "Implementation ended before every approved task passed its quality checks."
        )
    else:
        status = "done" if state["task_board"] else "partial"
        reason = f"{len(state['task_board'])} tasks planned" if state["task_board"] else "no task board produced"
    events_for(state["run_id"]).emit("finish", status=status, reason=reason)
    print(f"[finish] status={status} reason={reason}")
    return {"status": status, "reason": reason}


def build_pipeline(checkpointer=None):
    builder = StateGraph(TeamState)
    builder.add_node("tech_lead", agent_node("tech_lead"))
    for name in [*PLANNING_AGENTS, *ADVISORS]:
        builder.add_node(name, agent_node(name))
        builder.add_edge(name, "tech_lead")
    builder.add_node("approval", approval_gate)
    builder.add_node("select_task", select_task)
    for name in ["test_engineer", "debugger", *BUILDERS]:
        builder.add_node(name, task_agent_node(name))
    builder.add_node("answer_questions", answer_questions)
    builder.add_node("qa_runner", qa_runner_node)
    builder.add_node("full_checks", full_checks)
    builder.add_node("code_reviewer", reviewer_node("code_reviewer", "security_reviewer"))
    builder.add_node("security_reviewer", reviewer_node("security_reviewer", "review_gate"))
    builder.add_node("review_gate", review_gate)
    builder.add_node("finish", finish)
    builder.add_edge(START, "tech_lead")
    builder.add_edge("finish", END)
    return builder.compile(checkpointer=checkpointer)


def open_checkpointer() -> SqliteSaver:
    CHECKPOINT_DB.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(CHECKPOINT_DB, check_same_thread=False))


def run_config(run_id: str) -> dict:
    return {"configurable": {"thread_id": run_id}, "recursion_limit": RECURSION_LIMIT}


def start(request: str, run_id: str | None = None) -> dict:
    run_id = run_id or new_run_id()
    print(f"[run] id={run_id} workspace={WORKSPACE_ROOT / run_id}")
    graph = build_pipeline(open_checkpointer())
    return graph.invoke(initial_team_state(request, run_id), run_config(run_id))


def resume(run_id: str) -> dict:
    """Continue a run from its last checkpoint (the node that was running when it died reruns)."""
    graph = build_pipeline(open_checkpointer())
    config = run_config(run_id)
    snapshot = graph.get_state(config)
    if not snapshot.values:
        raise SystemExit(f"no checkpoint for run {run_id!r}")
    if not snapshot.next:
        print(f"[resume] run {run_id} already finished (status={snapshot.values['status']})")
        return snapshot.values
    if snapshot.values.get("status") == "awaiting_approval":
        print(f"[resume] run {run_id} is waiting for a plan decision; use --approve-plan or --reject-plan")
        return snapshot.values
    print(f"[resume] run {run_id}: continuing at {list(snapshot.next)}")
    return graph.invoke(None, config)


def plan_response_command(run_id: str, action: str, task_board: list[dict] | None = None):
    """Build the checkpoint resume command for an approval decision."""
    graph = build_pipeline(open_checkpointer())
    config = run_config(run_id)
    snapshot = graph.get_state(config)
    if not snapshot.values:
        raise SystemExit(f"no checkpoint for run {run_id!r}")
    if snapshot.values.get("status") != "awaiting_approval" or "approval" not in snapshot.next:
        raise SystemExit(f"run {run_id!r} is not waiting for plan approval")

    decision = {"action": action}
    if action == "approve":
        if task_board is not None:
            decision["task_board"] = task_board
        else:
            raw = workspace_for(run_id).read_artifact("tasks.json")
            try:
                decision["task_board"] = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"tasks.json is invalid JSON at line {exc.lineno}, column {exc.colno}") from exc
    return graph, config, Command(resume=decision)


def respond_to_plan(run_id: str, action: str) -> dict:
    """Resume a paused approval interrupt with the current (possibly edited) task board."""
    graph, config, command = plan_response_command(run_id, action)
    return graph.invoke(command, config)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run (or resume) the v2 planning pipeline.")
    parser.add_argument("request", nargs="?", help="what to build")
    parser.add_argument("--run-id", help="id for a new run (default: timestamp)")
    decision = parser.add_mutually_exclusive_group()
    decision.add_argument("--resume", metavar="RUN_ID", help="continue a killed or crashed run")
    decision.add_argument("--approve-plan", metavar="RUN_ID", help="approve the saved task board and continue")
    decision.add_argument("--reject-plan", metavar="RUN_ID", help="reject the saved task board and stop")
    args = parser.parse_args()
    action_run = args.resume or args.approve_plan or args.reject_plan
    if action_run and (args.request or args.run_id):
        parser.error("a resume or plan decision cannot be combined with a new request")
    if args.approve_plan:
        state = respond_to_plan(args.approve_plan, "approve")
    elif args.reject_plan:
        state = respond_to_plan(args.reject_plan, "reject")
    elif args.resume:
        state = resume(args.resume)
    elif args.request:
        state = start(args.request, args.run_id)
    else:
        parser.error("give a request or --resume RUN_ID")
    print(f"[run] status={state['status']} activations={state['activations']} "
          f"artifacts={sorted(state['artifacts'])} tasks={len(state['task_board'])}")
    if state["status"] == "awaiting_approval":
        task_path = WORKSPACE_ROOT / state["run_id"] / ".devteam" / "tasks.json"
        print(f"Review or edit {task_path}, then approve with --approve-plan {state['run_id']}.")
        print(f"Reject this plan with --reject-plan {state['run_id']}.")
        return 0
    return 0 if state["status"] == "done" else 1


if __name__ == "__main__":
    sys.exit(main())

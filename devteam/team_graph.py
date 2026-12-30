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
from collections.abc import Collection
from datetime import datetime

from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt

from devteam.artifacts import load_inputs, stack_profile, sync_state
from devteam.builder import build_agent
from devteam.claims import TaskGuard, claim, release
from devteam.config import (
    CHECKPOINT_DB,
    MAX_ACTIVATIONS,
    MAX_BLOCKED_CYCLES,
    MAX_FIX_LOOPS,
    MAX_OPS_ATTEMPTS,
    MAX_PARALLEL_BUILDERS,
    MAX_REGRESSION_FIXES,
    MAX_REVIEW_ROUNDS,
    MAX_TASK_ACTIVATIONS,
    MIN_TASK_ACTIVATIONS,
    RECURSION_LIMIT,
    RUNS_ROOT,
    WORKSPACE_ROOT,
)
from devteam.events import EventLog
from devteam.ops import (
    check_clean_install,
    ops_guard,
    pin_requirements,
    smoke_in_project,
    stacks_used,
)
from devteam.qa import (
    ensure_project_files,
    report_artifact,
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
    has_ui,
    load_reviewed,
    project_files,
    render_diff,
    save_reviewed,
)
from devteam.tasks import ADVISORS, BUILDERS, DESIGNERS, owner_of, validate_task_board
from devteam.team_state import TeamState, initial_team_state, merge_tasks
from devteam.toolbox import Workspace

PLANNING_AGENTS = ["product_manager", "architect", "project_manager"]


def next_planning_targets(
    artifacts: dict[str, str], last_result: dict | None = None, consulted: Collection[str] = ()
) -> dict[str, list[str]]:
    """Return the roles that may work next: the owner of the next missing planning artifact, plus the
    optional roles for this moment: between the PRD and the design the domain advisors (at most one is
    consulted), and between the design and the plan the designers (each at most once)."""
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
    if target == "project_manager":
        targets += [name for name, document in DESIGNERS.items() if document not in artifacts and name not in consulted]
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


def _handoff(state: TeamState, sender: str, to: str, objective: str, task: str | None = None) -> None:
    events_for(state["run_id"]).emit("handoff", **{"from": sender}, to=to, objective=objective, task=task)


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
            consulted = {message.name for message in state["messages"]}
            targets = next_planning_targets(ws.artifacts(), state.get("last_result"), consulted)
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


# ── one branch per task ─────────────────────────────────────────────────────
# select_task starts up to MAX_PARALLEL_BUILDERS tasks with Send. Each branch works on its own copy of
# the state, and everything that belongs to one task is stored on that task, so branches can't
# overwrite each other. A branch always ends in select_task, the only place that starts tasks or
# ends the build.


def _branch(state: TeamState, task_id: str, update: dict) -> dict:
    """The copy of the state that a task's next node receives."""
    return {
        **state,
        "current_task": task_id,
        "task_board": merge_tasks(state["task_board"], update.get("task_board")),
        "activations": state["activations"] + update.get("activations", 0),
    }


def _budget_left(state: TeamState, task: dict) -> int:
    return task.get("budget_left", MAX_ACTIVATIONS - state["activations"])


def _continue(state: TeamState, task: dict, node: str, update: dict, **changes) -> Command:
    """Send a task to its next node within its own branch."""
    changes = {"budget_left": _budget_left(state, task) - 1, **changes}
    update = {**update, "task_board": [{"id": task["id"], **changes}]}
    return Command(goto=Send(node, _branch(state, task["id"], update)), update=update)


def _end_branch(state: TeamState, task: dict, update: dict, **changes) -> Command:
    """Finish a task's branch: free its files and unused budget, then let select_task decide."""
    release(workspace_for(state["run_id"]).root, task["id"])
    return Command(
        goto="select_task", update={**update, "task_board": [{"id": task["id"], "budget_left": 0, **changes}]}
    )


def _fail_task(state: TeamState, task: dict, sender: str, reason: str, update: dict, **changes) -> Command:
    _handoff(state, sender, "tech_lead", f"{task['id']} failed: {reason}", task["id"])
    return _end_branch(state, task, update, status="failed", failure=reason, **changes)


def _tasks_to_start(state: TeamState, active: list[dict]) -> list[dict]:
    """Ready tasks that can run now: a free slot, no shared files, and enough activations reserved."""
    tasks = state["task_board"]
    done = {task["id"] for task in tasks if task.get("status") == "done"}
    ready = [t for t in tasks if t.get("status", "todo") == "todo" and set(t.get("depends_on", [])) <= done]
    available = MAX_ACTIVATIONS - state["activations"] - sum(_budget_left(state, task) for task in active)
    busy = {path for task in active for path in task.get("files", [])}
    chosen: list[dict] = []
    for task in ready:
        # A fix must pass the whole suite, and a task without a file list could touch anything.
        alone = task.get("kind") == "fix" or not task.get("files")
        running = len(active) + len(chosen)
        budget = min(MAX_TASK_ACTIVATIONS, available)
        if running >= MAX_PARALLEL_BUILDERS or budget < MIN_TASK_ACTIVATIONS:
            break
        if (alone and running) or busy & set(task.get("files", [])):
            continue
        chosen.append({**task, "budget_left": budget})
        if alone:
            break
        available -= budget
        busy |= set(task["files"])
    return chosen


def select_task(state: TeamState) -> dict | Command:
    """Start every task that can run now; when none is left, move on to the whole-project checks."""
    tasks = state["task_board"]
    if not state.get("plan_approved"):
        reason = "Implementation cannot start before the human approves the plan."
        return Command(goto="finish", update={"status": "partial", "reason": reason})

    active = [task for task in tasks if task.get("status") == "in_progress"]
    failed = [task for task in tasks if task.get("status") == "failed"]
    alone = any(task.get("kind") == "fix" or not task.get("files") for task in active)
    starting = [] if failed or alone else _tasks_to_start(state, active)
    if starting:
        return _start_tasks(state, starting)
    if active:
        return {}  # the running branches come back here when they end
    if failed:
        reason = "; ".join(f"{task['id']}: {task.get('failure', 'failed')}" for task in failed)
        return _stop(state, "tech_lead", f"Implementation stopped because tasks failed. {reason}")
    if tasks and all(task.get("status") == "done" for task in tasks):
        reason = f"All {len(tasks)} approved tasks passed their quality checks."
        _handoff(state, "tech_lead", "qa_runner", "Run the whole test suite and lint together")
        return Command(goto="full_checks", update={"status": "running", "reason": reason})
    if MAX_ACTIVATIONS - state["activations"] < MIN_TASK_ACTIVATIONS:
        return _stop(state, "tech_lead", f"maximum of {MAX_ACTIVATIONS} agent activations reached")
    return _stop(state, "tech_lead", "Implementation stopped because no unfinished task has satisfied dependencies.")


def _start_tasks(state: TeamState, starting: list[dict]) -> Command:
    """Open one branch per task."""
    updates, first_nodes = [], {}
    for task in starting:
        stack = task.get("stack") or (stack_profile() or {}).get("name")
        profile = stack_profile(stack)
        if not profile or profile.get("language") != "python":
            failure = f"only Python stacks can be built without Docker; it uses {stack!r}"
            updates.append({"id": task["id"], "status": "failed", "budget_left": 0, "failure": failure})
            continue
        is_fix = task.get("kind") == "fix"
        test_file = task["test_file"] if is_fix else task_test_path(task["id"])
        updates.append(
            {
                "id": task["id"],
                "stack": stack,
                "test_file": test_file,
                "fix_loops": int(task.get("fix_loops", 0)),
                "budget_left": task["budget_left"],
                "status": "in_progress",
            }
        )
        # A fix has its tests already: it starts at the owner, with the problems as its diagnosis.
        first_nodes[task["id"]] = owner_of(task) if is_fix else "test_engineer"
        objective = (
            f"{task['title']} ({task['id']})"
            if is_fix
            else f"Write task-scoped pytest coverage for {task['id']}: {task['title']}"
        )
        _handoff(state, "tech_lead", first_nodes[task["id"]], objective, task["id"])
        claim(workspace_for(state["run_id"]).root, task["id"], [*task.get("files", []), test_file])
    update = {"task_board": updates, "status": "running", "reason": f"Building {', '.join(first_nodes) or 'nothing'}"}
    branches = [Send(node, _branch(state, task_id, update)) for task_id, node in first_nodes.items()]
    return Command(goto=branches or "select_task", update=update)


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


def _expected_files(name: str, task: dict) -> list[str]:
    """The files that must exist when `name` is done with this task."""
    if name == "test_engineer":
        return [task["test_file"]] if task.get("test_file") else []
    if name in BUILDERS:  # tests in the file list are the test engineer's work
        return [path for path in task.get("files", []) if not path.startswith("tests/")]
    return []


def task_agent_node(name: str):
    """Build the node for an agent that works on the current task: test_engineer, debugger or a builder."""
    registry = load_registry()
    spec = registry.get(name)

    def node(state: TeamState) -> Command:
        task = _task_for_state(state)
        if not task:
            return _stop(state, name, f"{name} was activated without a current task.")
        if _budget_left(state, task) <= 0:
            return _fail_task(state, task, name, "it used all the agent activations reserved for it", {})

        project = workspace_for(state["run_id"])
        # Here rather than in select_task: a resumed run can restart at any task agent, and
        # a builder's run_tests tool installs dependencies before qa_runner does.
        ensure_project_files(project, stack_profile(task.get("stack")) or {})
        root = project.root
        claim(root, task["id"], [*task.get("files", []), task.get("test_file") or task_test_path(task["id"])])
        ws = Workspace(root, guard=TaskGuard(root, task, name))
        agent = build_agent(
            spec,
            registry.shared_rules,
            task_id=task["id"],
            stack=task.get("stack"),
            test_target=task.get("test_file"),
            expected_files=_expected_files(name, task),
        )
        output = agent(
            load_inputs(spec.reads, state, ws),
            ws,
            events_for(state["run_id"]),
            objective=f"{name} for {task['id']}: {task['title']}",
        )
        result, data = output["result"], output.get("data")
        update = {
            "last_result": {"agent": name, **result.model_dump()},
            "activations": 1,
            "messages": [AIMessage(content=f"{result.status}: {result.summary}", name=name)],
        }
        if result.status == "blocked" and len(task.get("answers", [])) < MAX_BLOCKED_CYCLES:
            _handoff(state, name, "tech_lead", f"Answer questions about {task['id']}: {result.summary}", task["id"])
            waiting = {"agent": name, "questions": result.questions or [result.summary]}
            return _continue(state, task, "answer_questions", update, blocked=waiting)
        # A builder that gives up still gets real test results and a diagnosis: those decide, not its opinion.
        gave_up = result.status == "failed" and name not in {"test_engineer", "debugger"}
        if result.status != "done" and not gave_up:
            return _fail_task(state, task, name, f"{name} {result.status}: {result.summary}", update)

        next_node, objective, changes = _after_task_agent(name, task, data)
        if name == "debugger":
            changes["diagnosis"] = json.dumps(data, indent=2) if data else output.get("raw", "")
        _handoff(state, name, next_node, objective, task["id"])
        return _continue(state, task, next_node, update, **changes)

    node.__name__ = name
    return node


def answer_questions(state: TeamState) -> Command:
    """The Tech Lead answers a blocked agent from the PRD and design, and the agent tries again."""
    task = _task_for_state(state)
    if not task or not task.get("blocked"):
        return _stop(state, "tech_lead", "answer_questions was activated without a blocked task.")
    agent, questions = task["blocked"]["agent"], task["blocked"]["questions"]
    if _budget_left(state, task) <= 0:
        return _fail_task(state, task, agent, "it used all the agent activations reserved for it", {})
    registry = load_registry()
    # Same agent and prompt, but it answers in text here, so it gets no handoff tool.
    spec = registry.get("tech_lead").model_copy(
        update={"tools": [], "reads": ["questions", "request", "prd", "design", "task"]}
    )
    ws = workspace_for(state["run_id"])
    asked = "\n".join(f"- {question}" for question in questions)
    output = build_agent(spec, registry.shared_rules, task_id=task["id"])(
        load_inputs(spec.reads, state, ws, extra={"questions": f"{agent} is blocked:\n{asked}"}),
        ws,
        events_for(state["run_id"]),
        objective=f"Answer {agent}'s questions about {task['id']}",
    )
    result = output["result"]
    update = {
        "activations": 1,
        "blocked_cycles": 1,
        "messages": [AIMessage(content=f"{result.status}: {result.summary}", name="tech_lead")],
    }
    if result.status != "done":
        reason = f"{agent} was blocked and the Tech Lead could not answer: {result.summary}"
        return _fail_task(state, task, "tech_lead", reason, update)
    answers = [*task.get("answers", []), f"Q: {'; '.join(questions)}\nA: {result.summary}"]
    _handoff(state, "tech_lead", agent, f"Continue {task['id']}: {result.summary}", task["id"])
    return _continue(state, task, agent, update, answers=answers, blocked=None)


def qa_runner_node(state: TeamState) -> Command:
    """Run one task's tests and lint, then end its branch or request a bounded fix cycle."""
    task = _task_for_state(state)
    if not task:
        return _stop(state, "qa_runner", "qa_runner was activated without a current task.")
    if _budget_left(state, task) <= 0:
        return _fail_task(state, task, "qa_runner", "it used all the agent activations reserved for it", {})

    task_id = task["id"]
    ws = workspace_for(state["run_id"])
    ensure_project_files(ws, stack_profile(task.get("stack")) or {})
    report = run_task_checks(ws, task_id, task.get("test_file"))
    ws.write_artifact(report_artifact(task_id), json.dumps(report, indent=2, ensure_ascii=False))
    log = events_for(state["run_id"])
    log.emit("artifact_written", agent="qa_runner", name=report_artifact(task_id))
    counts = {key: report[key] for key in ("passed", "failed", "lint_issues")}
    log.emit("tests", agent="qa_runner", task=task_id, **counts)
    clean = report["tests_clean"] and report["lint_clean"]
    summary = (
        f"{task_id} quality checks passed ({report['passed']} tests)."
        if clean
        else f"{task_id} quality checks failed ({report['failed']} test failures, {report['lint_issues']} lint issues)."
    )
    log.emit("result", agent="qa_runner", status="done" if clean else "failed", summary=summary, task=task_id)
    update = {
        "last_result": {"agent": "qa_runner", "status": "done" if clean else "failed", "summary": summary},
        "activations": 1,
        "messages": [AIMessage(content=summary, name="qa_runner")],
        "reason": summary,
    }
    if clean:
        _handoff(state, "qa_runner", "tech_lead", f"{task_id} passed; select the next ready task", task_id)
        return _end_branch(state, task, update, status="done", diagnosis="")

    fix_loops = int(task.get("fix_loops", 0))
    if fix_loops >= MAX_FIX_LOOPS:
        reason = f"it still fails after {MAX_FIX_LOOPS} debugger fix loops"
        return _fail_task(state, task, "qa_runner", reason, update)
    _handoff(state, "qa_runner", "debugger", f"Diagnose the failing tests or lint for {task_id}", task_id)
    return _continue(state, task, "debugger", update, fix_loops=fix_loops + 1, diagnosis="")


def full_checks(state: TeamState) -> Command:
    """Run the whole suite and lint. Tasks that pass alone can still break each other."""
    if stop := _over_budget(state):
        return stop
    ws, log = workspace_for(state["run_id"]), events_for(state["run_id"])
    report = run_task_checks(ws, "all", FULL_SUITE)
    smoke_ok, smoke_output = smoke_in_project(ws, stacks_used(state["task_board"]))
    report["output"] += f"\n\n{smoke_output}"
    ws.write_artifact("test_report.json", json.dumps(report, indent=2, ensure_ascii=False))
    log.emit("artifact_written", agent="qa_runner", name="test_report.json")
    log.emit("tests", agent="qa_runner", **{key: report[key] for key in ("passed", "failed", "lint_issues")})
    clean = report["tests_clean"] and report["lint_clean"] and smoke_ok
    counts = f"{report['passed']} passed, {report['failed']} failed, {report['lint_issues']} lint issues"
    counts += "" if smoke_ok else ", smoke check failed"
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
        return _stop(state, "qa_runner", f"The whole project still fails after {fixes} fixes: {counts}.", **update)
    last = state["task_board"][-1]  # the task built last is the likeliest to have broken the others
    files = list(dict.fromkeys(path for task in state["task_board"] for path in task.get("files", [])))
    repair = fix_task(
        f"FIX{fixes + 1}", owner_of(last), "Make the whole test suite and smoke check pass", files, report["output"], last.get("stack")
    )
    return Command(goto="select_task", update={**update, "task_board": [repair]})


def after_security_review(ws: Workspace, state: TeamState) -> str:
    """Only a project with a user interface needs the accessibility review."""
    ui = has_ui(project_files(ws), stacks_used(state["task_board"]))
    return "accessibility_reviewer" if ui else "review_gate"


def reviewer_node(name: str, route):
    """Build the node for a reviewer. Its verdict is stored; review_gate decides what happens.
    `route(ws, state)` names the next node."""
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
        next_node = route(ws, state)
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
        _handoff(state, "tech_lead", "devops", "Package the project so it installs and starts anywhere")
        return Command(goto="devops", update={"review_rounds": round_number, "reason": reason})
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


def ops_node(name: str):
    """Build the node for devops or docs_writer, who work on the finished project as a whole."""
    registry = load_registry()
    spec = registry.get(name)

    def node(state: TeamState) -> Command:
        if stop := _over_budget(state):
            return stop
        project = workspace_for(state["run_id"])
        profiles = stacks_used(state["task_board"])
        if name == "devops" and not state["ops_attempts"]:
            pins = pin_requirements(project)
            print(f"[setup] pinned requirements.txt: {', '.join(pins) or '(nothing to pin)'}")
        requirements = project.root / "requirements.txt"
        pinned = requirements.read_text(encoding="utf-8") if requirements.is_file() else "(none)"
        fields = ("name", "docker_image", "install", "test", "run", "smoke")
        extra = {
            "stacks_used": json.dumps([{key: p.get(key) for key in fields} for p in profiles], indent=1),
            "related_files": f"Project files:\n{project.list_tree(4)}\n\nrequirements.txt:\n{pinned}",
        }
        if name == "devops" and state["ops_attempts"]:
            extra["ops_report"] = project.read_artifact("ops_report.json")
        ws = Workspace(project.root, guard=ops_guard(name))
        stack = profiles[0]["name"] if profiles else None
        output = build_agent(spec, registry.shared_rules, stack=stack)(
            load_inputs(spec.reads, state, ws, extra=extra), ws, events_for(state["run_id"]), objective=spec.description
        )
        result = output["result"]
        update = {
            "activations": 1,
            "last_result": {"agent": name, **result.model_dump()},
            "messages": [AIMessage(content=f"{result.status}: {result.summary}", name=name)],
        }
        if name == "devops":  # whatever it reports, the clean install decides
            _handoff(state, name, "qa_runner", "Install from scratch, run every test and the smoke check")
            return Command(goto="ops_checks", update={**update, "ops_attempts": state["ops_attempts"] + 1})
        if not (project.root / "README.md").is_file():
            return _stop(state, name, f"README.md was not written: {result.summary}", **update)
        reason = f"{state['reason']} It installs from scratch, passes its smoke check and has a README."
        _handoff(state, name, "finish", reason)
        return Command(goto="finish", update={**update, "status": "done", "reason": reason})

    node.__name__ = name
    return node


def ops_checks(state: TeamState) -> Command:
    """Prove the project works for someone who just downloaded it."""
    if stop := _over_budget(state):
        return stop
    ws, log = workspace_for(state["run_id"]), events_for(state["run_id"])
    report = check_clean_install(ws, stacks_used(state["task_board"]))
    ws.write_artifact("ops_report.json", json.dumps(report, indent=2, ensure_ascii=False))
    log.emit("artifact_written", agent="qa_runner", name="ops_report.json")
    log.emit("tests", agent="qa_runner", **{key: report[key] for key in ("passed", "failed", "lint_issues")})
    smoke = "smoke check passed" if report["smoke_ok"] else "smoke check failed"
    summary = f"Clean install: {report['passed']} passed, {report['failed']} failed, {smoke}."
    log.emit("result", agent="qa_runner", status="done" if report["ok"] else "failed", summary=summary)
    update = {"activations": 1, "messages": [AIMessage(content=summary, name="qa_runner")]}
    if report["ok"]:
        _handoff(state, "qa_runner", "docs_writer", "Document the finished project")
        return Command(goto="docs_writer", update=update)
    if state["ops_attempts"] >= MAX_OPS_ATTEMPTS:
        return _stop(state, "qa_runner", f"Still failing after {state['ops_attempts']} attempts. {summary}", **update)
    _handoff(state, "qa_runner", "devops", f"Fix the packaging. {summary}")
    return Command(goto="devops", update=update)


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
    for name in [*PLANNING_AGENTS, *ADVISORS, *DESIGNERS]:
        builder.add_node(name, agent_node(name))
        builder.add_edge(name, "tech_lead")
    builder.add_node("approval", approval_gate)
    builder.add_node("select_task", select_task)
    for name in ["test_engineer", "debugger", *BUILDERS]:
        builder.add_node(name, task_agent_node(name))
    builder.add_node("answer_questions", answer_questions)
    builder.add_node("qa_runner", qa_runner_node)
    builder.add_node("full_checks", full_checks)
    builder.add_node("code_reviewer", reviewer_node("code_reviewer", lambda ws, state: "security_reviewer"))
    builder.add_node("security_reviewer", reviewer_node("security_reviewer", after_security_review))
    builder.add_node(
        "accessibility_reviewer", reviewer_node("accessibility_reviewer", lambda ws, state: "review_gate")
    )
    builder.add_node("review_gate", review_gate)
    builder.add_node("devops", ops_node("devops"))
    builder.add_node("ops_checks", ops_checks)
    builder.add_node("docs_writer", ops_node("docs_writer"))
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

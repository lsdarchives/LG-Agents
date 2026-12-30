"""v2 shared state. Reducers let several nodes contribute to the same field safely.

(Named team_state.py because v1 owns devteam/state.py.)
"""

import operator
from typing import Annotated, Literal, TypedDict

from langgraph.graph.message import add_messages


class Task(TypedDict, total=False):
    id: str
    title: str
    owner_role: str
    component: str
    stack: str
    files: list[str]
    depends_on: list[str]
    acceptance: list[str]
    test_file: str
    status: Literal["todo", "in_progress", "done", "failed"]
    fix_loops: int
    budget_left: int  # activations this task may still use
    failure: str  # why the task failed
    blocked: dict  # the agent that is waiting for answers, and its questions
    test_fix_used: bool  # the debugger may blame the test once per task
    fixing_test: bool  # the test_engineer is correcting the test, not writing it
    kind: Literal["build", "fix"]  # a fix task starts at its owner and must pass the whole suite
    diagnosis: str  # what is wrong, from the debugger or the review
    answers: list[str]  # Tech Lead answers to questions from blocked agents
    _delete: bool  # internal reducer marker used when a human removes a task from the plan


def merge_dicts(old: dict[str, str] | None, new: dict[str, str] | None) -> dict[str, str]:
    """Reducer: later keys win; nothing is ever dropped."""
    return {**(old or {}), **(new or {})}


def merge_tasks(old: list[Task] | None, new: list[Task] | None) -> list[Task]:
    """Reducer: merge tasks by id. An update for an existing id changes only the fields it sends;
    new ids are appended in order. Two parallel builders can each update their own task."""
    merged: dict[str, Task] = {t["id"]: dict(t) for t in (old or [])}
    for task in new or []:
        if task.get("_delete"):
            merged.pop(task["id"], None)
            continue
        merged[task["id"]] = {**merged.get(task["id"], {}), **task}
    return list(merged.values())


def latest(old, new):
    """Reducer: the last write wins. Parallel tasks may both report a result in the same step."""
    return new


class TeamState(TypedDict):
    request: str
    run_id: str
    messages: Annotated[list, add_messages]  # audit log of agent results (not shared context)
    artifacts: Annotated[dict[str, str], merge_dicts]  # artifact name -> path in the workspace
    task_board: Annotated[list[Task], merge_tasks]
    current_task: str | None  # set only in the copy of the state that a task's branch receives
    diagnosis: str
    handoff: dict | None  # objective, inputs, output and boundaries for the current assignment
    last_result: Annotated[dict, latest]  # last agent's result block + its name
    activations: Annotated[int, operator.add]  # each node returns 1; the reducer sums
    review_rounds: int
    ops_attempts: int
    reviews: Annotated[dict[str, dict], merge_dicts]  # reviewer -> its latest JSON verdict
    blocked_cycles: Annotated[int, operator.add]  # blocked -> answered cycles used in this run
    status: Annotated[Literal["running", "awaiting_approval", "done", "partial", "failed"], latest]
    plan_approved: bool
    reason: Annotated[str, latest]


def initial_team_state(request: str, run_id: str) -> TeamState:
    return {
        "request": request,
        "run_id": run_id,
        "messages": [],
        "artifacts": {},
        "task_board": [],
        "current_task": None,
        "diagnosis": "",
        "handoff": None,
        "last_result": {},
        "activations": 0,
        "review_rounds": 0,
        "ops_attempts": 0,
        "reviews": {},
        "blocked_cycles": 0,
        "status": "running",
        "plan_approved": False,
        "reason": "",
    }

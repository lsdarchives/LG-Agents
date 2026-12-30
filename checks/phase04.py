r"""Phase 4 live check: an approved plan is built task by task, each task going green.

Run: .venv\Scripts\python -X utf8 -m checks.phase04
     .venv\Scripts\python -X utf8 -m checks.phase04 <run_id>   (continue a run that crashed)
Needs .env and network access (installs pytest/ruff into a temporary venv).
Cost: planning plus three tasks of test_engineer -> backend_dev -> qa_runner (-> debugger) is
roughly 40-80 model calls, so a free-tier daily limit can stop it; rerun the next day if so.
"""

import sys
import uuid

from devteam.config import MAX_ACTIVATIONS, MAX_FIX_LOOPS, WORKSPACE_ROOT
from devteam.events import read_events
from devteam.team_graph import RUNS_ROOT, respond_to_plan, resume, start

REQUEST = (
    "A tiny in-memory notes API in Python (FastAPI): create a note, list notes, "
    "and delete a note by id. Keep the plan to exactly 3 small tasks, one per endpoint."
)


def passed_boundaries(events: list[dict]) -> list[int]:
    """Indexes of qa_runner `tests` events where one task's tests and lint were both clean.

    Events without a task are the whole-project checks before the review."""
    return [
        index
        for index, event in enumerate(events)
        if event["type"] == "tests"
        and event["agent"] == "qa_runner"
        and event["task"]
        and event["failed"] == 0
        and event["passed"] > 0
        and event.get("lint_issues", 0) == 0
    ]


def first_activation(events: list[dict], agent: str, start_index: int, end_index: int) -> int | None:
    for index in range(start_index, end_index):
        if events[index]["type"] == "activate" and events[index]["agent"] == agent:
            return index
    return None


def main() -> int:
    problems: list[str] = []
    if len(sys.argv) > 1:
        run_id = sys.argv[1]
        state = resume(run_id)
    else:
        run_id = f"check-phase04-{uuid.uuid4().hex[:6]}"
        state = start(REQUEST, run_id)
    if state["status"] == "awaiting_approval":
        state = respond_to_plan(run_id, "approve")
    elif not state["plan_approved"]:
        print(f"planning ended with status={state['status']} ({state['reason']})")
        print("phase 4 check: FAIL: planning did not reach the approval checkpoint")
        return 1

    events = read_events(RUNS_ROOT / run_id / "events.jsonl")
    board = state["task_board"]

    # Every approved task finished green, and the run says so.
    if not board:
        problems.append("the task board is empty")
    for task in board:
        if task.get("status") != "done":
            problems.append(f"task {task['id']} ended as {task.get('status')!r}")
    if state["status"] != "done":
        problems.append(f"final status={state['status']} ({state['reason']})")
    if not state["plan_approved"]:
        problems.append("plan_approved is false after approval")

    # Limits held.
    if state["activations"] > MAX_ACTIVATIONS:
        problems.append(f"{state['activations']} activations exceeds the cap of {MAX_ACTIVATIONS}")
    for task in board:
        if int(task.get("fix_loops", 0)) > MAX_FIX_LOOPS:
            problems.append(f"task {task['id']} used more than {MAX_FIX_LOOPS} fix loops")

    # Each green qa_runner result was preceded by test_engineer, then backend_dev, for that task.
    # Fix tasks (from the whole-project check or a review) skip the test_engineer: the suite exists already.
    fixes = {task["id"] for task in board if task.get("kind") == "fix"}
    boundaries = passed_boundaries(events)
    if len(boundaries) != len([t for t in board if t.get("status") == "done"]):
        problems.append(f"{len(boundaries)} green QA runs for {len(board)} tasks")
    previous = 0
    for number, boundary in enumerate(boundaries, start=1):
        tester = first_activation(events, "test_engineer", previous, boundary)
        builder = first_activation(events, "backend_dev", previous, boundary)
        if events[boundary]["task"] in fixes:
            if builder is None:
                problems.append(f"green run {number} is a fix that no builder worked on")
        elif tester is None or builder is None:
            problems.append(f"green run {number} had no test_engineer and backend_dev before it")
        elif tester > builder:
            problems.append(f"green run {number}: backend_dev ran before test_engineer")
        previous = boundary + 1

    # Every failure was diagnosed by the debugger before a retry.
    for index, event in enumerate(events):
        if event["type"] == "tests" and event["task"] and index not in boundaries:
            later = [e for e in events[index + 1 :] if e["type"] == "handoff" and e["task"] == event["task"]]
            if not later or later[0]["to"] not in {"debugger", "tech_lead"}:  # tech_lead: out of fix loops
                problems.append("a failed QA run was not handed to the debugger or the Tech Lead")

    # The generated project exists: a test file per task and at least one source file.
    root = WORKSPACE_ROOT / run_id
    for task in board:
        test_file = task.get("test_file")
        found = test_file and ((root / test_file).is_dir() if task["id"] in fixes else (root / test_file).is_file())
        if not found:
            problems.append(f"task {task['id']} has no test file on disk ({test_file!r})")
    sources = [
        path
        for path in root.rglob("*.py")
        if ".devteam" not in path.parts and "tests" not in path.parts
    ]
    if not sources:
        problems.append("no non-test Python source files were written")

    fix_loops = {task["id"]: int(task.get("fix_loops", 0)) for task in board}
    print(f"run: {run_id}; status: {state['status']}; activations: {state['activations']}")
    print(f"tasks: {[(t['id'], t.get('status')) for t in board]}")
    print(f"fix loops per task: {fix_loops}; green QA runs: {len(boundaries)}")
    print(f"source files: {sorted(str(path.relative_to(root)) for path in sources)}")
    print("phase 4 check:", "PASS" if not problems else f"FAIL: {problems}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

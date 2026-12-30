"""Step 19b offline checks: the office's statistics match the engine's own record of a run."""

import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import server
from checks.fakes import FakeTeam, report, run_team, task
from devteam.config import MAX_ACTIVATIONS
from devteam.history import short_args

STATS_JS = Path(__file__).resolve().parent.parent / "office" / "stats.js"
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")


def compute(events: list[dict], count: int | None = None) -> dict:
    """Run the browser's own computeStats on these events."""
    code = (
        f"const {{ computeStats }} = require({json.dumps(str(STATS_JS))});"
        "const { events, count } = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
        "console.log(JSON.stringify(computeStats(events, count ?? undefined)));"
    )
    payload = json.dumps({"events": events, "count": count})
    done = subprocess.run(["node", "-e", code], input=payload, capture_output=True, text=True, encoding="utf-8", timeout=30, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _fails(*failing: tuple[str, int]):
    """A quality check that fails the given (task, attempt) pairs."""
    attempts = Counter()

    def check(ws, task_id, test_file=None):
        attempts[task_id] += 1
        return report((task_id, attempts[task_id]) not in failing, task_id=task_id)

    return check


SCENARIOS = {
    "clean": ([task("T1"), task("T2", depends_on=["T1"])], ()),
    "fix loops": ([task("T1"), task("T2", depends_on=["T1"])], (("T1", 1), ("T1", 2))),
    "parallel": ([task("T1"), task("T2", owner="data_engineer"), task("T3", depends_on=["T1", "T2"])], (("T2", 1),)),
}


@needs_node
@pytest.mark.parametrize("name", SCENARIOS)
def test_stats_match_the_engine(tmp_path, monkeypatch, name):
    board, failing = SCENARIOS[name]
    diagnosis = {"data": {"diagnosis": "d", "blame": "code", "fix_hint": "h"}}
    team = FakeTeam(board, script={"debugger": lambda i, ws, n: dict(diagnosis)})
    state, events = run_team(tmp_path, monkeypatch, team, quality=_fails(*failing))
    assert state["status"] == "done"
    stats = compute(events)
    assert stats["activations"] == state["activations"] and stats["energyLeft"] == MAX_ACTIVATIONS - state["activations"]
    owned = Counter(t["owner_role"] for t in state["task_board"] if t["status"] == "done")
    failed = Counter({t["owner_role"]: 0 for t in board})
    failed.update(next(t["owner_role"] for t in board if t["id"] == task_id) for task_id, _ in failing)
    for owner, done in owned.items():
        assert stats["agents"][owner]["tasksDone"] == done
        assert stats["agents"][owner]["fixLoops"] == failed[owner]
    assert stats["working"] == []


@needs_node
def test_two_builders_work_at_the_same_time():
    start = [{"t": n, "type": "activate", "agent": a, "task": t} for n, (a, t) in enumerate([("backend_dev", "T1"), ("data_engineer", "T2")])]
    end = [{"t": 9, "type": "result", "agent": "backend_dev", "task": "T1", "tokens": 700}]
    assert compute(start)["working"] == ["backend_dev", "data_engineer"]
    assert compute(start + end)["working"] == ["data_engineer"]
    assert compute(start + end, count=1)["working"] == ["backend_dev"]  # seeking back in the timeline
    assert compute(start + end)["agents"]["backend_dev"]["tokens"] == compute(start + end)["tokens"] == 700


@needs_node
def test_same_builder_on_two_tasks_counts_twice():
    events = [{"t": n, "type": "activate", "agent": "backend_dev", "task": t} for n, t in enumerate(["T1", "T2"])]
    done = {"t": 5, "type": "result", "agent": "backend_dev", "task": "T1", "tokens": 1}
    stats = compute([*events, done])
    assert stats["activations"] == 2 and stats["working"] == ["backend_dev"]


@needs_node
def test_work_restarted_after_a_crash_counts_once():
    """The engine never counted the attempt that crashed, so neither does the office."""
    again = [{"t": n, "type": "activate", "agent": "backend_dev", "task": "T1"} for n in range(3)]
    done = {"t": 5, "type": "result", "agent": "backend_dev", "task": "T1", "tokens": 10}
    stats = compute([*again, done])
    assert stats["activations"] == 1 and stats["working"] == []


@needs_node
def test_streak_counts_tasks_that_passed_the_first_check():
    events = []
    for number, results in enumerate([[0], [0], [1, 0], [0]], start=1):
        events.append({"t": number, "type": "activate", "agent": "backend_dev", "task": f"T{number}"})
        events.append({"t": number, "type": "result", "agent": "backend_dev", "task": f"T{number}", "tokens": 0})
        events += [
            {"t": number, "type": "tests", "agent": "qa_runner", "passed": 1, "failed": failed, "lint_issues": 0, "task": f"T{number}"}
            for failed in results
        ]
    builder = compute(events)["agents"]["backend_dev"]
    assert builder["tasksDone"] == 4 and builder["bestStreak"] == 2 and builder["streak"] == 1 and builder["fixLoops"] == 1


@needs_node
def test_desk_lists_only_files_that_were_really_written():
    def write(path, **fields):
        return {"t": 1, "type": "tool_call", "agent": "backend_dev", "tool": "create_file",
                "arg": short_args({"content": "import os\n" * 50, "path": path}, 60), **fields}

    stats = compute([write("app/main.py"), write("app/main.py"), write("tests/test_t1.py", ok=False)])
    assert stats["agents"]["backend_dev"]["files"] == ["app/main.py"]


@pytest.fixture
def client(tmp_path, monkeypatch):
    for name in ("runs", "workspace"):
        (tmp_path / name / "r1").mkdir(parents=True)
    monkeypatch.setattr(server, "RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(server, "WORKSPACE_ROOT", tmp_path / "workspace")
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")
    (tmp_path / "runs" / "r1" / "events.jsonl").write_text('{"t": 0, "type": "finish"}\n', encoding="utf-8")
    ws = server.Workspace(tmp_path / "workspace" / "r1")
    ws.write_artifact("prd", "# Plan\n")
    ws.create_file("app/main.py", "print('hello')\n")
    return TestClient(server.app)


def test_saved_runs_can_be_opened(client):
    assert client.get("/api/runs").json() == {"runs": ["r1"]}
    assert json.loads(client.get("/api/runs/r1/events").text)["type"] == "finish"
    assert "# Plan" in client.get("/api/runs/r1/artifacts/prd").text
    assert "print('hello')" in client.get("/api/runs/r1/files/app/main.py").text


@pytest.mark.parametrize("path", [
    "nope/events", "r1/artifacts/unknown", "r1/files/missing.py", "r1/files/..%2F..%2Fsecret.txt",
    "r1/files/%2E%2E/%2E%2E/secret.txt", "%2E%2E/events", "..%5C/files/secret.txt", "r1/artifacts/..%5C..%5Csecret.txt",
])
def test_only_files_of_a_run_are_served(client, path):
    answer = client.get(f"/api/runs/{path}")
    assert answer.status_code == 404 and "secret" not in answer.text.replace("secret.txt", "")

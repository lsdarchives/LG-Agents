"""Step 18 offline checks: whole-project check, reviewers, fix routing and the review-round cap."""

import json

from checks.fakes import FakeTeam, report, run_team, task
from devteam import config
from devteam.config import MAX_REVIEW_ROUNDS
from devteam.review import blocking_findings, fix_tasks, project_files, render_diff
from devteam.toolbox import Workspace

UNSAFE = 'def find(db, name):\n    return db.execute(f"SELECT * FROM users WHERE name = \'{name}\'")\n'
SAFE = 'def find(db, name):\n    return db.execute("SELECT * FROM users WHERE name = ?", (name,))\n'
FINDING = {"severity": "high", "file": "app/users.py", "line": 2, "issue": "SQL injection", "owner": "backend_dev"}


def _team_with_sql_injection(fixes_it: bool = True) -> FakeTeam:
    def database_dev(inputs, workspace, call):
        path = workspace.root / "app" / "users.py"
        path.parent.mkdir(exist_ok=True)
        path.write_text(UNSAFE if call == 1 or not fixes_it else SAFE, encoding="utf-8")

    def security_reviewer(inputs, workspace, call):
        unsafe = 'f"SELECT' in (workspace.root / "app" / "users.py").read_text(encoding="utf-8")
        return {"data": {"verdict": "fail" if unsafe else "pass", "findings": [FINDING] if unsafe else []}}

    board = [task("T1", "backend_dev"), task("T2", "database_dev", files=["app/users.py"], depends_on=["T1"])]
    return FakeTeam(board, script={"database_dev": database_dev, "security_reviewer": security_reviewer})


def test_planted_sql_injection_goes_to_the_owner_of_the_file(tmp_path, monkeypatch):
    team = _team_with_sql_injection()
    checked = []

    def quality(ws, task_id, test_file=None):
        checked.append((task_id, test_file))
        return report(task_id=task_id)

    state, _ = run_team(tmp_path, monkeypatch, team, quality=quality)
    assert state["status"] == "done" and state["review_rounds"] == 2
    # The reviewer named backend_dev, but database_dev's task contains the file.
    after_review = team.names()[team.names().index("security_reviewer") + 1 :]
    assert after_review == ["database_dev", "code_reviewer", "security_reviewer", "devops", "docs_writer"]
    repair = [inputs for name, inputs in team.calls if name == "database_dev"][1]
    assert "SQL injection" in repair["diagnosis"]
    # The fix had to pass the whole suite, and nothing already done was built again.
    assert checked == [("T1", "tests/test_t1.py"), ("T2", "tests/test_t2.py"), ("all", "tests"), ("R1-1", "tests"), ("all", "tests")]
    assert [t["status"] for t in state["task_board"]] == ["done"] * 3


def test_second_round_shows_only_what_changed(tmp_path, monkeypatch):
    team = _team_with_sql_injection()
    run_team(tmp_path, monkeypatch, team)
    first, second = [inputs["diff"] for name, inputs in team.calls if name == "code_reviewer"]
    assert "[app/users.py: new file]" in first and "requirements.txt" in first
    assert "-    return db.execute(f\"SELECT" in second and "requirements.txt" not in second


def test_review_rounds_are_limited(tmp_path, monkeypatch):
    team = _team_with_sql_injection(fixes_it=False)
    state, _ = run_team(tmp_path, monkeypatch, team)
    assert state["status"] == "partial" and "SQL injection" in state["reason"]
    assert team.names().count("security_reviewer") == MAX_REVIEW_ROUNDS


def test_minor_findings_do_not_block(tmp_path, monkeypatch):
    issues = {"verdict": "approve", "issues": [{"severity": "minor", "file": "app/t1.py", "problem": "name"}]}
    team = FakeTeam([task("T1")], script={"code_reviewer": lambda *_: {"data": issues}})
    state, _ = run_team(tmp_path, monkeypatch, team)
    assert state["status"] == "done" and state["review_rounds"] == 1


def test_reviewer_without_a_verdict_is_not_an_approval(tmp_path, monkeypatch):
    team = FakeTeam([task("T1")], script={"security_reviewer": lambda *_: {"data": None, "status": "failed", "summary": "lost"}})
    state, _ = run_team(tmp_path, monkeypatch, team)
    assert state["status"] == "partial" and "no verdict" in state["reason"]


def test_rejection_without_details_still_blocks():
    assert blocking_findings({"code_reviewer": {"verdict": "request_changes", "issues": []}})
    assert not blocking_findings({"code_reviewer": {"verdict": "approve", "issues": []}})


def test_tests_that_fail_together_are_fixed_before_the_review(tmp_path, monkeypatch):
    seen = []

    def quality(ws, task_id, test_file=None):
        seen.append(task_id)
        return report(seen != ["T1", "T2", "all"], task_id=task_id, output="test_t1 broke")

    team = FakeTeam([task("T1"), task("T2", "data_engineer", depends_on=["T1"])])
    state, _ = run_team(tmp_path, monkeypatch, team, quality=quality)
    assert state["status"] == "done"
    assert seen == ["T1", "T2", "all", "FIX1", "all"]
    names = team.names()
    assert names.index("code_reviewer") > len(names) - names[::-1].index("data_engineer") - 1


def test_findings_in_tests_go_to_the_test_engineer():
    findings = [{"severity": "major", "file": "tests/test_t1.py", "problem": "asserts nothing"}, FINDING]
    tasks = fix_tasks(findings, [task("T1", files=["app/users.py"])], round_number=1)
    assert [(t["id"], t["owner_role"], t["files"]) for t in tasks] == [
        ("R1-1", "test_engineer", ["tests/test_t1.py"]),
        ("R1-2", "backend_dev", ["app/users.py"]),
    ]
    assert json.loads(tasks[1]["diagnosis"]) == [FINDING]


def test_diff_is_capped_and_names_what_it_leaves_out(tmp_path, monkeypatch):
    monkeypatch.setattr("devteam.review.MAX_DIFF_CHARS", 200)
    ws = Workspace(tmp_path)
    ws.create_file("tests/test_big.py", "x = 1\n" * 100)
    ws.create_file("app/a.py", "a = 1\n")
    ws.write_artifact("prd", "# secret plan")
    text = render_diff(project_files(ws), {})
    assert text.startswith("[app/a.py: new file]") and "secret plan" not in text
    assert "view_file: tests/test_big.py" in text and config.MAX_DIFF_CHARS > 200

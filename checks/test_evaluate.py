"""Step 24 offline checks: the evaluation pauses, continues, measures and reports truthfully."""

import json

import pytest

from checks import evaluate
from checks.fakes import FakeTeam, run_team, task
from devteam.llm import DailyQuotaUsedUp

APPS = evaluate.load_apps()


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """Evaluation files in a temporary folder, and a scripted `start`/`resume`."""
    monkeypatch.setattr(evaluate, "RECORDS_FILE", tmp_path / "evaluation.json")
    monkeypatch.setattr(evaluate, "RESULTS_FILE", tmp_path / "results.md")
    monkeypatch.setattr(evaluate, "RUNS_ROOT", tmp_path / "runs")
    calls = []

    def play(action, outcomes):
        def run(*args):
            run_id = args[-1]
            calls.append((action, run_id))
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            log = tmp_path / "runs" / run_id / "events.jsonl"
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(json.dumps({"t": 0, "ts": 1, "type": "finish", "status": outcome, "reason": "r"}), encoding="utf-8")
            return {"status": outcome, "reason": "why", "task_board": [], "review_rounds": 1, "activations": 9}

        monkeypatch.setattr(evaluate, action, run)

    return play, calls, tmp_path


def test_run_continues_after_the_daily_limit(lab):
    play, calls, folder = lab
    play("start", [DailyQuotaUsedUp("quota"), "done"])
    play("resume", ["done"])
    assert evaluate.main(["salon", "sales"]) == 2  # stops: the next app would hit the same limit
    assert "| paused |" in (folder / "results.md").read_text(encoding="utf-8")
    assert evaluate.main(["salon", "sales"]) == 0
    assert [action for action, _ in calls] == ["start", "resume", "start"] and calls[0][1] == calls[1][1]
    assert evaluate.main(["salon"]) == 0 and len(calls) == 3  # finished: nothing runs again


def test_one_crash_does_not_stop_the_other_apps(lab):
    play, _, folder = lab
    play("start", [ValueError("boom | pipe"), "partial"])
    assert evaluate.main(["shop", "saas"]) == 0
    text = (folder / "results.md").read_text(encoding="utf-8")
    assert "**0 of 1 finished runs passed**" in text and "ValueError: boom / pipe" in text
    assert "| Multi-tenant SaaS (`saas`) | fail |" in text


def test_docker_apps_are_skipped_and_named(lab):
    _, calls, _ = lab
    assert evaluate.main(["mobile", "cloud"]) == 0 and not calls
    text = evaluate.render_results(APPS, {})
    assert "| Mobile app (`mobile`) | needs Docker |" in text and "(13 target apps, 4 of them need Docker)" in text


def test_measurements_match_a_real_graph_run(tmp_path, monkeypatch):
    team = FakeTeam([task("T1"), task("T2", depends_on=["T1"])])
    state, events = run_team(tmp_path, monkeypatch, team)
    events[-1]["ts"] += 24 * 3600  # paused for a day before the last event
    result = evaluate.measure(state, events)
    assert (result["tasks_done"], result["tasks"], result["first_try"], result["fix_loops"]) == (2, 2, 2, 0)
    assert result["activations"] == state["activations"] and result["minutes"] < 5


def test_unknown_app_is_refused(lab, capsys):
    with pytest.raises(SystemExit):
        evaluate.main(["nope"])
    assert "unknown app: nope" in capsys.readouterr().err

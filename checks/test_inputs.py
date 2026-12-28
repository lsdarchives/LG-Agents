"""Offline check: agents are told which task files don't exist yet instead of seeing a missing input."""

from devteam.artifacts import load_inputs
from devteam.team_state import initial_team_state
from devteam.toolbox import Workspace


def _inputs(ws):
    task = {"id": "T1", "title": "Create a note", "files": ["app/main.py", "app/models.py"], "stack": "python-fastapi"}
    state = {**initial_team_state("notes API", "r1"), "task_board": [task], "current_task": "T1"}
    return load_inputs(["related_files"], state, ws)["related_files"]


def test_unwritten_files_are_named_as_expected(tmp_path):
    text = _inputs(Workspace(tmp_path))
    assert "Not written yet: app/main.py, app/models.py" in text
    assert "expected" in text


def test_existing_files_are_shown_with_the_rest_named(tmp_path):
    ws = Workspace(tmp_path)
    ws.create_file("app/models.py", "NOTE = 1\n")
    text = _inputs(ws)
    assert "NOTE = 1" in text
    assert "Not written yet: app/main.py." in text

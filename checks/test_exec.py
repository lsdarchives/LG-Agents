"""run_command checks: what is allowed, what is refused, and what generated code can see."""

import sys

import pytest

from devteam import qa
from devteam.artifacts import stack_profile
from devteam.toolbox import ToolError
from devteam.toolbox.exec import parse_command

FASTAPI = stack_profile("python-fastapi")


@pytest.mark.parametrize("cmd", [
    "pytest -q tests/test_a.py", "ruff check .", "bandit -q -r app", "python -m app.train", FASTAPI["smoke"],
])
def test_allowed(cmd):
    assert parse_command(cmd, FASTAPI)


@pytest.mark.parametrize(("cmd", "reason"), [
    ("pip install evil", "not allowed"),
    ("curl http://x", "not allowed"),
    ("uvicorn app.main:app", "not allowed"),  # a server never returns
    ("pytest -q && del x", "chained"),
    ("ruff check . > out.txt", "redirects"),
    ("python ../outside.py", "outside the project"),
    ("python C:/Windows/x.py", "outside the project"),
    ("bandit -r /etc", "outside the project"),
    ("python infra.py deploy", "never allowed"),
    ("", "empty"),
    ("python 'unclosed", "cannot parse"),
])
def test_refused(cmd, reason):
    with pytest.raises(ToolError, match=reason):
        parse_command(cmd, FASTAPI)


def test_generated_code_cannot_see_api_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "secret-value")
    code, output = qa.run_in_project([sys.executable, "-c", "import os; print(sorted(os.environ))"], tmp_path)
    assert code == 0 and "PATH" in output.upper() and "GROQ_API_KEY" not in output


def test_endless_code_is_stopped_and_its_output_kept(tmp_path):
    loop = "import sys, time\nprint('started', file=sys.stderr, flush=True)\nwhile True: time.sleep(0.1)"
    code, output = qa.run_in_project([sys.executable, "-c", loop], tmp_path, timeout=2)
    assert code is None and output.startswith("TIMEOUT after 2s") and "started" in output

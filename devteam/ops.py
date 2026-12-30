"""Packaging checks: exact dependency versions, the smoke check, and an install from scratch."""

import json
import re
from pathlib import Path

from devteam.artifacts import stack_profile
from devteam.qa import (
    _ProjectEnvironment,
    _trim,
    project_environment,
    run_in_project,
    run_task_checks,
)
from devteam.toolbox import ToolError, Workspace
from devteam.toolbox.exec import parse_command

REQUIREMENT = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(\[[^\]]*\])?")
DEVOPS_FILES = {"Dockerfile", ".dockerignore", ".env.example", "docker-compose.yml"}


def ops_guard(agent: str):
    """What devops and docs_writer may write. The code is tested and reviewed by now: it stays as it is."""

    def guard(path: str) -> None:
        name = path.rsplit("/", 1)[-1]
        if agent == "devops":
            allowed = name in DEVOPS_FILES or name.startswith("Dockerfile.") or path.startswith("scripts/")
            hint = f"{', '.join(sorted(DEVOPS_FILES))}, Dockerfile.<component> and scripts/"
        else:
            allowed = path == "README.md" or (path.startswith("docs/") and path.endswith(".md"))
            hint = "README.md and docs/*.md"
        if not allowed:
            raise ToolError(f"you may only write {hint}, not {path}; application code is final at this stage")

    return guard


def _normalized(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def pin_requirements(ws: Workspace) -> list[str]:
    """Rewrite requirements.txt with the exact versions the tests passed with. Returns the pins."""
    path = ws.root / "requirements.txt"
    if not path.is_file():
        return []
    environment = project_environment(ws.root)
    environment.install()
    code, output = run_in_project(
        [str(environment.python), "-m", "pip", "list", "--format=json", "--disable-pip-version-check"], ws.root
    )
    if code != 0:
        return []
    versions = {_normalized(item["name"]): item["version"] for item in json.loads(output[output.index("[") :])}
    lines, pins = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = REQUIREMENT.match(line)
        version = versions.get(_normalized(match.group(1))) if match else None
        if version:
            line = f"{match.group(1)}{match.group(2) or ''}=={version}"
            pins.append(line)
        lines.append(line)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return pins


def stacks_used(board: list[dict]) -> list[dict]:
    """The profile of every stack on the board, once each."""
    names = dict.fromkeys(task["stack"] for task in board if task.get("stack"))
    return [profile for name in names if (profile := stack_profile(name))]


def run_smoke(ws: Workspace, profiles: list[dict], python: Path) -> tuple[bool, str]:
    """Run each stack's smoke command: does the app load and answer at all?"""
    reports, passed = [], True
    for profile in profiles:
        command = profile.get("smoke") or ""
        if not command or "<" in command:  # a template such as `python -m <pkg>` needs a name we don't know
            continue
        words = parse_command(command, profile)
        program = [str(python)] if words[0] == "python" else [str(python), "-m", words[0]]
        code, output = run_in_project([*program, *words[1:]], ws.root)
        passed = passed and code == 0
        reports.append(f"smoke check for {profile['name']} (exit {code}): {command}\n{output}")
    return passed, _trim("\n\n".join(reports))


def smoke_in_project(ws: Workspace, profiles: list[dict]) -> tuple[bool, str]:
    environment = project_environment(ws.root)
    installed, output = environment.install()
    return run_smoke(ws, profiles, environment.python) if installed else (False, _trim(output))


def check_clean_install(ws: Workspace, profiles: list[dict]) -> dict:
    """Install the project into a brand-new environment, run every test, then the smoke check.

    The environment used so far may hold packages that requirements.txt no longer lists; a new one
    shows what someone who downloads the project gets."""
    environment = _ProjectEnvironment(ws.root)
    try:
        report = run_task_checks(ws, "all", "tests", environment=environment)
        smoke_ok, smoke_output = run_smoke(ws, profiles, environment.python)
    finally:
        environment.temp.cleanup()
    ok = report["tests_clean"] and report["lint_clean"] and smoke_ok
    return {**report, "smoke_ok": smoke_ok, "ok": ok, "output": f"{report['output']}\n\n{smoke_output}"}

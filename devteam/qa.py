"""Run one generated Python task's tests and lint in a temporary virtual environment."""

import hashlib
import os
import re
import subprocess
import tempfile
import threading
import time
import venv
from pathlib import Path

from devteam.claims import held_by_others
from devteam.config import RETRY_WAITS
from devteam.toolbox import Workspace

COMMAND_TIMEOUT = 120
# pip's words for "no internet". That is nobody's bug, so it must never count as a failed test.
NETWORK_ERROR = re.compile(r"NameResolutionError|getaddrinfo failed|NewConnectionError|ConnectTimeoutError|ReadTimeoutError")
INSTALL_TIMEOUT = 900  # PyTorch and TensorFlow are hundreds of megabytes
MAX_REPORT_CHARS = 5000
SECRET_NAME = re.compile(r"(API_?KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)", re.IGNORECASE)
_ENVIRONMENTS: dict[str, "_ProjectEnvironment"] = {}
_ENVIRONMENTS_LOCK = threading.Lock()
_STARTER_LOCK = threading.Lock()


def task_test_path(task_id: str) -> str:
    """Stable test path shared by test_engineer and qa_runner."""
    slug = re.sub(r"[^a-z0-9]+", "_", task_id.lower()).strip("_")
    if not slug:
        raise ValueError("task id must contain letters or digits")
    return f"tests/test_{slug}.py"


def report_artifact(task_id: str) -> str:
    """Each task has its own report: parallel tasks would overwrite a shared one."""
    return f"test_report_{Path(task_test_path(task_id)).stem.removeprefix('test_')}.json"


def _fingerprint(workspace: Path) -> tuple[str, list[str]]:
    requirements = workspace / "requirements.txt"
    pyproject = workspace / "pyproject.toml"
    manifest = requirements if requirements.is_file() else pyproject if pyproject.is_file() else None
    contents = manifest.read_bytes() if manifest else b""
    return hashlib.sha256(contents).hexdigest(), ([str(manifest)] if manifest else [])


def ensure_requirements(workspace: Workspace, profile: dict) -> bool:
    """Create requirements.txt from the profile's `dependencies` so QA has something to install.

    Returns True if it was created. An existing manifest is left alone, and so are profiles that
    install another way (e.g. `pip install -e .`). Builders add the other packages they import.
    """
    if "requirements.txt" not in profile.get("install", "") or _fingerprint(workspace.root)[1]:
        return False
    packages = profile.get("dependencies", [])
    header = "# Installed before the tests run. List every third-party package the code imports."
    workspace.create_file("requirements.txt", "\n".join([header, *packages]) + "\n")
    print(f"[setup] created requirements.txt: {', '.join(packages) or '(no base packages)'}")
    return True


def ensure_project_files(workspace: Workspace, profile: dict) -> None:
    """Create the files a project of this stack needs before anyone works on it, if they are missing:
    requirements.txt and the profile's `starter_files` (e.g. lint settings its framework needs)."""
    with _STARTER_LOCK:  # parallel tasks start together
        ensure_requirements(workspace, profile)
        for path, content in (profile.get("starter_files") or {}).items():
            target = workspace.resolve(path)
            if not target.exists():
                target.write_text(content, encoding="utf-8", newline="\n")


class NetworkDown(RuntimeError):
    """Packages can't be downloaded. The run stops here and can be resumed when the connection is back."""


def _pip_install(command: list[str], cwd: Path) -> tuple[int | None, str]:
    """Run a pip install, waiting and trying again if the connection is the problem."""
    for wait in [*RETRY_WAITS, None]:
        code, output = run_in_project(command, cwd, timeout=INSTALL_TIMEOUT)
        if code == 0 or not NETWORK_ERROR.search(output):
            return code, output
        if wait is not None:
            print(f"  [setup] no connection to the package index: trying again in {wait}s")
            time.sleep(wait)
    raise NetworkDown("Packages could not be downloaded: no internet connection. Resume the run when it is back.")


class _ProjectEnvironment:
    """A cached temporary venv for one run workspace; project dependencies install once per manifest."""

    def __init__(self, workspace: Path):
        self.temp = tempfile.TemporaryDirectory(prefix="devteam-qa-")
        self.root = Path(self.temp.name)
        self.python = self.root / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        venv.EnvBuilder(with_pip=True).create(self.root / "venv")
        self.fingerprint: str | None = None
        self.workspace = workspace
        self.tools: set[str] = set()
        self.lock = threading.Lock()  # one pip at a time

    def install(self) -> tuple[bool, str]:
        with self.lock:
            return self._install()

    def _install(self) -> tuple[bool, str]:
        fingerprint, manifests = _fingerprint(self.workspace)
        if fingerprint == self.fingerprint:
            return True, "Dependencies already installed for this workspace."
        command = [str(self.python), "-m", "pip", "install", "--disable-pip-version-check", "pytest", "ruff"]
        if manifests and manifests[0].endswith("requirements.txt"):
            command.extend(["-r", manifests[0]])
        elif manifests:
            command.extend(["-e", str(self.workspace)])
        code, output = _pip_install(command, self.workspace)
        if code == 0:
            self.fingerprint = fingerprint
        return code == 0, output

    def ensure_tool(self, package: str) -> tuple[bool, str]:
        """Install one of our own tools (e.g. bandit) on first use."""
        with self.lock:
            if package in self.tools:
                return True, ""
            command = [str(self.python), "-m", "pip", "install", "--disable-pip-version-check", package]
            code, output = _pip_install(command, self.workspace)
            if code == 0:
                self.tools.add(package)
            return code == 0, output


def project_environment(workspace: Path) -> _ProjectEnvironment:
    key = str(workspace.resolve())
    with _ENVIRONMENTS_LOCK:
        environment = _ENVIRONMENTS.get(key)
        if environment is None:
            environment = _ProjectEnvironment(workspace)
            _ENVIRONMENTS[key] = environment
        return environment


def _clean_environment() -> dict[str, str]:
    """Our environment without credentials: generated code must not see the API keys from .env."""
    return {k: v for k, v in os.environ.items() if not SECRET_NAME.search(k)}


def _text(output: str | bytes | None) -> str:
    return output.decode("utf-8", errors="replace") if isinstance(output, bytes) else output or ""


def run_in_project(command: list[str], cwd: Path, timeout: int = COMMAND_TIMEOUT) -> tuple[int | None, str]:
    env = {
        **_clean_environment(),
        "PYTHONUTF8": "1",
        "PYTHONPATH": str(cwd) + os.pathsep + os.environ.get("PYTHONPATH", ""),
    }
    try:
        proc = subprocess.run(
            command,
            cwd=cwd,
            env=env,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        return None, f"TIMEOUT after {timeout}s\n{_text(exc.stdout)}{_text(exc.stderr)}"
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def _count(pattern: str, output: str) -> int:
    match = re.search(pattern, output)
    return int(match.group(1)) if match else 0


def _trim(output: str) -> str:
    return output if len(output) <= MAX_REPORT_CHARS else output[-MAX_REPORT_CHARS:]


def run_task_checks(
    workspace: Workspace,
    task_id: str,
    test_file: str | None = None,
    environment: _ProjectEnvironment | None = None,
) -> dict:
    """Run ruff autofix, one task's tests (a file, or a folder for the whole suite), then ruff again.

    Files a parallel task is still writing are left out of the lint: they aren't this task's work.
    """
    target = test_file or task_test_path(task_id)
    try:
        target_path = workspace.resolve(target)
        if not target_path.exists():
            raise ValueError(f"test target {target!r} does not exist")
        environment = environment or project_environment(workspace.root)
        installed, install_output = environment.install()
        if not installed:
            return {
                "task_id": task_id,
                "stack": "python",
                "passed": 0,
                "failed": 1,
                "lint_issues": 0,
                "tests_clean": False,
                "lint_clean": False,
                "output": _trim(f"Dependency installation failed:\n{install_output}"),
            }

        lint = [str(environment.python), "-m", "ruff", "check", "."]
        for path in held_by_others(workspace.root, task_id):
            lint += ["--extend-exclude", path]
        fixer_code, fixer_output = run_in_project([*lint, "--fix"], workspace.root)
        pytest_code, pytest_output = run_in_project(
            [str(environment.python), "-m", "pytest", "-q", "--tb=short", target], workspace.root
        )
        lint_code, lint_output = run_in_project(lint, workspace.root)
        passed = _count(r"(\d+) passed", pytest_output)
        failed = _count(r"(\d+) failed", pytest_output) + _count(r"(\d+) error", pytest_output)
        tests_clean = pytest_code == 0 and passed > 0
        if pytest_code != 0 and failed == 0:
            failed = 1
        lint_issues = _count(r"Found (\d+) errors?", lint_output)
        if lint_code != 0 and lint_issues == 0:
            lint_issues = 1
        output = "\n\n".join(
            section
            for section in (
                f"ruff --fix (exit {fixer_code}):\n{fixer_output}" if fixer_output else "ruff --fix completed.",
                f"pytest {target} (exit {pytest_code}):\n{pytest_output}",
                f"ruff check (exit {lint_code}):\n{lint_output}" if lint_output else "ruff check clean.",
            )
        )
        return {
            "task_id": task_id,
            "stack": "python",
            "passed": passed,
            "failed": failed,
            "lint_issues": lint_issues,
            "tests_clean": tests_clean,
            "lint_clean": lint_code == 0,
            "output": _trim(output),
        }
    except NetworkDown:  # stop the run; reported as a failure, it would send a builder after a bug that isn't there
        raise
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        return {
            "task_id": task_id,
            "stack": "python",
            "passed": 0,
            "failed": 1,
            "lint_issues": 0,
            "tests_clean": False,
            "lint_clean": False,
            "output": f"Quality runner error: {exc}",
        }


def scan_security(workspace: Workspace) -> str:
    """bandit's report on the application code (tests are full of asserts it would flag)."""
    environment = project_environment(workspace.root)
    installed, output = environment.ensure_tool("bandit")
    if not installed:
        return f"The scanner could not be installed: {output[-500:]}"
    command = [str(environment.python), "-m", "bandit", "-q", "-r", ".", "-x", "./tests"]
    code, output = run_in_project(command, workspace.root)
    if code is None:
        return "The scanner timed out."
    return _trim(output) if code else "bandit found no issues."

"""Who may write which file while tasks run in parallel.

A file belongs to the unfinished task that lists it or wrote it first. Another task that tries to
change it gets a tool error it can react to, so two builders can never overwrite each other.
Claims live in this process: after a restart, each task claims its files again when it continues.
"""

import threading
from pathlib import Path

from devteam.toolbox import ToolError

TEST_WRITER = "test_engineer"
SHARED_FILES = {"requirements.txt"}  # every builder may add its packages
QUALITY_SETTINGS = {"ruff.toml", ".ruff.toml"}  # changing them would silence the checks
TEST_SUPPORT = {"tests/conftest.py", "tests/__init__.py"}

_LOCK = threading.Lock()
_HOLDERS: dict[str, dict[str, str]] = {}  # workspace root -> {file: task id}


def claim(root: Path, task_id: str, files: list[str]) -> None:
    """Reserve `files` for a task. Files another task already holds keep their holder."""
    with _LOCK:
        holders = _HOLDERS.setdefault(str(root), {})
        for path in files:
            if path not in SHARED_FILES:
                holders.setdefault(path, task_id)


def release(root: Path, task_id: str) -> None:
    with _LOCK:
        holders = _HOLDERS.get(str(root), {})
        for path in [p for p, holder in holders.items() if holder == task_id]:
            del holders[path]


def held_by_others(root: Path, task_id: str) -> list[str]:
    """Files that other unfinished tasks are working on (left out of this task's lint)."""
    with _LOCK:
        return sorted(p for p, holder in _HOLDERS.get(str(root), {}).items() if holder != task_id)


class TaskGuard:
    """Checks every file an agent wants to write while it works on one task."""

    def __init__(self, root: Path, task: dict, agent: str):
        self.root, self.task_id, self.agent = root, task["id"], agent
        self.test_target = task.get("test_file") or ""

    def __call__(self, path: str) -> None:
        """Raise ToolError if this agent may not write `path`; otherwise claim it for the task."""
        if path in QUALITY_SETTINGS:
            raise ToolError(f"{path} holds the project's quality rules; fix the code instead")
        is_test = path.startswith("tests/")
        if self.agent == TEST_WRITER:
            allowed = path == self.test_target or path in TEST_SUPPORT or (is_test and self.test_target == "tests")
            if not allowed:
                raise ToolError(f"you may only write {self.test_target or 'test files'}, not {path}")
        elif is_test:
            raise ToolError("tests are read-only for you; if one is wrong, say so in handoff_notes with the reason")
        if path in SHARED_FILES:
            return
        with _LOCK:
            holder = _HOLDERS.setdefault(str(self.root), {}).setdefault(path, self.task_id)
        if holder != self.task_id:
            raise ToolError(f"{path} is being changed by task {holder} right now; do your task without changing it")

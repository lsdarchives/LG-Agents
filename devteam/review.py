"""Review stage helpers: what reviewers are shown, and how their findings become fix tasks.

Reviewers judge; this module decides. Which severities block a release, who has to fix a finding
and what that task looks like are plain rules here, not something a model chooses.
"""

import difflib
import json
from collections import defaultdict
from pathlib import Path

from devteam.config import MAX_DIFF_CHARS
from devteam.tasks import BUILDERS, DEFAULT_BUILDER, owner_of
from devteam.toolbox import Workspace
from devteam.toolbox.workspace import SKIP_DIRS

# agent -> (artifact it produces, key of its list, severities that must be fixed)
REVIEWERS = {
    "code_reviewer": ("review.json", "issues", {"blocker", "major"}),
    "security_reviewer": ("security_report.json", "findings", {"high", "medium"}),
    "accessibility_reviewer": ("a11y_report.json", "findings", {"high", "medium"}),
}
UI_FILES = {".html", ".css", ".jsx", ".tsx", ".vue", ".svelte"}
FULL_SUITE = "tests"  # test target of fix tasks: a fix must not break any other task


def project_files(ws: Workspace) -> dict[str, str]:
    """path -> text of every project file, application code first, then tests."""
    files = {}
    for path in ws.root.rglob("*"):
        relative = path.relative_to(ws.root)
        if not path.is_file() or any(part in SKIP_DIRS for part in relative.parts):
            continue
        try:
            files[relative.as_posix()] = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:  # images, databases, saved models
            continue
    return dict(sorted(files.items(), key=lambda item: (item[0].startswith("tests/"), item[0])))


def has_ui(files: dict[str, str], profiles: list[dict]) -> bool:
    """Does the project have a user interface to check? Static mockups from the design don't count."""
    if any(profile.get("kind") in {"frontend", "mobile"} for profile in profiles):
        return True
    return any(Path(path).suffix in UI_FILES and not path.startswith("mockups/") for path in files)


def render_diff(files: dict[str, str], reviewed: dict[str, str]) -> str:
    """The changes since the last review: new files with line numbers, changed files as a diff.

    Capped at MAX_DIFF_CHARS so the prompt fits the provider's per-minute token limit. Files that
    don't fit are named, so the reviewer can open them with view_file.
    """
    sections, omitted, used = [], [], 0
    for path, text in files.items():
        if reviewed.get(path) == text:
            continue
        if path in reviewed:
            lines = difflib.unified_diff(reviewed[path].splitlines(), text.splitlines(), path, path, lineterm="")
            section = "\n".join(lines)
        else:
            numbered = "\n".join(f"{n:>4} | {line}" for n, line in enumerate(text.splitlines(), start=1))
            section = f"[{path}: new file]\n{numbered}"
        if used + len(section) > MAX_DIFF_CHARS:
            omitted.append(path)
            continue
        sections.append(section)
        used += len(section)
    if omitted:
        sections.append(f"Not shown here, open them with view_file: {', '.join(omitted)}")
    return "\n\n".join(sections) or "(no changes since the last review)"


def load_reviewed(path: Path) -> dict[str, str]:
    """The project files as they were at the last review ({} before the first one)."""
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def save_reviewed(path: Path, files: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(files, ensure_ascii=False), encoding="utf-8")


def blocking_findings(reviews: dict[str, dict]) -> list[dict]:
    """Every finding that must be fixed. A reviewer that rejects without saying why still blocks."""
    found = []
    for reviewer, (_, key, blocking) in REVIEWERS.items():
        review = reviews.get(reviewer) or {}
        listed = [item for item in review.get(key) or [] if isinstance(item, dict)]
        serious = [item for item in listed if str(item.get("severity", "")).lower() in blocking]
        if not serious and not listed and review.get("verdict") in {"request_changes", "fail"}:
            serious = [{"severity": "major", "problem": "rejected without listing a finding"}]
        found += [{**item, "reviewer": reviewer} for item in serious]
    return found


def _normalize(path: object) -> str:
    return str(path or "").replace("\\", "/").removeprefix("./")


def _owner(finding: dict, board: list[dict]) -> tuple[str, str | None]:
    """(agent that fixes it, stack). Whoever's task contains the file, else the owner the reviewer named."""
    path = _normalize(finding.get("file"))
    task = next((t for t in board if path and path in t.get("files", [])), None)
    if path.startswith("tests/"):  # builders may not edit tests
        return "test_engineer", None
    if task:
        return owner_of(task), task.get("stack")
    named = finding.get("owner")
    return (named if named in BUILDERS else DEFAULT_BUILDER), None


def fix_task(task_id: str, owner: str, title: str, files: list[str], problems: object, stack: str | None) -> dict:
    """A task that skips test writing: the owner gets the problems as its diagnosis."""
    return {
        "id": task_id,
        "title": title,
        "owner_role": owner,
        "kind": "fix",
        "stack": stack,
        "files": files,
        "depends_on": [],
        "acceptance": [],
        "test_file": FULL_SUITE,
        "diagnosis": json.dumps(problems, indent=2, ensure_ascii=False) if not isinstance(problems, str) else problems,
        "status": "todo",
    }


def fix_tasks(findings: list[dict], board: list[dict], round_number: int) -> list[dict]:
    """One fix task per owner, so one agent handles all its findings in a single activation."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    stacks: dict[str, str | None] = {}
    for finding in findings:
        owner, stack = _owner(finding, board)
        grouped[owner].append(finding)
        stacks[owner] = stacks.get(owner) or stack
    default_stack = next((t.get("stack") for t in board if t.get("stack")), None)
    tasks = []
    for number, (owner, problems) in enumerate(grouped.items(), start=1):
        files = list(dict.fromkeys(_normalize(p.get("file")) for p in problems if p.get("file")))
        title = f"Fix {len(problems)} review finding{'s' if len(problems) > 1 else ''}"
        tasks.append(
            fix_task(f"R{round_number}-{number}", owner, title, files, problems, stacks[owner] or default_stack)
        )
    return tasks


def describe_findings(findings: list[dict]) -> str:
    return "; ".join(
        f"{f.get('severity', '?')} in {_normalize(f.get('file')) or 'the project'}: "
        f"{f.get('issue') or f.get('problem') or 'no description'}"
        for f in findings
    )

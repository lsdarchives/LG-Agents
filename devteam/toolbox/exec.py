"""run_command: a few development programs, run in the project's own environment.

The allow-list comes from the stack profile's commands plus our scanner. There is no shell, so
pipes and redirects mean nothing here; they are refused with a clear message instead of being passed
on as odd arguments. This limits mistakes. It is not isolation: generated code still runs locally.
"""

import re
import shlex

from devteam.toolbox.workspace import NO_OUTPUT, ToolError, Workspace, _trim

SCANNERS = {"bandit"}
PROFILE_COMMANDS = ("test", "lint", "format", "build", "smoke")  # not `run`: a server never returns
SHELL_SYNTAX = re.compile(r"[;&|<>`\n]|\$\(")
# Words that change a real environment. Infrastructure is written and validated, never applied.
FORBIDDEN_WORDS = {"apply", "deploy", "destroy", "publish", "push", "login", "up"}
# `python -c` source that starts other programs would get around the allow-list.
STARTS_PROGRAMS = re.compile(r"\b(subprocess|os\.(system|popen|exec\w*|spawn\w*|startfile)|pty)\b|__import__")


def allowed_programs(profile: dict | None) -> set[str]:
    """First word of each command in the profile, plus the scanners."""
    commands = [(profile or {}).get(name) or "" for name in PROFILE_COMMANDS]
    return {command.split()[0] for command in commands if command.split()} | SCANNERS


def parse_command(cmd: str, profile: dict | None) -> list[str]:
    """Split `cmd` into arguments, or raise ToolError if it isn't allowed."""
    try:
        words = shlex.split(cmd)
    except ValueError as exc:
        raise ToolError(f"cannot parse the command: {exc}") from exc
    if not words:
        raise ToolError("command is empty")
    allowed = allowed_programs(profile)
    if words[0] not in allowed:
        raise ToolError(f"{words[0]!r} is not allowed; use one of {sorted(allowed)}")
    inline = words.index("-c") + 1 if words[0] == "python" and "-c" in words else None
    for position, word in enumerate(words[1:], start=1):
        if position == inline:  # Python source, not a path or shell syntax
            if STARTS_PROGRAMS.search(word):
                raise ToolError("inline Python may not start other programs; use run_command for allowed ones")
            continue
        if SHELL_SYNTAX.search(word):
            raise ToolError("pipes, redirects and chained commands are not supported; run one command")
        if word.lower() in FORBIDDEN_WORDS:
            raise ToolError(f"{word!r} is never allowed: write and validate only, do not change real environments")
        if ".." in re.split(r"[\\/]", word) or re.match(r"^([A-Za-z]:)?[\\/]", word):
            raise ToolError(f"{word!r} points outside the project; use paths relative to the project root")
    return words


def run_command(ws: Workspace, cmd: str, stack: str | None = None) -> str:
    """Run one allowed command and return its exit code and output."""
    from devteam.artifacts import stack_profile  # these modules import toolbox
    from devteam.qa import project_environment, run_in_project

    words = parse_command(cmd, stack_profile(stack))
    environment = project_environment(ws.root)
    installed, output = environment.install()
    if installed and words[0] in SCANNERS:
        installed, output = environment.ensure_tool(words[0])
    if not installed:
        raise ToolError(f"dependency installation failed: {output[-1500:]}")
    program = [str(environment.python)] if words[0] == "python" else [str(environment.python), "-m", words[0]]
    code, output = run_in_project([*program, *words[1:]], ws.root)
    status = "TIMEOUT" if code is None else f"exit {code}"
    return _trim(f"[{status}]\n{output or NO_OUTPUT}")

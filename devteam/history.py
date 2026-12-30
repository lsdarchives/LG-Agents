"""Keep an agent's conversation small enough for the provider's per-request limit.

Only the copy that is sent gets shorter; the agent loop keeps the full history. The oldest tool
rounds become one line each in an "already done" note. Whole rounds are replaced, because a
placeholder such as "[trimmed]" inside an old create_file call can be copied into a real file.
"""

import json

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

PREFIX = 2  # the system prompt and the agent's inputs always stay first
SECTION = "\n\n## "  # how render_inputs separates the inputs


def size(messages: list[BaseMessage]) -> int:
    """Characters in the messages, including tool-call arguments."""
    calls = sum(len(json.dumps(c["args"])) for m in messages if isinstance(m, AIMessage) for c in m.tool_calls)
    return calls + sum(len(m.text) for m in messages)


def short_args(args: dict, limit: int = 80) -> str:
    """One-line summary of tool arguments: the path first, because long content cuts off the rest."""
    parts = []
    for key, value in sorted(args.items(), key=lambda item: item[0] != "path"):
        text = str(value).replace("\n", " ")
        parts.append(f"{key}={text[:40] + '...' if len(text) > 40 else text!r}")
    line = ", ".join(parts)
    return line if len(line) <= limit else line[: limit - 3] + "..."


def _rounds(messages: list[BaseMessage]) -> list[list[BaseMessage]]:
    """Group messages so a tool call always stays together with its answers."""
    rounds: list[list[BaseMessage]] = []
    for message in messages:
        if isinstance(message, ToolMessage) and rounds:
            rounds[-1].append(message)
        else:
            rounds.append([message])
    return rounds


def _describe(group: list[BaseMessage]) -> list[str]:
    calls = {c["id"]: c for m in group if isinstance(m, AIMessage) for c in m.tool_calls}
    lines = []
    for message in group:
        if isinstance(message, ToolMessage) and message.tool_call_id in calls:
            call = calls[message.tool_call_id]
            first = (message.text.splitlines() or [""])[0][:120]
            lines.append(f"- {call['name']}({short_args(call['args'])}) -> {first}")
    return lines


def _shorten_inputs(message: BaseMessage, excess: int) -> BaseMessage:
    """Cut the end of the longest input section. Last resort, when the inputs alone are too long."""
    sections = message.text.split(SECTION)
    longest = max(range(len(sections)), key=lambda i: len(sections[i]))
    note = "\n[... cut to fit the request limit; open the file or artifact for the rest]"
    keep = max(500, len(sections[longest]) - excess - len(note))
    if keep + len(note) < len(sections[longest]):
        sections[longest] = sections[longest][:keep] + note
    return HumanMessage(SECTION.join(sections))


def fit(messages: list[BaseMessage], limit: int) -> list[BaseMessage]:
    """Return `messages`, shortened to about `limit` characters if they are longer."""
    if size(messages) <= limit:
        return messages
    prefix, rounds = messages[:PREFIX], _rounds(messages[PREFIX:])
    done: list[str] = []

    def assembled() -> list[BaseMessage]:
        note = [HumanMessage("Already done in this activation (older steps, shortened):\n" + "\n".join(done))] if done else []
        return [*prefix, *note, *(m for group in rounds for m in group)]

    while len(rounds) > 1 and size(assembled()) > limit:
        done += _describe(rounds.pop(0))
    excess = size(assembled()) - limit
    if excess > 0 and len(prefix) == PREFIX:
        prefix = [prefix[0], _shorten_inputs(prefix[1], excess)]
    return assembled()

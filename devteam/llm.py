"""v2 model access: get_llm(tier) is the only place chat models are created."""

import json
import re
import threading
import time
import uuid
from functools import cache
from typing import Literal

import groq
import httpx
from dotenv import load_dotenv
from langchain_core.exceptions import ModelRateLimitError
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from devteam.config import (
    MAX_CONCURRENT_REQUESTS,
    MAX_TOOL_CALL_RETRIES,
    MODEL_TIERS,
    PROVIDER,
    REQUEST_TIMEOUT,
    RETRY_WAITS,
)

Tier = Literal["strong", "fast"]

TOOL_CALL_NOTE = (
    "Your last tool call was rejected because its arguments were not valid JSON. Send it again with "
    "the arguments as one valid JSON object; for a tool without arguments, use {}."
)


def model_name(tier: Tier) -> str:
    return MODEL_TIERS[PROVIDER][tier]


@cache
def get_llm(tier: Tier):
    """Create one chat model per tier (cached). Library retries are off; invoke() retries."""
    load_dotenv()  # reads GROQ_API_KEY / GOOGLE_API_KEY from .env
    if PROVIDER == "groq":
        return ChatGroq(
            model=model_name(tier),
            temperature=0.2,
            reasoning_effort="low",
            timeout=REQUEST_TIMEOUT,
            max_retries=0,
        )
    return ChatGoogleGenerativeAI(
        model=model_name(tier),
        temperature=0.2,
        thinking_level="low",
        timeout=REQUEST_TIMEOUT,
        max_retries=0,
    )


class DailyQuotaUsedUp(RuntimeError):
    """The provider's requests or tokens for today are gone; the run can continue once they are back."""


class PromptTooLarge(RuntimeError):
    """The provider refused the request for its size; the same request can never succeed."""


def _is_too_large(exc: Exception) -> bool:
    return getattr(exc, "status_code", None) == 413 or "Request too large" in str(exc)


def _should_retry(exc: Exception) -> bool:
    """True for problems that pass: 429 quota, 5xx or overloaded servers, and a lost connection."""
    if isinstance(exc, (groq.APIConnectionError, groq.InternalServerError, httpx.TransportError)):
        return True
    text = str(exc)
    return isinstance(exc, ModelRateLimitError) or any(
        code in text for code in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE")
    )


def _is_daily_quota(exc: Exception) -> bool:
    """True if the 429 is a per-day cap: waiting seconds won't help."""
    return "PerDay" in str(exc) or "per day" in str(exc).lower()


def invoke(tier: Tier, system: str, user: str) -> str:
    """Send one system + user message to the tier's model, retrying 429/503. Returns reply text."""
    messages = [SystemMessage(system), HumanMessage(user)]
    return invoke_messages(get_llm(tier), messages, tier).text


def _tool_use_error(exc: Exception) -> dict | None:
    """Groq's error details if it rejected the model's tool call (400 tool_use_failed), else None."""
    body = getattr(exc, "body", None)
    error = body.get("error", body) if isinstance(body, dict) else None
    return error if isinstance(error, dict) and error.get("code") == "tool_use_failed" else None


def _recover_phantom_tool_call(exc: Exception, tool_names: set[str]) -> AIMessage | None:
    """Groq + GPT-OSS sometimes sends its final JSON answer as a call to a tool that doesn't exist
    (e.g. "json"); Groq rejects it with 400 tool_use_failed. The rejected call's arguments ARE the
    intended answer, so return them as a plain text reply. Calls to real tools are not recovered
    here; invoke_messages asks for those again."""
    error = _tool_use_error(exc)
    if error is None:
        return None
    raw = error.get("failed_generation") or ""
    try:
        generation = json.loads(raw)
        name = generation.get("name") if isinstance(generation, dict) else None
        content = json.dumps(generation.get("arguments", generation)) if name else None
    except json.JSONDecodeError:
        # e.g. two JSON objects inside "arguments": keep the raw text; parse_result finds the result.
        match = re.match(r'\s*\{\s*"name"\s*:\s*"([^"]+)"', raw)
        name, content = (match.group(1), raw) if match else (None, None)
    if not name or name in tool_names:
        return None
    print(f"  [llm] recovered final answer sent as phantom tool {name!r}")
    return AIMessage(content=content)


def _repair_empty_arguments(exc: Exception, tool_names: set[str]) -> AIMessage | None:
    """GPT-OSS often can't write "no arguments": for run_tests it sends {""} instead of {}, every time
    it is asked. If a rejected call names a real tool and its arguments hold nothing but brackets
    and quotes, the intent is clear: return it as a proper call with {}."""
    error = _tool_use_error(exc)
    if error is None:
        return None
    pattern = r'\s*\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:[\s{}"]*'
    match = re.fullmatch(pattern, error.get("failed_generation") or "")
    if not match or match.group(1) not in tool_names:
        return None
    print(f"  [llm] repaired empty arguments for {match.group(1)}")
    call = {"name": match.group(1), "args": {}, "id": f"call_{uuid.uuid4().hex[:12]}"}
    return AIMessage(content="", tool_calls=[call])


@cache
def _slots(tier: Tier) -> threading.Semaphore:
    """Limits requests per model. Without it, parallel tasks use up each other's rate-limit retries."""
    return threading.Semaphore(MAX_CONCURRENT_REQUESTS)


def _suggested_wait(exc: Exception) -> float:
    """Seconds from the provider's "Please try again in 12.3s" (or "1m5s"), else 0."""
    match = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", str(exc))
    return int(match.group(1) or 0) * 60 + float(match.group(2)) + 1 if match else 0


def invoke_messages(
    model: Runnable, messages: list[BaseMessage], tier: Tier, tool_names: set[str] | None = None
) -> AIMessage:
    """Invoke any chat model (e.g. one with tools bound), a limited number at a time per model."""
    with _slots(tier):
        return _invoke_with_retries(model, messages, tier, tool_names or set())


def _invoke_with_retries(
    model: Runnable, messages: list[BaseMessage], tier: Tier, names: set[str]
) -> AIMessage:
    """Invoke with the retries each kind of error deserves.

    429, 5xx and connection errors are retried after RETRY_WAITS. A rejected, malformed tool call is asked for again at
    once, up to MAX_TOOL_CALL_RETRIES times; the two limits are counted separately.
    `names` are the tools bound to `model`; a call to any other name is treated as text.
    """
    request = messages
    attempt = 0  # RETRY_WAITS used
    tool_retries = 0
    while True:
        try:
            return model.invoke(request)
        except Exception as exc:
            recovered = _recover_phantom_tool_call(exc, names) or _repair_empty_arguments(exc, names)
            if recovered is not None:
                return recovered
            # Before _should_retry: the rejected text may itself contain "429" or "503".
            if _tool_use_error(exc) is not None:
                if tool_retries == MAX_TOOL_CALL_RETRIES:
                    raise RuntimeError(
                        f"{model_name(tier)} still sent a malformed tool call after "
                        f"{MAX_TOOL_CALL_RETRIES} retries. Last error: {exc}"
                    ) from exc
                tool_retries += 1
                print(f"  [retry] malformed tool call: asking again ({tool_retries}/{MAX_TOOL_CALL_RETRIES})")
                # A new list: the correction must not stay in the agent's own history.
                request = [*messages, HumanMessage(TOOL_CALL_NOTE)]
                continue
            if _is_too_large(exc):
                raise PromptTooLarge(str(exc)) from exc
            if not _should_retry(exc):
                raise
            if _is_daily_quota(exc):
                raise DailyQuotaUsedUp(
                    f"Daily quota for {model_name(tier)} is used up; switch PROVIDER or "
                    "MODEL_TIERS in devteam/config.py, or wait for the reset."
                ) from exc
            if attempt == len(RETRY_WAITS):
                raise RuntimeError(
                    f"Still rate-limited, overloaded or unreachable after {len(RETRY_WAITS)} retries. "
                    f"Last error: {exc}"
                ) from exc
            wait = max(RETRY_WAITS[attempt], round(_suggested_wait(exc)))
            print(f"  [retry] {type(exc).__name__}: waiting {wait}s ({attempt + 1}/{len(RETRY_WAITS)})")
            time.sleep(wait)
            attempt += 1

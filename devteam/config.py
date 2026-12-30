"""v2 settings: provider, model tiers and retry policy. Models are named here and nowhere else."""

from pathlib import Path

# Switch provider here only: "groq" (primary) or "gemini" (fallback).
PROVIDER = "groq"

# agents.yaml says `model_tier: strong | fast`; this maps a tier to a real model per provider.
MODEL_TIERS = {
    "groq": {"strong": "openai/gpt-oss-120b", "fast": "openai/gpt-oss-20b"},
    "gemini": {"strong": "gemini-3.5-flash", "fast": "gemini-3.5-flash"},
}

RETRY_WAITS = [10, 20, 40]  # seconds to wait after each 429/503 before giving up
MAX_FILE_REMINDERS = 2  # times an agent that stops early is told which files of its task are missing
MAX_TOOL_CALL_RETRIES = 2  # immediate re-asks when the provider rejects a malformed tool call
REQUEST_TIMEOUT = 120  # seconds per LLM request
# Characters per request. Groq's free tier refuses requests over 8,000 tokens, counting tool schemas
# and the reply. If one is still refused as too large, the next (smaller) size is tried.
PROMPT_LIMITS = [20_000, 14_000, 10_000]

REPO_ROOT = Path(__file__).resolve().parent.parent
AGENTS_FILE = REPO_ROOT / "agents.yaml"
STACKS_FILE = REPO_ROOT / "stacks.yaml"

# Where each run lives: project files in workspace/<run_id>/, logs + events in runs/<run_id>/.
WORKSPACE_ROOT = REPO_ROOT / "workspace"
RUNS_ROOT = REPO_ROOT / "runs"
CHECKPOINT_DB = RUNS_ROOT / "checkpoints.sqlite"  # SQLite checkpointer: resume a run by its id

# Hard limits (autonomous routing can loop forever without them).
RECURSION_LIMIT = 200  # LangGraph super-steps per invoke
MAX_ACTIVATIONS = 60  # agent activations per run
MAX_FIX_LOOPS = 4  # debugger -> fix -> qa rounds per task
MAX_REVIEW_ROUNDS = 2
MAX_OPS_ATTEMPTS = 2  # devops activations to get a clean install working
MAX_REGRESSION_FIXES = 2  # fix tasks for tests that pass alone but fail together
MAX_DIFF_CHARS = 10_000  # code shown to a reviewer; keeps the prompt under Groq's 8K tokens/minute
MAX_BLOCKED_CYCLES = 3  # blocked -> answer cycles per task
MAX_PARALLEL_BUILDERS = 2  # tasks built at the same time
MAX_TASK_ACTIVATIONS = 20  # reserved per task, so parallel tasks can't exceed MAX_ACTIVATIONS together
MIN_TASK_ACTIVATIONS = 3  # test_engineer, builder, qa_runner: less than this can't finish a task
MAX_CONCURRENT_REQUESTS = 1  # per model; parallel tasks share one tokens-per-minute limit

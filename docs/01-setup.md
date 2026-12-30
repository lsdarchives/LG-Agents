# Setup

All commands run from the repo root in PowerShell.

## 1. Python version

Use **Python 3.14** (3.11+ works in principle).

Don't use 3.15 yet. `zstandard`, which langgraph's dependencies pull in, has no prebuilt wheel
for it, so pip tries to compile it and fails with
*"Microsoft Visual C++ 14.0 or greater is required"*.

```powershell
py -0p        # list installed Pythons
```

## 2. Virtual environment + dependencies

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Always call the venv's Python explicitly (`.venv\Scripts\python ...`), or activate it first
with `.venv\Scripts\Activate.ps1`.

## 3. API keys (`.env`)

Create `.env` in the repo root (it is gitignored, so never commit it):

```
GROQ_API_KEY=...          # required: primary provider (Groq), from console.groq.com
GOOGLE_API_KEY=...        # optional: Gemini fallback, from Google AI Studio
```

Limits measured on a free Groq key in December 2026, for each model: 100 requests per day (they come back one
by one, about every 15 minutes) and 8,000 tokens per minute. Your key may differ: Groq sends the current values in
the `x-ratelimit-*` headers of every reply.

## 4. Checks per step

| Step | Check | Command / how |
|---|---|---|
| 1 | State imports cleanly | `.venv\Scripts\python -c "from devteam.state import DevState"` |
| 2 | Good code passes, bad fails, infinite loop times out | Run the **Try it** block in [LEARNING.md](LEARNING.md#step-2-the-test-and-lint-tools) |
| 3 | Architect writes a spec, test writer writes tests; tests pass against a known-good solution | Run the **Check** block in [LEARNING.md](LEARNING.md#step-3-architect--test-writer-standalone) with `.venv\Scripts\python -X utf8` |
| 4 | Coder's `solution.py` passes the test writer's tests and lints clean | Run the **Check** block in [LEARNING.md](LEARNING.md#step-4-coder-standalone) with `.venv\Scripts\python -X utf8` |
| 5 | Compile the linear graph | `.venv\Scripts\python -c "from devteam.graph import graph; print(sorted(graph.get_graph().nodes))"` (full LLM pass requires `.env`; invoke with a complete initial state) |
| 6 | Failed checks reach debugger and retry | Run a hard task such as the CSV parser from [03-tasks.md](03-tasks.md); inspect the node prints for `run_checks → debugger → coder → run_checks`. Requires `.env`. |
| 7 | Capped run retains best candidate and logs iterations | Temporarily set `MAX_ITERATIONS = 1`, run a task that fails its first check, then inspect final `status`, `best_score`, and `runs/<run_id>/iteration-01/` (solution, tests, diagnosis, pytest, ruff). Restore the cap to 5. Requires `.env`. |
| 8 | Test-blame route is limited to one rewrite | Run the route-guard command in [LEARNING.md](LEARNING.md#step-8-test-blame-route); a full test rewrite requires `.env`. |
| 9 | CLI runs a task and saves the selected solution | `.venv\Scripts\python main.py "Write a function that merges overlapping intervals"` (requires `.env`; see [LEARNING.md](LEARNING.md#step-9-cli)) |
| 10 | CLI records MLflow traces and task metrics | Install optional MLflow, run `.venv\Scripts\python main.py --trace "Write a function that merges overlapping intervals"`, then open the UI with `.venv\Scripts\mlflow ui`. See [05-tracing.md](05-tracing.md). |

### v2 checks

See [06-v2-guide.md](06-v2-guide.md) for each step's walkthrough.

| Step | Check | Command / how |
|---|---|---|
| 11 | agents.yaml validates; three agents reply with a valid result block | `.venv\Scripts\python -m devteam.registry` (no API calls), then `.venv\Scripts\python -X utf8 -m checks.step11` (requires `.env`; expect `step 11 check: PASS`) |
| 12 | Workspace tools refuse escapes and bad edits; agents write artifacts with tools | `.venv\Scripts\python -m pytest checks -q` (no API calls), then `.venv\Scripts\python -X utf8 -m checks.phase01` (requires `.env`; expect `phase 1 check: PASS`; artifacts in `workspace/check-phase01/.devteam/`) |
| 13 | Team state, resumable runs, valid event log | `.venv\Scripts\python -m pytest checks -q`, then `.venv\Scripts\python -X utf8 -m checks.phase02` (requires `.env`; kills after 2 agents, resumes planning to the approval checkpoint; expect `phase 2 check: PASS`; events in `runs/<run_id>/events.jsonl`) |
| 14 | Tech Lead routes the planning team through validated handoffs and LangGraph `Command` | `.venv\Scripts\python -m pytest checks -q`, then `.venv\Scripts\python -X utf8 -m checks.phase03` (requires `.env`; expect `phase 3 check: PASS`; route and artifacts are saved under `runs/` and `workspace/`) |
| 14b | Replay a saved run in the Phaser office, offline from the LLM | Open `office/index.html`, click **Load sample**, then load `runs/<run_id>/events.jsonl` with **Open events.jsonl** |
| 15 | Completed plans pause for approval; stream events live and approve, reject, or edit the task board | Run `.venv\Scripts\python -m server`, open `http://127.0.0.1:8000`, then start a request; the meeting room accepts task-board edits. CLI approval remains available with `devteam.team_graph --approve-plan <run_id>` or `--reject-plan <run_id>` |
| 16 | Each approved task is tested first, built, checked for real and fixed within limits | `.venv\Scripts\python -m pytest checks -q`, then `.venv\Scripts\python -X utf8 -m checks.phase04` (requires `.env`; expect `phase 4 check: PASS`). If it stops at a limit, continue with `.venv\Scripts\python -X utf8 -m checks.phase04 <run_id>` |
| 17 | Advisors, builder choice, plan rules, blocked agents, allowed commands | `.venv\Scripts\python -m pytest checks/test_step17.py checks/test_exec.py -q` |
| 18 | Whole-project checks, reviews, findings become fix tasks, request size limit | `.venv\Scripts\python -m pytest checks/test_step18.py checks/test_history.py -q` |
| 19 | Independent tasks really run at the same time and can't overwrite each other's files | `.venv\Scripts\python -m pytest checks/test_step19.py -q` |
| 19b | The office's numbers match the engine's state | `.venv\Scripts\python -m pytest checks/test_office_stats.py -q` (needs Node.js), then run `.venv\Scripts\python -m server` and open `http://127.0.0.1:8000/?run=<run_id>` |
| 20 | Pinned versions, clean install, smoke check, README | `.venv\Scripts\python -m pytest checks/test_step20.py -q` |
| 21, 22 | Docker sandbox and services | Not built yet; needs Docker |
| 23 | Designers and accessibility review only when needed; the cloud engineer can't deploy | `.venv\Scripts\python -m pytest checks/test_step23.py -q` |
| 24 | The evaluation pauses, continues and reports what was measured | `.venv\Scripts\python -m pytest checks/test_evaluate.py -q`, then `.venv\Scripts\python -X utf8 -m checks.evaluate --list` and `.venv\Scripts\python -X utf8 -m checks.evaluate salon` (requires `.env`; one app can take more than one day of a free tier) |

Lint the project code itself:

```powershell
.venv\Scripts\python -m ruff check devteam
```

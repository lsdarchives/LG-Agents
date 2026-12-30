r"""Step 24: build the target apps with the real team and record the results.

Run: .venv\Scripts\python -X utf8 -m checks.evaluate --list         (what there is, and its state)
     .venv\Scripts\python -X utf8 -m checks.evaluate salon sales    (build these apps, one by one)
     .venv\Scripts\python -X utf8 -m checks.evaluate                (every app that isn't finished)
     .venv\Scripts\python -X utf8 -m checks.evaluate --again salon  (build it once more, from scratch)

One app is roughly 60-150 model requests, so a free-tier limit of 100 per day stops it halfway. That
is normal: the run is saved, and the same command continues it later where it stopped. Plans are
approved automatically. Results go to docs/07-RESULTS_v2.md.
"""

import argparse
import json
import sys
from datetime import datetime
from itertools import pairwise
from pathlib import Path

import yaml

from devteam.config import MODEL_TIERS, RUNS_ROOT
from devteam.events import read_events
from devteam.llm import DailyQuotaUsedUp
from devteam.team_graph import respond_to_plan, resume, start

ROOT = Path(__file__).resolve().parent.parent
APPS_FILE = Path(__file__).with_name("target_apps.yaml")
RECORDS_FILE = RUNS_ROOT / "evaluation.json"
RESULTS_FILE = ROOT / "docs" / "07-RESULTS_v2.md"
LONGEST_STEP = 30 * 60  # seconds; a longer gap between two events means the run was paused
FINISHED = {"done", "partial"}


def load_apps() -> dict[str, dict]:
    return {app["id"]: app for app in yaml.safe_load(APPS_FILE.read_text(encoding="utf-8"))}


def load_records() -> dict[str, dict]:
    return json.loads(RECORDS_FILE.read_text(encoding="utf-8")) if RECORDS_FILE.is_file() else {}


def save_records(records: dict[str, dict]) -> None:
    RECORDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RECORDS_FILE.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")


def measure(state: dict, events: list[dict]) -> dict:
    """The numbers for one run, from its final state and its event log."""
    board = state["task_board"]
    times = [event["ts"] for event in events]
    gaps = [later - earlier for earlier, later in pairwise(times)]
    return {
        "status": state["status"],
        "reason": state["reason"],
        "tasks_done": sum(task.get("status") == "done" for task in board),
        "tasks": len(board),
        "first_try": sum(task.get("status") == "done" and not task.get("fix_loops") for task in board),
        "fix_loops": sum(int(task.get("fix_loops", 0)) for task in board),
        "review_rounds": state["review_rounds"],
        "activations": state["activations"],
        "tokens": sum(event.get("tokens") or 0 for event in events),
        "minutes": round(sum(gap for gap in gaps if gap < LONGEST_STEP) / 60, 1),
    }


def run_app(app: dict, record: dict) -> dict:
    """Start the app's run, or continue it, until it finishes or something stops it."""
    fresh = not record.get("run_id")
    run_id = record.get("run_id") or f"eval-{app['id']}-{datetime.now():%Y%m%d-%H%M%S}"
    record = {"run_id": run_id, "models": dict(MODEL_TIERS), **record, "date": f"{datetime.now():%Y-%m-%d}"}
    try:
        state = start(app["request"], run_id) if fresh else resume(run_id)
        if state["status"] == "awaiting_approval":
            state = respond_to_plan(run_id, "approve")
    except DailyQuotaUsedUp as exc:
        return {**record, "status": "paused", "reason": str(exc)}
    except Exception as exc:  # noqa: BLE001 - one broken run must not lose the results of the others
        return {**record, "status": "crashed", "reason": f"{type(exc).__name__}: {str(exc)[:300]}"}
    return {**record, **measure(state, read_events(RUNS_ROOT / run_id / "events.jsonl"))}


def _cell(text: object) -> str:
    return " ".join(str(text).split()).replace("|", "/")


def render_results(apps: dict[str, dict], records: dict[str, dict]) -> str:
    """The results page. Nothing here is written by hand, so it can't claim more than was measured."""
    finished = [r for r in records.values() if r.get("status") in FINISHED]
    passed = sum(r["status"] == "done" for r in finished)
    in_docker = sum(bool(app.get("needs_docker")) for app in apps.values())
    lines = [
        "# v2 results: the target apps",
        "",
        "Written by `python -m checks.evaluate`; do not edit it by hand. **Pass** means that every task passed its",
        "tests and lint, the reviews found nothing serious, and the project installs from scratch, passes its whole",
        "test suite and its smoke check there, and has a README. Everything else is a fail, with the reason.",
        "",
        f"**{passed} of {len(finished)} finished runs passed** ({len(apps)} target apps, {in_docker} of them need Docker).",
        "",
        "| App | Result | Tasks done | First try | Fix loops | Review rounds | Activations | Tokens | Minutes | Date |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    notes = []
    for app_id, app in apps.items():
        record = records.get(app_id) or {}
        status = record.get("status")
        name = f"{app['title']} (`{app_id}`)"
        if status in FINISHED:
            numbers = [f"{record['tasks_done']}/{record['tasks']}", record["first_try"], record["fix_loops"],
                       record["review_rounds"], record["activations"], f"{record['tokens']:,}", record["minutes"], record["date"]]
            lines.append(f"| {name} | {'pass' if status == 'done' else 'fail'} | " + " | ".join(map(str, numbers)) + " |")
        else:
            label = status or ("needs Docker" if app.get("needs_docker") else "not run yet")
            lines.append(f"| {name} | {label} |" + "  |" * 8)
        if status and status != "done":
            notes.append(f"- `{app_id}` ({status}, run `{record['run_id']}`): {_cell(record.get('reason', ''))}")
    if notes:
        lines += ["", "## What stopped the others", "", *notes]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the target apps and record the results.")
    parser.add_argument("apps", nargs="*", help="app ids (default: every app that isn't finished)")
    parser.add_argument("--list", action="store_true", help="show the apps and their state; runs nothing")
    parser.add_argument("--again", action="store_true", help="start the named apps from scratch")
    args = parser.parse_args(argv)
    apps, records = load_apps(), load_records()
    if unknown := [name for name in args.apps if name not in apps]:
        parser.error(f"unknown app: {', '.join(unknown)}; use {', '.join(apps)}")
    if args.again and not args.apps:
        parser.error("--again needs the ids of the apps to build again")
    if args.list:
        for app_id, app in apps.items():
            state = (records.get(app_id) or {}).get("status") or ("needs Docker" if app.get("needs_docker") else "not run yet")
            print(f"{app_id:<10} {state:<13} {app['title']}")
        return 0

    for app_id in args.apps or list(apps):
        app, record = apps[app_id], {} if args.again else records.get(app_id) or {}
        if app.get("needs_docker"):
            print(f"[evaluate] {app_id}: skipped, needs Docker")
            continue
        if record.get("status") in FINISHED:
            print(f"[evaluate] {app_id}: already finished ({record['status']}); use --again to rebuild it")
            continue
        print(f"[evaluate] {app_id}: {'continuing ' + record['run_id'] if record else 'starting'}")
        records[app_id] = run_app(app, record)
        save_records(records)
        RESULTS_FILE.write_text(render_results(apps, records), encoding="utf-8", newline="\n")
        print(f"[evaluate] {app_id}: {records[app_id]['status']}: {records[app_id]['reason']}")
        if records[app_id]["status"] == "paused":
            print("[evaluate] stopping: run the same command again when the daily limit has recovered")
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

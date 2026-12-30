# DevTeam Office

The Phaser office replays saved runs and can display a live planning run with human approval.

## Start a live run

From the repository root, start the local FastAPI server:

```powershell
.venv\Scripts\python -m server
```

Open `http://127.0.0.1:8000`, enter a project request, and choose **Start run**. Events stream into
the office as the planning agents work. When the task board is ready, the meeting room appears; edit
its JSON if needed, then approve or reject the plan. The server binds to localhost and writes the
usual event log and checkpoint for the run.

## Open the replay

1. With the server running, pick a run under **Saved run** (or open `http://127.0.0.1:8000/?run=<run id>`).
   Without it, open `index.html` and choose **Load sample**, or select a run's `events.jsonl` with **Open events.jsonl**.
2. Use Play, Pause, speed, and the timeline slider to inspect the run.

If you only want to view a saved run and the browser blocks the sample fetch when opened as a local
file, serve this folder over localhost:

```powershell
cd office
python -m http.server 8000
```

Then open `http://localhost:8000`. The pinned Phaser 3 script is loaded from cdnjs.

The viewer builds its rooms, desks, and avatars in code. It shows only agents named in the run;
handoffs use grid pathfinding and bubbles display each event's objective or result.

## The game layer

- **Team energy** is the run's activation budget (60). Every agent activation and every quality check uses one.
- **The clock** shows the time since the run started, at the current point of the timeline.
- **Lit desks** are agents that are working right now; with parallel tasks, several are lit at once.
- **Click a desk** (or a name in the table) for that agent's statistics and the documents and files it
  wrote. Opening a document needs the server, because it is read from the run's workspace folder.
- **The table** shows, per agent: tasks done, fix loops (failed checks of its tasks), the longest streak of
  tasks that passed their first check, activations, and tokens.

All numbers are computed in `stats.js` from the event log alone. `checks/test_office_stats.py` runs that
file with Node and compares it with the engine's own state, so the office can't drift from the truth.

Each event type has one visual: a jump (activated), a keyboard symbol (tool call), a sheet flying to the
planning room (document written), a bug or a check mark (tests), a question mark (blocked), a raised hand
(plan waiting for approval), a walk (handoff) and stars (finished). With the system setting "reduce
motion", nothing walks or shakes.

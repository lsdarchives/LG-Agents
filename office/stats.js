"use strict";

// Game statistics, computed only from a run's events. No drawing here, so the same code can be
// checked against the engine's own numbers (checks/test_office_stats.py runs it with Node).

const ENERGY = 60; // MAX_ACTIVATIONS in devteam/config.py
const FILE_TOOLS = new Set(["create_file", "edit_file"]);
const HELPERS = new Set(["test_engineer", "debugger", "qa_runner", "tech_lead"]);

function emptyStats() {
  return { activations: 0, tokens: 0, tasksDone: 0, fixLoops: 0, streak: 0, bestStreak: 0, artifacts: [], files: [] };
}

function filePath(arg) {
  const match = /path='([^']+)'/.exec(arg || "");
  return match && !match[1].endsWith("...") ? match[1] : null;
}

/** Statistics after the first `count` events (all of them by default). */
function computeStats(events, count = events.length) {
  const agents = {};
  const crews = {}; // task -> agents that worked on it
  const builders = {}; // task -> the builder working on it
  const failures = {}; // task -> failed checks so far
  const running = new Map(); // agent -> tasks (null: no task) of its unfinished activations
  const of = (name) => (agents[name] ||= emptyStats());
  let activations = 0;
  let tokens = 0;

  for (const event of events.slice(0, count)) {
    if (event.type === "activate") {
      const task = event.task ?? null;
      const open = running.get(event.agent) || [];
      const crashed = open.findIndex((other) => other === task || other === null);
      if (crashed >= 0) {
        // The same work starts again after a crash: the engine never counted the first attempt.
        open[crashed] = task;
      } else {
        open.push(task);
        activations += 1;
        of(event.agent).activations += 1;
      }
      running.set(event.agent, open);
      if (event.task) {
        (crews[event.task] ||= new Set()).add(event.agent);
        if (!HELPERS.has(event.agent)) builders[event.task] = event.agent;
      }
    } else if (event.type === "result") {
      of(event.agent).tokens += event.tokens || 0;
      tokens += event.tokens || 0;
      const task = event.task ?? null;
      const left = (running.get(event.agent) || []).filter((other) => other !== task);
      if (left.length) running.set(event.agent, left);
      else running.delete(event.agent);
    } else if (event.type === "artifact_written") {
      const mine = of(event.agent).artifacts;
      if (!mine.includes(event.name)) mine.push(event.name);
    } else if (event.type === "tool_call" && FILE_TOOLS.has(event.tool) && event.ok !== false) {
      const path = filePath(event.arg);
      if (path && !of(event.agent).files.includes(path)) of(event.agent).files.push(path);
    } else if (event.type === "tests") {
      // Quality checks are activations too, but the qa_runner logs no "activate" for them.
      activations += 1;
      of(event.agent).activations += 1;
      if (!event.task) continue; // a check of the whole project belongs to no single builder
      const builder = builders[event.task];
      if (event.failed > 0 || event.passed === 0 || event.lint_issues > 0) {
        failures[event.task] = (failures[event.task] || 0) + 1;
        if (builder) {
          of(builder).fixLoops += 1;
          of(builder).streak = 0;
        }
      } else {
        for (const name of crews[event.task] || []) of(name).tasksDone += 1;
        if (builder && !failures[event.task]) {
          of(builder).streak += 1;
          of(builder).bestStreak = Math.max(of(builder).bestStreak, of(builder).streak);
        }
      }
    } else if (event.type === "finish") {
      running.clear();
    }
  }
  const last = events[Math.min(count, events.length) - 1];
  return {
    agents,
    activations,
    tokens,
    energyLeft: Math.max(0, ENERGY - activations),
    energy: ENERGY,
    seconds: last ? last.t : 0,
    working: [...running.keys()],
  };
}

if (typeof module !== "undefined") module.exports = { computeStats, ENERGY };

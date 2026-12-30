"use strict";

const WORLD = { width: 1200, height: 720, cell: 32 };
const SYSTEM_TARGETS = new Set(["finish", "approval", "FINISH"]);
const ROOMS = {
  leadership: { x: 28, y: 34, w: 260, h: 330, title: "LEADERSHIP", color: 0x253d4b },
  planning: { x: 306, y: 34, w: 322, h: 330, title: "PLANNING", color: 0x293c50 },
  build: { x: 646, y: 34, w: 526, h: 330, title: "BUILD STUDIO", color: 0x30394d },
  quality: { x: 95, y: 384, w: 523, h: 300, title: "QUALITY LAB", color: 0x3c3547 },
  ops: { x: 636, y: 384, w: 536, h: 300, title: "OPS + DOCS", color: 0x3d3a31 },
};

let events = [];
let scene = null;
let cursor = -1;
let playbackToken = 0;
let speed = 1;
let runId = null; // known for saved and live runs from the local server; null for an opened file
let openDesk = null;
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function roomFor(agent) {
  if (["tech_lead", "product_manager", "project_manager"].includes(agent)) return "leadership";
  if (["architect", "api_designer", "ui_ux_designer"].includes(agent) || agent.includes("advisor")) return "planning";
  if (["test_engineer", "qa_runner", "debugger"].includes(agent) || agent.includes("reviewer")) return "quality";
  if (["devops", "docs_writer"].includes(agent)) return "ops";
  return "build";
}

function agentsIn(eventsToRead) {
  const names = new Set();
  for (const event of eventsToRead) {
    if (event.agent) names.add(event.agent);
    if (event.from) names.add(event.from);
    if (event.to && !SYSTEM_TARGETS.has(event.to)) names.add(event.to);
  }
  return [...names].filter((name) => !SYSTEM_TARGETS.has(name)).sort();
}

function parseEventFile(text) {
  const source = text.trim();
  if (!source) throw new Error("The selected file is empty.");
  try {
    const value = JSON.parse(source);
    if (Array.isArray(value)) return value;
    if (Array.isArray(value.events)) return value.events;
  } catch (_) {
    // JSONL is expected for normal event logs, so parse one line at a time below.
  }
  return source.split(/\r?\n/).filter(Boolean).map((line, index) => {
    try {
      return JSON.parse(line);
    } catch (error) {
      throw new Error(`Line ${index + 1} is not valid JSON: ${error.message}`);
    }
  });
}

function describe(event) {
  switch (event.type) {
    case "activate": return `${event.agent} started: ${event.objective || "work assignment"}`;
    case "handoff": return `${event.from} → ${event.to}: ${event.objective || "assignment"}`;
    case "tool_call": return `${event.agent} used ${event.tool}${event.arg ? ` — ${event.arg}` : ""}`;
    case "artifact_written": return `${event.agent} saved ${event.name}`;
    case "tests": return `${event.agent}: ${event.passed} passed, ${event.failed} failed${event.lint_issues ? `, ${event.lint_issues} lint issues` : ""}`;
    case "blocked": return `${event.agent} is blocked: ${(event.questions || []).join("; ")}`;
    case "result": return `${event.agent}: ${event.status} — ${event.summary}`;
    case "approval": return `Plan approval ${event.status}: ${event.reason || `${event.task_count} tasks`}`;
    case "finish": return `Run ${event.status}: ${event.reason || "complete"}`;
    default: return `Event: ${event.type || "unknown"}`;
  }
}

class OfficeScene extends Phaser.Scene {
  constructor() {
    super("OfficeScene");
    this.actors = new Map();
    this.blockedCells = new Set();
    this.motions = new Map();
  }

  create() {
    this.cameras.main.setBackgroundColor("#18222e");
    this.drawBackground();
    this.drawRooms();
    this.createActors(agentsIn(events));
    scene = this;
  }

  drawBackground() {
    const grid = this.add.graphics();
    grid.lineStyle(1, 0x253243, 0.36);
    for (let x = 0; x <= WORLD.width; x += WORLD.cell) grid.lineBetween(x, 0, x, WORLD.height);
    for (let y = 0; y <= WORLD.height; y += WORLD.cell) grid.lineBetween(0, y, WORLD.width, y);
  }

  drawRooms() {
    for (const room of Object.values(ROOMS)) {
      this.add.rectangle(room.x + room.w / 2, room.y + room.h / 2, room.w, room.h, room.color, 0.96)
        .setStrokeStyle(2, 0x52647a, 0.9);
      this.add.rectangle(room.x + room.w / 2, room.y + 25, room.w - 2, 48, 0x17212c, 0.8);
      this.add.text(room.x + 15, room.y + 11, room.title, {
        fontFamily: "Segoe UI, sans-serif", fontSize: "13px", color: "#b8c7d8", fontStyle: "bold", letterSpacing: 2,
      });
    }
  }

  createActors(names) {
    for (const name of names) {
      if (this.actors.has(name)) continue;
      const roomKey = roomFor(name);
      const room = ROOMS[roomKey];
      const memberCount = [...this.actors.values()].filter((actor) => actor.roomKey === roomKey).length;
      const columns = Math.max(1, Math.floor((room.w - 40) / 88));
      const column = memberCount % columns;
      const row = Math.floor(memberCount / columns);
      const x = room.x + 22 + column * 88;
      const y = room.y + 78 + row * 104;
      const tint = this.colorFor(name);
      const desk = this.add.rectangle(x + 28, y + 14, 58, 26, 0x111a24, 0.9).setStrokeStyle(1, 0x65758a, 0.7);
      const monitor = this.add.rectangle(x + 28, y + 12, 24, 13, 0x2a394c).setStrokeStyle(1, 0x65758a, 0.8);
      this.add.rectangle(x + 28, y + 27, 7, 16, 0x5b6878, 0.85);
      this.blockedCells.add(this.cellKey(x + 28, y + 14));
      const avatar = this.add.container(x + 28, y + 51, [
        this.add.ellipse(0, 20, 26, 7, 0x0e151d, 0.55),
        this.add.rectangle(0, 7, 20, 21, tint).setStrokeStyle(1, 0x17212c, 0.8),
        this.add.circle(0, -8, 8, 0xf0c7a6).setStrokeStyle(1, 0x543d35, 0.8),
        this.add.text(0, 27, name.replaceAll("_", " "), {
          fontFamily: "Segoe UI, sans-serif", fontSize: "10px", color: "#edf3fa", align: "center",
          backgroundColor: "#17212c", padding: { x: 3, y: 2 }, wordWrap: { width: 80 },
        }).setOrigin(0.5, 0),
      ]);
      // A click area over desk and avatar: the desk alone is a small target.
      this.add.zone(x + 28, y + 36, 74, 74).setInteractive({ useHandCursor: true }).on("pointerdown", () => showDesk(name));
      const actor = { name, roomKey, home: { x: x + 28, y: y + 51 }, avatar, desk, monitor, bubble: null, typing: null };
      this.actors.set(name, actor);
    }
  }

  colorFor(name) {
    let hash = 0;
    for (const char of name) hash = (hash * 31 + char.charCodeAt(0)) >>> 0;
    return [0x4ea995, 0x667fd0, 0xd18158, 0x9d70bd, 0x4e91ad, 0xb17e44][hash % 6];
  }

  cellKey(x, y) {
    return `${Math.floor(x / WORLD.cell)},${Math.floor(y / WORLD.cell)}`;
  }

  findPath(start, end) {
    const cols = Math.ceil(WORLD.width / WORLD.cell);
    const rows = Math.ceil(WORLD.height / WORLD.cell);
    const toCell = (point) => ({ x: Math.floor(point.x / WORLD.cell), y: Math.floor(point.y / WORLD.cell) });
    const origin = toCell(start);
    const destination = toCell(end);
    const keyOf = (point) => `${point.x},${point.y}`;
    const queue = [origin];
    const previous = new Map([[keyOf(origin), null]]);
    const steps = [{ x: 1, y: 0 }, { x: -1, y: 0 }, { x: 0, y: 1 }, { x: 0, y: -1 }];
    for (let cursorIndex = 0; cursorIndex < queue.length; cursorIndex += 1) {
      const current = queue[cursorIndex];
      if (current.x === destination.x && current.y === destination.y) break;
      for (const step of steps) {
        const next = { x: current.x + step.x, y: current.y + step.y };
        const nextKey = keyOf(next);
        if (next.x < 0 || next.y < 0 || next.x >= cols || next.y >= rows || previous.has(nextKey)) continue;
        const centerX = next.x * WORLD.cell + WORLD.cell / 2;
        const centerY = next.y * WORLD.cell + WORLD.cell / 2;
        if (this.blockedCells.has(this.cellKey(centerX, centerY)) && nextKey !== keyOf(destination)) continue;
        previous.set(nextKey, keyOf(current));
        queue.push(next);
      }
    }
    const endKey = keyOf(destination);
    if (!previous.has(endKey)) return [start, end];
    const cells = [];
    let key = endKey;
    while (key) {
      const [x, y] = key.split(",").map(Number);
      cells.push({ x: x * WORLD.cell + WORLD.cell / 2, y: y * WORLD.cell + WORLD.cell / 2 });
      key = previous.get(key);
    }
    cells.reverse();
    return [start, ...cells.slice(1, -1), end];
  }

  /** Beside the host's desk, so that both stay visible. */
  visitSpot(host) {
    return { x: host.home.x + 30, y: host.home.y + 6 };
  }

  async move(actor, destination, animate) {
    if (!actor) return;
    if (!animate) {
      this.cancelMotion(actor);
      actor.avatar.setPosition(destination.x, destination.y);
      return;
    }
    this.cancelMotion(actor);
    const motion = { cancelled: false, resolve: null, tween: null };
    this.motions.set(actor.name, motion);
    const path = this.findPath({ x: actor.avatar.x, y: actor.avatar.y }, destination);
    for (const point of path.slice(1)) {
      if (motion.cancelled) break;
      await new Promise((resolve) => {
        motion.resolve = resolve;
        motion.tween = this.tweens.add({
          targets: actor.avatar,
          x: point.x,
          y: point.y,
          duration: Math.max(45, 115 / speed),
          ease: "Sine.easeInOut",
          onComplete: () => {
            motion.resolve = null;
            motion.tween = null;
            resolve();
          },
        });
      });
    }
    if (this.motions.get(actor.name) === motion) this.motions.delete(actor.name);
  }

  showBug() {
    const room = ROOMS.quality;
    const bug = this.add.container(room.x + room.w - 44, room.y + 64, [
      this.add.ellipse(0, 0, 20, 15, 0xe05b62).setStrokeStyle(2, 0x501f2a),
      this.add.circle(-10, -3, 6, 0xe05b62).setStrokeStyle(2, 0x501f2a),
      this.add.line(-10, -10, -4, -8, -12, -17, 0x501f2a, 1.5),
      this.add.line(-10, -10, 2, -8, 8, -17, 0x501f2a, 1.5),
      this.add.line(0, -1, -6, 8, -13, 13, 0x501f2a, 1.5),
      this.add.line(0, -1, 6, 8, 13, 13, 0x501f2a, 1.5),
      this.add.text(0, -1, "!", { fontSize: "12px", color: "#fff2dc", fontStyle: "bold" }).setOrigin(0.5),
    ]).setDepth(15);
    if (!reducedMotion) this.tweens.add({ targets: bug, angle: { from: -10, to: 10 }, duration: 170, yoyo: true, repeat: 7 });
    this.time.delayedCall(3000, () => bug.destroy());
  }

  /** Light up the desks of everyone who is working right now; parallel builders glow together. */
  showWorking(names) {
    for (const actor of this.actors.values()) {
      const busy = names.includes(actor.name);
      if (busy === Boolean(actor.typing)) continue;
      if (busy) {
        actor.monitor.setFillStyle(0x8ed9c6);
        actor.desk.setStrokeStyle(2, 0x8ed9c6, 1);
        actor.typing = reducedMotion
          ? { stop() {} }
          : this.tweens.add({ targets: actor.monitor, alpha: { from: 1, to: 0.45 }, duration: 260, yoyo: true, repeat: -1 });
      } else {
        actor.typing.stop();
        actor.typing = null;
        actor.monitor.setFillStyle(0x2a394c).setAlpha(1);
        actor.desk.setStrokeStyle(1, 0x65758a, 0.7);
      }
    }
  }

  /** A symbol that rises from an agent and fades. */
  popSymbol(agentName, symbol, color) {
    const actor = this.actors.get(agentName) || this.actors.get("tech_lead");
    if (!actor) return;
    const label = this.add.text(actor.avatar.x + 20, actor.avatar.y - 14, symbol, {
      fontFamily: "Segoe UI, sans-serif", fontSize: "20px", color, fontStyle: "bold", stroke: "#111722", strokeThickness: 4,
    }).setOrigin(0.5).setDepth(25);
    this.tweens.add({ targets: label, y: label.y - (reducedMotion ? 0 : 34), alpha: 0, duration: 1500, onComplete: () => label.destroy() });
  }

  /** A sheet of paper travels from the author's desk to the planning room's board. */
  sendPaper(agentName) {
    const actor = this.actors.get(agentName);
    if (!actor) return;
    const paper = this.add.rectangle(actor.home.x, actor.home.y - 38, 13, 17, 0xf1f4e9).setStrokeStyle(1, 0x778975).setDepth(18);
    const board = { x: ROOMS.planning.x + ROOMS.planning.w - 34, y: ROOMS.planning.y + 25 };
    this.tweens.add({ targets: paper, ...board, duration: reducedMotion ? 1 : 900, ease: "Sine.easeInOut", onComplete: () => paper.destroy() });
  }

  jump(agentName) {
    const actor = this.actors.get(agentName);
    if (!actor || reducedMotion || this.motions.has(actor.name)) return;
    this.tweens.add({
      targets: actor.avatar, y: actor.avatar.y - 9, duration: 120, yoyo: true,
      onComplete: () => { if (!this.motions.has(actor.name)) actor.avatar.setPosition(actor.home.x, actor.home.y); },
    });
  }

  celebrate(success) {
    for (const actor of this.actors.values()) this.popSymbol(actor.name, success ? "★" : "…", success ? "#ffd479" : "#aab6c7");
  }

  /** One visual per event type; handoffs are the walks in applyEvent. */
  animateEvent(event) {
    if (event.type === "activate") this.jump(event.agent);
    else if (event.type === "tool_call") this.popSymbol(event.agent, "⌨", "#c9d6e6");
    else if (event.type === "artifact_written") this.sendPaper(event.agent);
    else if (event.type === "tests") {
      if (event.failed > 0 || event.lint_issues > 0) this.showBug();
      else this.popSymbol(event.agent, "✓", "#7fe0b4");
    } else if (event.type === "blocked") this.popSymbol(event.agent, "?", "#ffd479");
    else if (event.type === "result") {
      const done = event.status === "done";
      this.popSymbol(event.agent, done ? "✓" : event.status === "blocked" ? "?" : "✗", done ? "#7fe0b4" : "#ff9a9f");
    } else if (event.type === "approval") this.popSymbol("tech_lead", { requested: "✋", approved: "✓", rejected: "✗" }[event.status], "#ffd479");
    else if (event.type === "finish") this.celebrate(event.status === "done");
  }

  cancelMotion(actor) {
    const motion = this.motions.get(actor.name);
    if (!motion) return;
    motion.cancelled = true;
    if (motion.tween) motion.tween.stop();
    if (motion.resolve) motion.resolve();
    this.motions.delete(actor.name);
  }

  /** Remove bubbles, except those of agents in `keep` (others who are still working). */
  clearBubbles(keep = []) {
    for (const actor of this.actors.values()) {
      if (keep.includes(actor.name)) continue;
      if (actor.bubble) actor.bubble.destroy();
      actor.bubble = null;
    }
  }

  showBubble(agentName, text, thought = false) {
    const actor = this.actors.get(agentName) || this.actors.get("tech_lead");
    if (!actor) return;
    if (actor.bubble) actor.bubble.destroy();
    const content = String(text || "").slice(0, 100);
    const label = this.add.text(0, 0, content, {
      fontFamily: "Segoe UI, sans-serif", fontSize: "11px", color: "#17212c", align: "center",
      wordWrap: { width: 198 },
    }).setOrigin(0.5);
    const width = Math.max(104, Math.min(220, label.width + 22));
    const height = Math.max(34, label.height + 16);
    const bg = this.add.rectangle(0, 0, width, height, thought ? 0xe4d6b6 : 0xf1f4e9, 0.97)
      .setStrokeStyle(2, thought ? 0x9e8254 : 0x778975, 1);
    const tail = thought
      ? this.add.circle(0, height / 2 + 7, 4, 0xe4d6b6)
      : this.add.triangle(0, height / 2 + 5, -6, -5, 6, -5, 0, 6, 0xf1f4e9);
    const x = Phaser.Math.Clamp(actor.avatar.x, width / 2 + 6, WORLD.width - width / 2 - 6); // keep it inside the scene
    tail.x += actor.avatar.x - x;
    actor.bubble = this.add.container(x, actor.avatar.y - 54, [bg, tail, label]).setDepth(20);
  }

  async applyEvent(event, animate, working = []) {
    const speaker = event.agent || event.from || "tech_lead";
    this.clearBubbles(working.filter((name) => name !== speaker));
    this.showWorking(working);
    if (animate) this.animateEvent(event);
    animate = animate && !reducedMotion;
    if (event.type === "handoff") {
      const lead = this.actors.get(event.from || "tech_lead");
      const target = this.actors.get(event.to);
      if (lead && target) {
        const debuggerVisit = event.to === "debugger";
        await this.move(debuggerVisit ? target : lead, this.visitSpot(debuggerVisit ? lead : target), animate);
      }
      this.showBubble(event.from || "tech_lead", event.objective || `Handoff to ${event.to}`);
      return;
    }
    if (event.type === "activate") {
      const visitors = [...this.actors.values()].filter((actor) => actor.avatar.x !== actor.home.x || actor.avatar.y !== actor.home.y);
      await Promise.all(visitors.map((actor) => this.move(actor, actor.home, animate)));
    }
    const agent = event.agent || (event.type === "approval" ? "tech_lead" : "tech_lead");
    const thought = ["tool_call", "blocked"].includes(event.type);
    this.showBubble(agent, describe(event), thought);
  }

  async playEvent(index) {
    const event = events[index];
    if (event) await this.applyEvent(event, true, computeStats(events, index + 1).working);
  }

  seek(index) {
    this.clearBubbles();
    this.showWorking(computeStats(events, index + 1).working);
    for (const actor of this.actors.values()) {
      this.cancelMotion(actor);
      actor.avatar.setPosition(actor.home.x, actor.home.y);
    }
    for (let item = 0; item <= index; item += 1) {
      const event = events[item];
      if (event.type === "handoff") {
        const from = this.actors.get(event.from || "tech_lead");
        const to = this.actors.get(event.to);
        const [visitor, host] = event.to === "debugger" ? [to, from] : [from, to];
        if (visitor && host) visitor.avatar.setPosition(this.visitSpot(host).x, this.visitSpot(host).y);
      } else if (event.type === "activate") {
        for (const actor of this.actors.values()) actor.avatar.setPosition(actor.home.x, actor.home.y);
      }
    }
    if (events[index]) {
      const event = events[index];
      this.showBubble(event.agent || event.from || "tech_lead", describe(event), ["tool_call", "blocked"].includes(event.type));
    }
  }

  loadEvents() {
    for (const actor of this.actors.values()) this.cancelMotion(actor);
    this.tweens.killAll();
    this.children.removeAll(true);
    this.actors.clear();
    this.blockedCells.clear();
    this.cameras.main.setBackgroundColor("#18222e");
    this.drawBackground();
    this.drawRooms();
    this.createActors(agentsIn(events));
  }
}

const game = new Phaser.Game({
  type: Phaser.AUTO,
  parent: "office-canvas",
  width: WORLD.width,
  height: WORLD.height,
  backgroundColor: "#18222e",
  scale: { mode: Phaser.Scale.FIT, autoCenter: Phaser.Scale.CENTER_BOTH },
  scene: [OfficeScene],
});

const fileInput = document.querySelector("#event-file");
const sampleButton = document.querySelector("#sample-button");
const playButton = document.querySelector("#play-button");
const pauseButton = document.querySelector("#pause-button");
const speedSelect = document.querySelector("#speed-select");
const timeline = document.querySelector("#timeline");
const eventCount = document.querySelector("#event-count");
const eventKind = document.querySelector("#event-kind");
const eventCaption = document.querySelector("#event-caption");
const liveForm = document.querySelector("#live-form");
const liveStatus = document.querySelector("#live-status");
const liveStartButton = document.querySelector("#start-live-button");
const meetingRoom = document.querySelector("#meeting-room");
const taskBoardEditor = document.querySelector("#task-board-editor");
const approvePlanButton = document.querySelector("#approve-plan-button");
const rejectPlanButton = document.querySelector("#reject-plan-button");
let liveSocket = null;
let liveRenderQueue = Promise.resolve();

function setCaption(event, index) {
  renderStats();
  eventKind.textContent = event ? event.type.replaceAll("_", " ").toUpperCase() : "READY";
  eventCaption.textContent = event ? describe(event) : "Load a run log or the sample to begin.";
  eventCount.textContent = events.length ? `${Math.max(index + 1, 0)} / ${events.length}` : "No run loaded";
}

function renderStats() {
  const stats = computeStats(events, cursor + 1);
  const energy = document.querySelector("#energy");
  const share = stats.energyLeft / stats.energy;
  document.querySelector("#energy-fill").style.width = `${share * 100}%`;
  energy.setAttribute("aria-valuenow", String(stats.energyLeft));
  energy.classList.toggle("low", share <= 0.4 && share > 0.15);
  energy.classList.toggle("critical", share <= 0.15);
  document.querySelector("#energy-text").textContent = events.length
    ? `${stats.energyLeft} of ${stats.energy} activations left · ${stats.tokens.toLocaleString("en")} tokens`
    : "No run loaded";
  const seconds = Math.round(stats.seconds);
  document.querySelector("#clock-text").textContent = events.length
    ? `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`
    : "";

  const body = document.querySelector("#stats-body");
  const focused = document.activeElement?.dataset?.agent; // rows are rebuilt on every event
  const rows = Object.entries(stats.agents).sort(([, a], [, b]) => b.tasksDone - a.tasksDone || b.tokens - a.tokens);
  body.replaceChildren(...rows.map(([name, agent]) => {
    const row = document.createElement("tr");
    row.classList.toggle("working", stats.working.includes(name));
    const cells = [agent.tasksDone, agent.fixLoops, agent.bestStreak, agent.activations, agent.tokens.toLocaleString("en")];
    // The name opens the same panel as the desk, for keyboard and screen reader users.
    const open = Object.assign(document.createElement("button"), { type: "button", className: "agent-link", textContent: name.replaceAll("_", " ") });
    open.dataset.agent = name;
    open.addEventListener("click", () => showDesk(name));
    const first = document.createElement("td");
    first.append(open);
    row.append(first, ...cells.map((value) => Object.assign(document.createElement("td"), { textContent: value })));
    return row;
  }));
  if (focused) body.querySelector(`[data-agent="${focused}"]`)?.focus();
  if (openDesk) renderDesk(openDesk, stats);
}

function renderDesk(name, stats = computeStats(events, cursor + 1)) {
  const agent = stats.agents[name] || { tasksDone: 0, fixLoops: 0, bestStreak: 0, activations: 0, tokens: 0, artifacts: [], files: [] };
  document.querySelector("#desk-name").textContent = name.replaceAll("_", " ");
  const facts = [["Status", stats.working.includes(name) ? "Working" : "At the desk"], ["Tasks done", agent.tasksDone], ["Fix loops", agent.fixLoops],
    ["First-try streak", agent.bestStreak], ["Activations", agent.activations], ["Tokens", agent.tokens.toLocaleString("en")]];
  document.querySelector("#desk-stats").replaceChildren(...facts.flatMap(([label, value]) => [
    Object.assign(document.createElement("dt"), { textContent: label }),
    Object.assign(document.createElement("dd"), { textContent: value }),
  ]));
  const items = [...agent.artifacts.map((item) => ({ item, kind: "artifacts" })), ...agent.files.map((item) => ({ item, kind: "files" }))];
  const list = document.querySelector("#desk-artifacts");
  list.replaceChildren(...items.map(({ item, kind }) => {
    const entry = document.createElement("li");
    if (runId) {
      const button = Object.assign(document.createElement("button"), { type: "button", textContent: item });
      button.addEventListener("click", () => readDocument(kind, item));
      entry.append(button);
    } else entry.textContent = item;
    return entry;
  }));
  if (!items.length) list.append(Object.assign(document.createElement("li"), { textContent: "Nothing written yet." }));
}

function showDesk(name) {
  openDesk = name;
  document.querySelector("#artifact-text").hidden = true;
  document.querySelector("#desk-panel").hidden = false;
  renderDesk(name);
}

function closeDesk() {
  openDesk = null;
  document.querySelector("#desk-panel").hidden = true;
}

async function readDocument(kind, name) {
  const view = document.querySelector("#artifact-text");
  view.hidden = false;
  view.textContent = "Loading…";
  try {
    const response = await fetch(`/api/runs/${encodeURIComponent(runId)}/${kind}/${name.split("/").map(encodeURIComponent).join("/")}`);
    if (!response.ok) throw new Error(response.status === 404 ? "This document no longer exists." : `Server returned ${response.status}.`);
    view.textContent = await response.text();
  } catch (error) {
    view.textContent = `Could not open ${name}: ${error.message}`;
  }
}

async function listSavedRuns() {
  try {
    const response = await fetch("/api/runs");
    if (!response.ok) return;
    const { runs } = await response.json();
    const select = document.querySelector("#run-select");
    select.append(...runs.map((id) => Object.assign(document.createElement("option"), { value: id, textContent: id })));
    document.querySelector("#run-picker").hidden = runs.length === 0;
    const wanted = new URLSearchParams(window.location.search).get("run");
    if (wanted && runs.includes(wanted)) {
      select.value = wanted;
      await openSavedRun(wanted);
    }
  } catch (_) {
    // Opened as a file or from a plain web server: the file picker and the sample still work.
  }
}

async function openSavedRun(id) {
  try {
    const response = await fetch(`/api/runs/${encodeURIComponent(id)}/events`);
    if (!response.ok) throw new Error(`Server returned ${response.status}.`);
    loadEvents(parseEventFile(await response.text()), id, id);
  } catch (error) {
    eventKind.textContent = "LOAD ERROR";
    eventCaption.textContent = error.message;
  }
}

function updateControls() {
  const ready = events.length > 0;
  playButton.disabled = !ready;
  pauseButton.disabled = !ready;
  speedSelect.disabled = !ready;
  timeline.disabled = !ready;
  timeline.max = String(Math.max(events.length - 1, 0));
  timeline.value = String(Math.max(cursor, 0));
}

function loadEvents(nextEvents, label, savedRunId = null) {
  if (!Array.isArray(nextEvents) || !nextEvents.length) throw new Error("No events were found in this file.");
  for (let index = 0; index < nextEvents.length; index += 1) {
    const event = nextEvents[index];
    if (!event || typeof event.type !== "string") throw new Error(`Event ${index + 1} has no type.`);
    if (typeof event.t !== "number") throw new Error(`Event ${index + 1} has no numeric timeline field 't'.`);
  }
  playbackToken += 1;
  events = nextEvents;
  runId = savedRunId;
  cursor = -1;
  closeDesk();
  setCaption(null, cursor);
  eventCaption.textContent = `${label}: ${events.length} events ready. Press Play.`;
  updateControls();
  if (scene) scene.loadEvents();
}

function appendLiveEvent(event) {
  events.push(event);
  const index = events.length - 1;
  if (scene) scene.createActors(agentsIn([event]));
  updateControls();
  liveRenderQueue = liveRenderQueue.then(async () => {
    if (scene) await scene.applyEvent(event, true, computeStats(events, index + 1).working);
    cursor = index;
    timeline.value = String(cursor);
    setCaption(event, cursor);
  });
}

function setPlanDecisionButtons(disabled) {
  approvePlanButton.disabled = disabled;
  rejectPlanButton.disabled = disabled;
}

liveForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const request = document.querySelector("#project-request").value.trim();
  if (!request) return;
  liveStartButton.disabled = true;
  meetingRoom.hidden = true;
  liveStatus.textContent = "Creating a live run…";
  events = [];
  runId = null;
  cursor = -1;
  closeDesk();
  setCaption(null, cursor);
  updateControls();
  if (scene) scene.loadEvents();
  if (liveSocket) liveSocket.close();

  try {
    const response = await fetch("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ request }),
    });
    if (!response.ok) throw new Error(`Server returned ${response.status}.`);
    ({ run_id: runId } = await response.json());
    const socketScheme = window.location.protocol === "https:" ? "wss:" : "ws:";
    liveSocket = new WebSocket(`${socketScheme}//${window.location.host}/ws/runs/${encodeURIComponent(runId)}`);
    liveSocket.addEventListener("open", () => {
      liveStatus.textContent = `Connected to run ${runId}; planning is starting.`;
      liveSocket.send(JSON.stringify({ action: "start", request }));
    }, { once: true });
    liveSocket.addEventListener("message", (message) => {
      const payload = JSON.parse(message.data);
      if (payload.kind === "event") {
        appendLiveEvent(payload.event);
      } else if (payload.kind === "state") {
        const state = payload.state;
        liveStatus.textContent = `Run ${state.status}: ${state.reason || "team activity finished"}`;
        liveStartButton.disabled = ["running", "awaiting_approval"].includes(state.status);
        if (state.status === "awaiting_approval") {
          taskBoardEditor.value = JSON.stringify(state.task_board, null, 2);
          meetingRoom.hidden = false;
          setPlanDecisionButtons(false);
        } else {
          meetingRoom.hidden = true;
        }
      } else if (payload.kind === "error") {
        liveStatus.textContent = `Live run error: ${payload.message}`;
        if (meetingRoom.hidden) liveStartButton.disabled = false;
        setPlanDecisionButtons(false);
      }
    });
    liveSocket.addEventListener("error", () => {
      liveStatus.textContent = "Could not connect to the office server. Check that it is running and reload this page.";
      liveStartButton.disabled = false;
    });
  } catch (error) {
    liveStatus.textContent = `${error.message} Start the server with .venv\\Scripts\\python -m server, then open http://127.0.0.1:8000/.`;
    liveStartButton.disabled = false;
  }
});

approvePlanButton.addEventListener("click", () => {
  if (!liveSocket || liveSocket.readyState !== WebSocket.OPEN) return;
  let taskBoard;
  try {
    taskBoard = JSON.parse(taskBoardEditor.value);
    if (!Array.isArray(taskBoard)) throw new Error("Task board must be a JSON array.");
  } catch (error) {
    liveStatus.textContent = `Cannot approve this JSON: ${error.message}`;
    return;
  }
  setPlanDecisionButtons(true);
  liveStatus.textContent = "Sending the edited plan for approval…";
  liveSocket.send(JSON.stringify({ action: "approve", task_board: taskBoard }));
});

rejectPlanButton.addEventListener("click", () => {
  if (!liveSocket || liveSocket.readyState !== WebSocket.OPEN) return;
  setPlanDecisionButtons(true);
  liveStatus.textContent = "Rejecting the plan…";
  liveSocket.send(JSON.stringify({ action: "reject" }));
});

async function pause(milliseconds) {
  return new Promise((resolve) => window.setTimeout(resolve, milliseconds));
}

async function play() {
  if (!events.length) return;
  playbackToken += 1;
  const token = playbackToken;
  playButton.disabled = true;
  let index = cursor + 1;
  if (index >= events.length) index = 0;
  while (index < events.length && token === playbackToken) {
    const prior = events[Math.max(index - 1, 0)];
    const event = events[index];
    if (scene) await scene.playEvent(index);
    if (token !== playbackToken) break;
    cursor = index;
    timeline.value = String(cursor);
    setCaption(event, cursor);
    const elapsed = Math.max(0, (event.t - (prior?.t || 0)) * 1000 / speed);
    await pause(Math.max(220, Math.min(2200, elapsed || 450)));
    index += 1;
  }
  if (token === playbackToken) {
    playbackToken += 1;
    playButton.disabled = false;
  }
}

function seek(index) {
  playbackToken += 1;
  cursor = Math.max(0, Math.min(Number(index), events.length - 1));
  if (scene) scene.seek(cursor);
  timeline.value = String(cursor);
  setCaption(events[cursor], cursor);
  playButton.disabled = false;
}

fileInput.addEventListener("change", async () => {
  const file = fileInput.files?.[0];
  if (!file) return;
  try {
    loadEvents(parseEventFile(await file.text()), file.name);
  } catch (error) {
    eventKind.textContent = "LOAD ERROR";
    eventCaption.textContent = error.message;
  }
});

sampleButton.addEventListener("click", async () => {
  try {
    const response = await fetch("sample-events.jsonl");
    if (!response.ok) throw new Error(`Could not load sample (${response.status}).`);
    loadEvents(parseEventFile(await response.text()), "Sample run");
  } catch (error) {
    eventKind.textContent = "LOAD ERROR";
    eventCaption.textContent = `${error.message} Open sample-events.jsonl with the file picker, or serve this folder over localhost.`;
  }
});

document.querySelector("#desk-close").addEventListener("click", closeDesk);
document.querySelector("#run-select").addEventListener("change", (event) => { if (event.target.value) openSavedRun(event.target.value); });
playButton.addEventListener("click", play);
pauseButton.addEventListener("click", () => {
  playbackToken += 1;
  playButton.disabled = false;
});
timeline.addEventListener("input", (event) => seek(event.target.value));
speedSelect.addEventListener("change", (event) => { speed = Number(event.target.value) || 1; });

window.addEventListener("load", () => {
  if (window.Phaser) listSavedRuns();
  else {
    eventKind.textContent = "PHASER MISSING";
    eventCaption.textContent = "The pinned Phaser script did not load. Check the network connection and refresh.";
  }
});
